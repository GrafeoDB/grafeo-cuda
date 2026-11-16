//! The accelerator surface Grafeo's hook will call: which calls it supports,
//! and running algorithms on loaded graphs. `supports` needs no GPU.

use std::sync::Arc;
use std::time::{Duration, Instant};

use grafeo_cuda::{AlgorithmOutput, AlgorithmParams, GpuAccelerator, ParamValue, Support};
use grafeo_cuda_core::{
    CsrArrays, CudaError, GpuDevice, GraphShape, from_edge_pairs, required_bytes,
};

/// Regression (final review): a run queued behind another one waited for it
/// without looking at its own deadline, and failed only once it got its turn.
#[test]
#[ignore = "needs a CUDA device"]
fn queued_run_honours_its_deadline() {
    let accelerator = GpuAccelerator::new(GpuDevice::new(0).unwrap(), 1 << 30);
    let long = accelerator
        .load_graph(random_directed(200_000, 2_000_000, 5))
        .unwrap();
    let small = accelerator.load_graph(k4()).unwrap();
    let mut never_converges = pagerank_params();
    never_converges.set("tolerance", ParamValue::Float(0.0));
    never_converges.set("max_iterations", ParamValue::Int(1_000_000));
    std::thread::scope(|scope| {
        // Holds the device for two seconds.
        let runner = scope.spawn(|| {
            accelerator.run(
                long,
                "pagerank",
                &never_converges,
                Some(Duration::from_secs(2)),
            )
        });
        std::thread::sleep(Duration::from_millis(200));
        let start = Instant::now();
        let queued = accelerator.run(
            small,
            "total_triangles",
            &AlgorithmParams::new(),
            Some(Duration::from_millis(50)),
        );
        let waited = start.elapsed();
        assert!(
            matches!(queued, Err(CudaError::DeadlineExceeded)),
            "{queued:?}"
        );
        assert!(waited < Duration::from_millis(500), "waited {waited:?}");
        assert!(matches!(
            runner.join().unwrap(),
            Err(CudaError::DeadlineExceeded)
        ));
    });
}

/// Regression (final review): a run's working memory was not counted, so a
/// graph that fit the budget could still fail its run with a driver
/// out-of-memory error instead of a budget refusal the engine falls back on.
#[test]
#[ignore = "needs a CUDA device"]
fn ktruss_working_memory_counts_against_the_budget() {
    let graph_bytes = required_bytes(4, 12, GraphShape::Symmetric);
    // The graph fits; the graph plus its truss working memory does not.
    let accelerator = GpuAccelerator::new(GpuDevice::new(0).unwrap(), graph_bytes + 16);
    let handle = accelerator.load_graph(k4()).unwrap();
    let error = accelerator
        .run(handle, "ktruss", &AlgorithmParams::new(), None)
        .unwrap_err();
    assert!(matches!(error, CudaError::OutOfMemory { .. }), "{error:?}");
    // The graph stays loaded and the reservation is released.
    assert_eq!(accelerator.device_info().resident_graphs, 1);
    assert_eq!(accelerator.device_info().resident_bytes, graph_bytes);
}

fn pagerank_params() -> AlgorithmParams {
    let mut params = AlgorithmParams::new();
    params.set("damping", ParamValue::Float(0.85));
    params.set("max_iterations", ParamValue::Int(100));
    params.set("tolerance", ParamValue::Float(1e-6));
    params
}

/// A seeded directed multigraph from a small inline LCG.
fn random_directed(nodes: u32, edges: usize, seed: u64) -> CsrArrays {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % u64::from(nodes)) as u32
    };
    let pairs: Vec<(u32, u32)> = (0..edges).map(|_| (next(), next())).collect();
    from_edge_pairs(&pairs, nodes, false)
}

fn k4() -> CsrArrays {
    from_edge_pairs(&[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], 4, true)
}

fn yes(support: &Support) -> bool {
    matches!(support, Support::Yes)
}

// ---- supports (no GPU) ----

#[test]
fn pagerank_directed_needs_directed_shape() {
    let mut params = pagerank_params();
    params.set("directed", ParamValue::Bool(true));
    assert!(!yes(&GpuAccelerator::supports(
        "pagerank",
        GraphShape::Symmetric,
        false,
        &params
    )));
    assert!(yes(&GpuAccelerator::supports(
        "pagerank",
        GraphShape::Directed,
        false,
        &params
    )));
}

#[test]
fn pagerank_undirected_needs_symmetric_shape() {
    let mut params = pagerank_params();
    params.set("directed", ParamValue::Bool(false));
    assert!(yes(&GpuAccelerator::supports(
        "pagerank",
        GraphShape::Symmetric,
        false,
        &params
    )));
    assert!(!yes(&GpuAccelerator::supports(
        "pagerank",
        GraphShape::Directed,
        false,
        &params
    )));
}

#[test]
fn pagerank_without_directed_means_directed() {
    assert!(yes(&GpuAccelerator::supports(
        "pagerank",
        GraphShape::Directed,
        false,
        &pagerank_params()
    )));
}

#[test]
fn pagerank_needs_its_arguments() {
    let mut params = AlgorithmParams::new();
    params.set("damping", ParamValue::Float(0.85));
    assert!(!yes(&GpuAccelerator::supports(
        "pagerank",
        GraphShape::Directed,
        false,
        &params
    )));
}

#[test]
fn weighted_and_unknown_are_declined() {
    assert!(!yes(&GpuAccelerator::supports(
        "pagerank",
        GraphShape::Directed,
        true,
        &pagerank_params()
    )));
    assert!(!yes(&GpuAccelerator::supports(
        "louvain",
        GraphShape::Symmetric,
        false,
        &AlgorithmParams::new()
    )));
    let mut params = pagerank_params();
    params.set("personalization", ParamValue::Int(1));
    assert!(!yes(&GpuAccelerator::supports(
        "pagerank",
        GraphShape::Directed,
        false,
        &params
    )));
}

#[test]
fn ktruss_rules() {
    let none = AlgorithmParams::new();
    assert!(yes(&GpuAccelerator::supports(
        "ktruss",
        GraphShape::Symmetric,
        false,
        &none
    )));
    assert!(!yes(&GpuAccelerator::supports(
        "ktruss",
        GraphShape::Directed,
        false,
        &none
    )));
    let mut k2 = AlgorithmParams::new();
    k2.set("k", ParamValue::Int(2));
    assert!(!yes(&GpuAccelerator::supports(
        "ktruss",
        GraphShape::Symmetric,
        false,
        &k2
    )));
}

#[test]
fn total_triangles_rules() {
    let none = AlgorithmParams::new();
    assert!(yes(&GpuAccelerator::supports(
        "total_triangles",
        GraphShape::Symmetric,
        false,
        &none
    )));
    assert!(!yes(&GpuAccelerator::supports(
        "total_triangles",
        GraphShape::Directed,
        false,
        &none
    )));
}

#[test]
fn decline_reasons_are_given() {
    match GpuAccelerator::supports(
        "louvain",
        GraphShape::Symmetric,
        false,
        &AlgorithmParams::new(),
    ) {
        Support::No(reason) => assert!(reason.contains("louvain"), "{reason}"),
        Support::Yes => panic!("louvain is not accelerated"),
    }
}

// ---- running (GPU) ----

#[test]
#[ignore = "needs a CUDA device"]
fn run_total_triangles_on_k4() {
    let accelerator = GpuAccelerator::shared(0).unwrap();
    let handle = accelerator.load_graph(k4()).unwrap();
    let output = accelerator
        .run(handle, "total_triangles", &AlgorithmParams::new(), None)
        .unwrap();
    assert_eq!(output, AlgorithmOutput::Count(4));
}

#[test]
#[ignore = "needs a CUDA device"]
fn run_ktruss_with_and_without_k() {
    let accelerator = GpuAccelerator::shared(0).unwrap();
    let handle = accelerator.load_graph(k4()).unwrap();
    let mut k4_param = AlgorithmParams::new();
    k4_param.set("k", ParamValue::Int(4));
    match accelerator.run(handle, "ktruss", &k4_param, None).unwrap() {
        AlgorithmOutput::Edges(edges) => assert_eq!(edges.len(), 6),
        other => panic!("expected edges, got {other:?}"),
    }
    match accelerator
        .run(handle, "ktruss", &AlgorithmParams::new(), None)
        .unwrap()
    {
        AlgorithmOutput::EdgeTruss { edges, max_truss } => {
            assert_eq!(max_truss, 4);
            assert_eq!(edges.len(), 6);
        }
        other => panic!("expected truss numbers, got {other:?}"),
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn run_pagerank_on_k4() {
    let accelerator = GpuAccelerator::shared(0).unwrap();
    let handle = accelerator.load_graph(k4()).unwrap();
    let mut params = pagerank_params();
    params.set("directed", ParamValue::Bool(false));
    match accelerator.run(handle, "pagerank", &params, None).unwrap() {
        AlgorithmOutput::NodeValues {
            values, converged, ..
        } => {
            assert!(converged);
            assert!(values.iter().all(|&v| (v - 0.25).abs() <= 1e-12));
        }
        other => panic!("expected node values, got {other:?}"),
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn run_on_unknown_or_evicted_handle() {
    let device = GpuDevice::new(0).unwrap();
    let bytes = grafeo_cuda_core::required_bytes(4, 12, GraphShape::Symmetric);
    let accelerator = GpuAccelerator::new(device, bytes);
    let first = accelerator.load_graph(k4()).unwrap();
    accelerator.load_graph(k4()).unwrap(); // evicts the first
    let error = accelerator
        .run(first, "total_triangles", &AlgorithmParams::new(), None)
        .unwrap_err();
    assert!(
        matches!(error, CudaError::UnknownHandle(id) if id == first.get()),
        "{error:?}"
    );
    assert!(!accelerator.drop_graph(first));
}

#[test]
#[ignore = "needs a CUDA device"]
fn run_with_zero_remaining_time_is_deadline_exceeded() {
    let accelerator = GpuAccelerator::shared(0).unwrap();
    let handle = accelerator.load_graph(k4()).unwrap();
    let error = accelerator
        .run(
            handle,
            "total_triangles",
            &AlgorithmParams::new(),
            Some(Duration::ZERO),
        )
        .unwrap_err();
    assert!(matches!(error, CudaError::DeadlineExceeded), "{error:?}");
}

#[test]
#[ignore = "needs a CUDA device"]
fn unsupported_run_is_refused() {
    let accelerator = GpuAccelerator::shared(0).unwrap();
    let handle = accelerator.load_graph(k4()).unwrap();
    let error = accelerator
        .run(handle, "louvain", &AlgorithmParams::new(), None)
        .unwrap_err();
    assert!(matches!(error, CudaError::Unsupported(_)), "{error:?}");
}

#[test]
#[ignore = "needs a CUDA device"]
fn shared_returns_one_instance() {
    let first = GpuAccelerator::shared(0).unwrap();
    let second = GpuAccelerator::shared(0).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    let budget = first.device_info().budget_bytes;
    let third = GpuAccelerator::shared_with_budget(0, 1).unwrap();
    assert!(Arc::ptr_eq(&first, &third));
    assert_eq!(third.device_info().budget_bytes, budget);
}

#[test]
#[ignore = "needs a CUDA device"]
fn device_info_reports_the_device() {
    let info = GpuAccelerator::shared(0).unwrap().device_info();
    assert!(info.total_memory > 0);
    assert!(info.budget_bytes > 0);
    assert_eq!(info.ptx_isa, grafeo_cuda_algos::PTX_ISA_VERSION);
    assert_ne!(info.name, "");
}

#[test]
#[ignore = "needs a CUDA device"]
fn concurrent_runs_agree() {
    let accelerator = GpuAccelerator::shared(0).unwrap();
    let handle = accelerator
        .load_graph(random_directed(5_000, 50_000, 3))
        .unwrap();
    let results: Vec<AlgorithmOutput> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    accelerator
                        .run(handle, "pagerank", &pagerank_params(), None)
                        .unwrap()
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
#[ignore = "needs a CUDA device"]
fn concurrent_loads_get_distinct_handles() {
    let accelerator = GpuAccelerator::shared(0).unwrap();
    let handles: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| accelerator.load_graph(k4()).unwrap()))
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    for (i, a) in handles.iter().enumerate() {
        for b in &handles[i + 1..] {
            assert_ne!(a, b);
        }
    }
}
