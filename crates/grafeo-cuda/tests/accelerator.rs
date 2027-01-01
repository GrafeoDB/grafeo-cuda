//! The accelerator surface Grafeo's hook will call: which calls it supports,
//! and running algorithms on loaded graphs. `supports` needs no GPU.

use std::sync::Arc;
use std::time::{Duration, Instant};

use grafeo_cuda::{
    AlgorithmOutput, AlgorithmParams, GpuAccelerator, GpuDevice, ParamValue, Support,
};
use grafeo_cuda_core::{CsrArrays, CudaError, GraphShape, from_edge_pairs, required_bytes};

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

/// Each run states the memory it allocates: it fits a budget with exactly that
/// much room beside the graph, and is refused with one byte less.
#[test]
#[ignore = "needs a CUDA device"]
fn working_memory_is_exact_for_every_algorithm() {
    for (algorithm, shape, working) in MORE {
        let csr = k4_of(shape);
        let graph = required_bytes(csr.num_nodes, csr.targets.len() as u32, shape);
        let run = |budget| {
            let accelerator = GpuAccelerator::new(GpuDevice::new(0).unwrap(), budget);
            let handle = accelerator.load_graph(k4_of(shape)).unwrap();
            accelerator.run(handle, algorithm, &default_params(algorithm), None)
        };
        assert!(run(graph + working).is_ok(), "{algorithm}");
        let refused = run(graph + working - 1).unwrap_err();
        assert!(
            matches!(refused, CudaError::OutOfMemory { .. }),
            "{algorithm}: {refused}"
        );
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn run_every_algorithm_on_k4() {
    let accelerator = GpuAccelerator::new(GpuDevice::new(0).unwrap(), 1 << 20);
    let symmetric = accelerator.load_graph(k4()).unwrap();
    let directed = accelerator.load_graph(k4_of(GraphShape::Directed)).unwrap();
    let run = |algorithm: &str, params: &AlgorithmParams| {
        let handle = match MORE.iter().find(|(name, ..)| *name == algorithm) {
            Some((_, GraphShape::Directed, _)) => directed,
            _ => symmetric,
        };
        accelerator.run(handle, algorithm, params, None).unwrap()
    };
    let with_defaults = |algorithm: &str| run(algorithm, &default_params(algorithm));

    match with_defaults("clustering_coefficient") {
        AlgorithmOutput::Clustering(result) => {
            assert_eq!(result.triangle_counts, [3; 4]);
            assert_eq!(result.coefficients, [1.0; 4]);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        with_defaults("kcore"),
        AlgorithmOutput::NodeCounts {
            values: vec![3; 4],
            max: 3
        }
    );
    let mut k = AlgorithmParams::new();
    k.set("k", ParamValue::Int(3));
    assert_eq!(run("kcore", &k), AlgorithmOutput::Nodes(vec![0, 1, 2, 3]));
    k.set("k", ParamValue::Int(4));
    assert_eq!(run("kcore", &k), AlgorithmOutput::Nodes(vec![]));
    assert_eq!(
        with_defaults("betweenness_centrality"),
        AlgorithmOutput::NodeValues {
            values: vec![0.0; 4],
            converged: true,
            iterations: 1
        }
    );
    let one_group = |modularity| AlgorithmOutput::Communities {
        communities: vec![0; 4],
        count: 1,
        modularity,
    };
    assert_eq!(with_defaults("connected_components"), one_group(None));
    assert_eq!(with_defaults("louvain"), one_group(Some(0.0)));
    assert_eq!(with_defaults("label_propagation"), one_group(None));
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

/// The algorithms beside PageRank, triangles and truss, with the shape each
/// reads and the working memory a run on K4 needs beside the graph.
const MORE: [(&str, GraphShape, usize); 6] = [
    ("clustering_coefficient", GraphShape::Symmetric, 8 * 4),
    ("kcore", GraphShape::Symmetric, 16 * 4 + 4),
    ("connected_components", GraphShape::Symmetric, 4 * 4),
    (
        "betweenness_centrality",
        GraphShape::Directed,
        20 * 16 + 8 * 4 + 4,
    ),
    ("louvain", GraphShape::Directed, 36 * 12 + 32 * 5 + 8),
    (
        "label_propagation",
        GraphShape::Directed,
        36 * 12 + 32 * 5 + 8,
    ),
];

/// The arguments Grafeo prepares for them, its defaults filled in.
fn default_params(algorithm: &str) -> AlgorithmParams {
    let mut params = AlgorithmParams::new();
    match algorithm {
        "clustering_coefficient" => {
            params.set("parallel", ParamValue::Bool(true));
            params.set("parallel_threshold", ParamValue::Int(50));
        }
        "betweenness_centrality" => params.set("normalized", ParamValue::Bool(true)),
        "louvain" => params.set("resolution", ParamValue::Float(1.0)),
        "label_propagation" => params.set("max_iterations", ParamValue::Int(100)),
        _ => {}
    }
    params
}

fn k4_of(shape: GraphShape) -> CsrArrays {
    let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    from_edge_pairs(&pairs, 4, shape == GraphShape::Symmetric)
}

// ---- supports (no GPU) ----

/// The community algorithms run, but only when asked for: their answer can
/// differ from the CPU's.
#[test]
fn every_algorithm_is_supported_on_its_shape_only() {
    for (algorithm, shape, _) in MORE {
        let params = default_params(algorithm);
        let on = |shape, weighted, params: &AlgorithmParams| {
            GpuAccelerator::supports(algorithm, shape, weighted, params)
        };
        match on(shape, false, &params) {
            Support::Yes => assert!(!["louvain", "label_propagation"].contains(&algorithm)),
            Support::OptIn(reason) => {
                assert!(["louvain", "label_propagation"].contains(&algorithm));
                assert!(reason.contains(algorithm), "{reason}");
            }
            other => panic!("{algorithm}: {other:?}"),
        }
        let wrong = match shape {
            GraphShape::Symmetric => GraphShape::Directed,
            GraphShape::Directed => GraphShape::Symmetric,
        };
        assert!(matches!(on(wrong, false, &params), Support::No(_)));
        assert!(matches!(on(shape, true, &params), Support::No(_)));
        let mut unknown = params.clone();
        unknown.set("key", ParamValue::Int(1));
        assert!(matches!(on(shape, false, &unknown), Support::No(_)));
    }
    assert_eq!(grafeo_cuda::ALGORITHMS.len(), 3 + MORE.len());
}

/// Grafeo passes its CPU threading arguments along with every call.
#[test]
fn cpu_threading_arguments_do_not_decline_a_call() {
    assert!(yes(&GpuAccelerator::supports(
        "total_triangles",
        GraphShape::Symmetric,
        false,
        &default_params("clustering_coefficient")
    )));
}

#[test]
fn arguments_of_the_wrong_type_or_missing_are_declined() {
    for (algorithm, name, value) in [
        ("betweenness_centrality", "normalized", ParamValue::Int(1)),
        ("louvain", "resolution", ParamValue::Bool(true)),
        ("label_propagation", "max_iterations", ParamValue::Int(-1)),
    ] {
        let mut params = AlgorithmParams::new();
        let on = |params: &AlgorithmParams| {
            GpuAccelerator::supports(algorithm, GraphShape::Directed, false, params)
        };
        assert!(
            matches!(on(&params), Support::No(_)),
            "{algorithm}: missing"
        );
        params.set(name, value);
        assert!(
            matches!(on(&params), Support::No(_)),
            "{algorithm}: {value:?}"
        );
    }
}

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
        "closeness_centrality",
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
        "closeness_centrality",
        GraphShape::Symmetric,
        false,
        &AlgorithmParams::new(),
    ) {
        Support::No(reason) => assert!(reason.contains("closeness_centrality"), "{reason}"),
        other => panic!("closeness_centrality is not accelerated: {other:?}"),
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
        .run(
            handle,
            "closeness_centrality",
            &AlgorithmParams::new(),
            None,
        )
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
