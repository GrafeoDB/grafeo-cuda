//! The GPU graph registry: shaped uploads, handles that are never reused, the
//! memory budget and least-recently-used eviction. Every test needs a GPU.

use std::time::{Duration, Instant};

use grafeo_cuda_core::{
    CsrArrays, CudaError, GpuDevice, GraphRegistry, GraphShape, from_edge_pairs, required_bytes,
};

fn device() -> GpuDevice {
    GpuDevice::new(0).expect("no CUDA device; GPU tests need an NVIDIA GPU")
}

fn complete(n: u32) -> CsrArrays {
    let mut edges = Vec::new();
    for u in 0..n {
        for v in u + 1..n {
            edges.push((u, v));
        }
    }
    from_edge_pairs(&edges, n, true)
}

fn k4() -> CsrArrays {
    complete(4)
}

fn k5() -> CsrArrays {
    complete(5)
}

fn directed_path3() -> CsrArrays {
    from_edge_pairs(&[(0, 1), (1, 2)], 3, false)
}

fn k4_bytes() -> usize {
    required_bytes(4, 12, GraphShape::Symmetric)
}

#[test]
#[ignore = "needs a CUDA device"]
fn handles_are_never_reused() {
    let registry = GraphRegistry::new(device(), 10 * k4_bytes());
    let first = registry.load(k4()).unwrap();
    assert!(registry.drop_graph(first));
    let second = registry.load(k4()).unwrap();
    assert_ne!(first, second);
    assert!(registry.get(first).is_none());
    assert!(!registry.drop_graph(first));
}

#[test]
#[ignore = "needs a CUDA device"]
fn least_recently_used_is_evicted() {
    let bytes = k4_bytes();
    let registry = GraphRegistry::new(device(), 2 * bytes);
    let a = registry.load(k4()).unwrap();
    let b = registry.load(k4()).unwrap();
    registry.get(a).unwrap(); // a is now more recent than b
    let c = registry.load(k4()).unwrap();
    assert!(registry.get(b).is_none());
    assert!(registry.get(a).is_some() && registry.get(c).is_some());
    assert_eq!(registry.resident_bytes(), 2 * bytes);
    assert_eq!(registry.len(), 2);
}

#[test]
#[ignore = "needs a CUDA device"]
fn graph_larger_than_budget_is_refused_without_eviction() {
    let registry = GraphRegistry::new(device(), k4_bytes());
    let a = registry.load(k4()).unwrap();
    let err = registry.load(k5()).unwrap_err();
    assert!(matches!(err, CudaError::OutOfMemory { .. }), "{err:?}");
    assert!(registry.get(a).is_some());
}

#[test]
#[ignore = "needs a CUDA device"]
fn evicted_graph_stays_alive_while_held() {
    let registry = GraphRegistry::new(device(), k4_bytes());
    let a = registry.load(k4()).unwrap();
    let held = registry.get(a).unwrap();
    registry.load(k4()).unwrap(); // evicts a
    assert!(registry.get(a).is_none());
    assert_eq!(held.num_nodes, 4); // still usable
    let offsets = held.stream.clone_dtoh(&held.offsets).unwrap();
    assert_eq!(offsets, vec![0, 3, 6, 9, 12]);
}

#[test]
#[ignore = "needs a CUDA device"]
fn directed_graph_uploads_its_reverse() {
    let registry = GraphRegistry::new(device(), 1 << 20);
    let handle = registry.load(directed_path3()).unwrap(); // 0 -> 1 -> 2
    let graph = registry.get(handle).unwrap();
    assert_eq!(graph.shape, GraphShape::Directed);
    let reverse = graph.reverse.as_ref().unwrap();
    assert_eq!(
        graph.stream.clone_dtoh(&reverse.offsets).unwrap(),
        vec![0, 0, 1, 2]
    );
    assert_eq!(
        graph.stream.clone_dtoh(&reverse.sources).unwrap(),
        vec![0, 1]
    );
    assert_eq!(
        graph.device_bytes(),
        required_bytes(3, 2, GraphShape::Directed)
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn symmetric_graph_has_no_reverse() {
    let registry = GraphRegistry::new(device(), 1 << 20);
    let handle = registry.load(k4()).unwrap();
    let graph = registry.get(handle).unwrap();
    assert!(graph.reverse.is_none());
    assert_eq!(graph.device_bytes(), k4_bytes());
}

#[test]
#[ignore = "needs a CUDA device"]
fn empty_graph_loads() {
    let registry = GraphRegistry::new(device(), 1 << 20);
    let handle = registry
        .load(CsrArrays {
            offsets: vec![0],
            targets: vec![],
            num_nodes: 0,
            num_edges: 0,
            shape: GraphShape::Symmetric,
        })
        .unwrap();
    assert_eq!(registry.get(handle).unwrap().num_nodes, 0);
}

#[test]
#[ignore = "needs a CUDA device"]
fn malformed_graph_is_refused() {
    let registry = GraphRegistry::new(device(), 1 << 20);
    let mut csr = k4();
    csr.targets[0] = 9;
    assert!(matches!(registry.load(csr), Err(CudaError::InvalidCsr(_))));
    assert_eq!(registry.len(), 0);
}

#[test]
fn default_budget_is_half_of_total_memory() {
    assert_eq!(GraphRegistry::default_budget(16 << 30), 8 << 30);
}

/// A symmetric graph of about two million entries (big enough that uploads
/// overlap when several threads load at once).
fn big() -> CsrArrays {
    let mut state = 7u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % 100_000) as u32
    };
    let pairs: Vec<(u32, u32)> = (0..1_000_000).map(|_| (next(), next())).collect();
    from_edge_pairs(&pairs, 100_000, true)
}

/// Regression (final review): a load that found another upload in flight
/// evicted every resident graph and still failed with `OutOfMemory`, so the
/// outcome depended on timing. Each graph here fits the budget alone, so every
/// load must succeed, waiting for the uploads in flight when it has to.
#[test]
#[ignore = "needs a CUDA device"]
fn concurrent_loads_near_the_budget_all_succeed() {
    let csr = big();
    let bytes = required_bytes(csr.num_nodes, csr.num_edges, GraphShape::Symmetric);
    let registry = GraphRegistry::new(device(), bytes * 3 / 2); // one fits, two do not
    let results: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| registry.load(csr.clone())))
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    for result in &results {
        assert!(result.is_ok(), "{result:?}");
    }
    assert_eq!(registry.len(), 1);
    assert_eq!(registry.resident_bytes(), bytes);
}

/// The working memory of a run counts against the budget: other graphs are
/// evicted to make room, never the graph being run.
#[test]
#[ignore = "needs a CUDA device"]
fn run_reservation_evicts_others_and_keeps_the_graph() {
    let bytes = k4_bytes();
    let registry = GraphRegistry::new(device(), 3 * bytes);
    let a = registry.load(k4()).unwrap();
    let b = registry.load(k4()).unwrap();
    let c = registry.load(k4()).unwrap();
    registry.get(a).unwrap(); // b is now the least recently used
    {
        let reservation = registry.reserve_for_run(c, bytes, None).unwrap();
        assert_eq!(reservation.graph().num_nodes, 4);
        assert!(registry.get(b).is_none(), "b should make room");
        assert!(registry.get(a).is_some() && registry.get(c).is_some());
        assert_eq!(registry.resident_bytes(), 2 * bytes);
    }
    // Released: a new graph fits again without evicting.
    registry.load(k4()).unwrap();
    assert!(registry.get(a).is_some() && registry.get(c).is_some());
}

#[test]
#[ignore = "needs a CUDA device"]
fn run_reservation_larger_than_budget_is_out_of_memory() {
    let bytes = k4_bytes();
    let registry = GraphRegistry::new(device(), 2 * bytes);
    let a = registry.load(k4()).unwrap();
    let err = registry.reserve_for_run(a, 2 * bytes, None).err().unwrap();
    assert!(matches!(err, CudaError::OutOfMemory { .. }), "{err:?}");
    assert!(registry.get(a).is_some());
    assert!(registry.reserve_for_run(a, 0, None).is_ok());
}

/// Regression: the sum of the graph and its working memory overflowed.
#[test]
#[ignore = "needs a CUDA device"]
fn run_reservation_of_any_size_is_out_of_memory() {
    let registry = GraphRegistry::new(device(), 2 * k4_bytes());
    let a = registry.load(k4()).unwrap();
    let err = registry.reserve_for_run(a, usize::MAX, None).err().unwrap();
    assert!(matches!(err, CudaError::OutOfMemory { .. }), "{err:?}");
}

/// Regression: a run that waited for room did not look at its deadline.
#[test]
#[ignore = "needs a CUDA device"]
fn waiting_for_room_stops_at_the_deadline() {
    let bytes = k4_bytes();
    let registry = GraphRegistry::new(device(), 2 * bytes);
    let a = registry.load(k4()).unwrap();
    std::thread::scope(|scope| {
        let first = registry.reserve_for_run(a, bytes, None).unwrap();
        scope.spawn(move || {
            std::thread::sleep(Duration::from_secs(1));
            drop(first);
        });
        let start = Instant::now();
        let second = registry.reserve_for_run(a, bytes, Some(start + Duration::from_millis(50)));
        let waited = start.elapsed();
        assert!(matches!(second, Err(CudaError::DeadlineExceeded)));
        assert!(waited < Duration::from_millis(500), "waited {waited:?}");
    });
    // The failed wait left nothing reserved.
    assert!(registry.reserve_for_run(a, bytes, None).is_ok());
}

/// Regression: loading a graph evicted the one a run was using. Its memory
/// stayed in use but no longer counted, so the budget was exceeded.
#[test]
#[ignore = "needs a CUDA device"]
fn a_graph_is_not_evicted_during_a_run() {
    let bytes = k4_bytes();
    let registry = GraphRegistry::new(device(), bytes);
    let a = registry.load(k4()).unwrap();
    let run = registry.reserve_for_run(a, 0, None).unwrap();
    std::thread::scope(|scope| {
        let load = scope.spawn(|| registry.load(k4()));
        std::thread::sleep(Duration::from_millis(200));
        let waited = !load.is_finished();
        let kept = registry.get(a).is_some();
        drop(run);
        load.join().unwrap().unwrap();
        assert!(waited, "the load did not wait for the run");
        assert!(kept, "the graph was evicted during its run");
    });
    assert!(registry.get(a).is_none());
    assert_eq!(registry.resident_bytes(), bytes);
}

/// A graph dropped during a run is gone for callers at once, and its memory
/// counts until the last run on it ends.
#[test]
#[ignore = "needs a CUDA device"]
fn a_graph_dropped_during_a_run_counts_until_the_run_ends() {
    let bytes = k4_bytes();
    let registry = GraphRegistry::new(device(), 2 * bytes);
    let a = registry.load(k4()).unwrap();
    let first = registry.reserve_for_run(a, 0, None).unwrap();
    let second = registry.reserve_for_run(a, 0, None).unwrap();
    assert!(registry.drop_graph(a));
    assert!(!registry.drop_graph(a));
    assert!(registry.get(a).is_none() && registry.is_empty());
    assert!(matches!(
        registry.reserve_for_run(a, 0, None),
        Err(CudaError::UnknownHandle(_))
    ));
    assert_eq!(registry.resident_bytes(), bytes);
    drop(first);
    assert_eq!(registry.resident_bytes(), bytes);
    drop(second);
    assert_eq!(registry.resident_bytes(), 0);
}

/// Regression: a run waiting for room was not woken when its graph went, by
/// `drop_graph` or to make room for another run, and slept until a run ended.
#[test]
#[ignore = "needs a CUDA device"]
fn waiting_for_room_stops_when_the_graph_goes() {
    let bytes = k4_bytes();
    for evict in [false, true] {
        let registry = GraphRegistry::new(device(), 4 * bytes);
        let a = registry.load(k4()).unwrap();
        let b = registry.load(k4()).unwrap();
        let running = registry.reserve_for_run(a, bytes, None).unwrap();
        std::thread::scope(|scope| {
            // The deadline only ends the test when the wait is not woken.
            let deadline = Instant::now() + Duration::from_secs(5);
            let registry = &registry;
            let waiting =
                scope.spawn(move || registry.reserve_for_run(b, 3 * bytes, Some(deadline)).err());
            std::thread::sleep(Duration::from_millis(200));
            assert!(!waiting.is_finished());
            let second = if evict {
                Some(registry.reserve_for_run(a, 2 * bytes, None).unwrap())
            } else {
                assert!(registry.drop_graph(b));
                None
            };
            let gone = Instant::now();
            let error = waiting.join().unwrap();
            let waited = gone.elapsed();
            assert!(
                matches!(error, Some(CudaError::UnknownHandle(_))),
                "evict {evict}: {error:?}"
            );
            assert!(waited < Duration::from_secs(1), "evict {evict}: {waited:?}");
            drop(second);
        });
        drop(running);
    }
}
