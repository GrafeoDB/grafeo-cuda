//! The GPU graph registry: shaped uploads, handles that are never reused, the
//! memory budget and least-recently-used eviction. Every test needs a GPU.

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
