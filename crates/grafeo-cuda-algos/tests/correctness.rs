//! Correctness tests: compare GPU algorithm results against Grafeo's CPU
//! implementations (`grafeo_adapters::plugins::algorithms`) on the same graph.
//!
//! Graphs are built in an in-memory Grafeo database, exported with
//! `export_simple_undirected` or `export_directed_multigraph`, and CSR index `i`
//! is mapped back to `store.node_ids()[i]`.
//! Undirected edges are stored in both directions because Grafeo's CPU BFS and
//! PageRank follow outgoing edges only.
//!
//! Every test needs a CUDA device and is ignored by default. Run them with
//! `cargo test -p grafeo-cuda-algos -- --ignored` on a machine with a GPU.

use std::collections::{BTreeSet, HashMap};
use std::time::{Duration, Instant};

use grafeo_adapters::plugins::algorithms;
use grafeo_common::types::{EdgeId, NodeId, Value};
use grafeo_engine::GrafeoDB;
use grafeo_engine::database::BatchEdge;

struct Db(pub GrafeoDB);

impl Db {
    fn new() -> Self {
        Self(GrafeoDB::new_in_memory())
    }

    fn create_node(&self, labels: &[&str]) -> NodeId {
        self.0.create_node(labels).unwrap()
    }

    fn create_edge(&self, src: NodeId, dst: NodeId, edge_type: &str) -> EdgeId {
        self.0
            .batch_create_edges(vec![BatchEdge::new(src, dst, edge_type)])
            .unwrap()[0]
    }

    fn delete_node_edges(&self, id: NodeId) {
        self.0
            .session()
            .execute_with_params(
                "MATCH (n)-[r]-() WHERE id(n) = $id DELETE r",
                HashMap::from([("id".to_string(), Value::from(id.0 as i64))]),
            )
            .unwrap();
    }

    fn delete_node(&self, id: NodeId) -> bool {
        let result = self
            .0
            .session()
            .execute_with_params(
                "MATCH (n) WHERE id(n) = $id RETURN count(n) AS c",
                HashMap::from([("id".to_string(), Value::from(id.0 as i64))]),
            )
            .unwrap();
        let existed = matches!(
            result.into_rows().first().and_then(|row| row.first()),
            Some(Value::Int64(1))
        );
        if existed {
            self.0
                .session()
                .execute_with_params(
                    "MATCH (n) WHERE id(n) = $id DETACH DELETE n",
                    HashMap::from([("id".to_string(), Value::from(id.0 as i64))]),
                )
                .unwrap();
        }
        existed
    }

    fn node_ids(&self) -> Vec<NodeId> {
        let snap = self.0.snapshot().unwrap();
        snap.store().node_ids(snap.view()).unwrap()
    }

    fn snap(&self) -> grafeo_engine::Snapshot {
        self.0.snapshot().unwrap()
    }

    fn export(&self, symmetric: bool) -> CsrArrays {
        let snap = self.snap();
        if symmetric {
            export_simple_undirected(snap.store(), snap.view()).unwrap()
        } else {
            export_directed_multigraph(snap.store(), snap.view()).unwrap()
        }
    }
}
use proptest::prelude::*;

use grafeo_cuda_algos::{
    betweenness, bfs, clustering, community, components, k_core, k_truss, pagerank,
    triangle_counting,
};
use grafeo_cuda_core::{
    CsrArrays, CudaError, GpuDevice, GpuGraph, export_directed_multigraph,
    export_simple_undirected, from_edge_pairs, from_edge_pairs_oriented,
};

// ---- graph builders ----

/// Creates `n` nodes and stores every edge in both directions (a self-loop once).
fn undirected(n: usize, edges: &[(usize, usize)]) -> Db {
    let store = Db::new();
    let ids: Vec<_> = (0..n).map(|_| store.create_node(&["Node"])).collect();
    for &(a, b) in edges {
        store.create_edge(ids[a], ids[b], "EDGE");
        if a != b {
            store.create_edge(ids[b], ids[a], "EDGE");
        }
    }
    store
}

fn complete_edges(n: usize) -> Vec<(usize, usize)> {
    (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
        .collect()
}

fn create_complete(n: usize) -> Db {
    undirected(n, &complete_edges(n))
}

fn create_path(n: usize) -> Db {
    let edges: Vec<_> = (1..n).map(|i| (i - 1, i)).collect();
    undirected(n, &edges)
}

/// Named small graphs with known structure.
fn catalog() -> Vec<(&'static str, Db)> {
    let petersen = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 0),
        (0, 5),
        (1, 6),
        (2, 7),
        (3, 8),
        (4, 9),
        (5, 7),
        (7, 9),
        (9, 6),
        (6, 8),
        (8, 5),
    ];
    let star: Vec<_> = (1..9).map(|leaf| (0, leaf)).collect();
    let wheel: Vec<_> = (1..=6).flat_map(|i| [(0, i), (i, i % 6 + 1)]).collect();
    let mut two_k4 = complete_edges(4);
    two_k4.extend(complete_edges(4).into_iter().map(|(a, b)| (a + 4, b + 4)));
    two_k4.push((3, 4));
    let mut k4_with_tail = complete_edges(4);
    k4_with_tail.extend([(3, 4), (4, 5)]);

    vec![
        ("single node", undirected(1, &[])),
        ("edgeless", undirected(4, &[])),
        ("K4", create_complete(4)),
        ("K5", create_complete(5)),
        ("K7", create_complete(7)),
        ("path", create_path(10)),
        ("petersen", undirected(10, &petersen)),
        ("star", undirected(9, &star)),
        ("wheel", undirected(7, &wheel)),
        (
            "diamond",
            undirected(4, &[(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]),
        ),
        (
            "bowtie",
            undirected(5, &[(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4)]),
        ),
        (
            "triangle, edge and isolated nodes",
            undirected(7, &[(0, 1), (1, 2), (0, 2), (3, 4)]),
        ),
        ("two K4 joined by a bridge", undirected(8, &two_k4)),
        ("K4 with a tail", undirected(6, &k4_with_tail)),
    ]
}

/// A graph exercising the export edge cases: self-loops, parallel edges and a
/// deleted node. Node 2 is deleted, so the live nodes are 0, 1, 3, 4, 5, 6
/// (CSR indices 0..6). With `detach` false its edges stay behind in the store.
fn messy(self_loops: bool, parallel_edges: bool, detach: bool) -> Db {
    let store = undirected(
        7,
        &[
            (0, 1),
            (1, 3),
            (0, 3),
            (3, 4),
            (4, 5),
            (5, 3),
            (1, 2),
            (2, 6),
            (6, 0),
            (5, 6),
            (4, 6),
        ],
    );
    let ids = store.node_ids();
    if self_loops {
        store.create_edge(ids[0], ids[0], "LOOP");
        store.create_edge(ids[4], ids[4], "LOOP");
    }
    if parallel_edges {
        store.create_edge(ids[0], ids[1], "AGAIN");
        store.create_edge(ids[4], ids[3], "AGAIN");
        store.create_edge(ids[5], ids[6], "AGAIN");
        store.create_edge(ids[6], ids[5], "AGAIN");
    }
    if detach {
        store.delete_node_edges(ids[2]);
    }
    assert!(store.delete_node(ids[2]));
    store
}

// ---- GPU plumbing ----

fn device() -> GpuDevice {
    GpuDevice::new(0).expect("no CUDA device found")
}

fn upload(store: &Db, device: &GpuDevice) -> (CsrArrays, GpuGraph) {
    let csr = store.export(true);
    let gpu = GpuGraph::from_csr_arrays(csr.clone(), device).expect("GPU transfer failed");
    (csr, gpu)
}

/// Maps each node id (from `store.node_ids()`) to its CSR index.
fn index_of<Id: std::hash::Hash + Eq>(ids: Vec<Id>) -> HashMap<Id, u32> {
    ids.into_iter()
        .enumerate()
        .map(|(i, id)| (id, i as u32))
        .collect()
}

// ---- comparisons ----

fn check_triangles(name: &str, cpu_store: &Db, csr: &CsrArrays, gpu: &GpuGraph) {
    let snap = cpu_store.snap();
    let cpu = algorithms::total_triangles(snap.store(), snap.view()).unwrap();
    let edge_parallel = triangle_counting::triangle_count(gpu, None).unwrap();
    assert_eq!(edge_parallel.total_triangles, cpu, "{name}: triangle_count");

    // Same graph through the degree-oriented builder and kernel.
    let mut pairs = Vec::new();
    for u in 0..csr.num_nodes {
        let range = csr.offsets[u as usize] as usize..csr.offsets[u as usize + 1] as usize;
        pairs.extend(
            csr.targets[range]
                .iter()
                .filter(|&&v| v > u)
                .map(|&v| (u, v)),
        );
    }
    let oriented = from_edge_pairs_oriented(&pairs, csr.num_nodes);
    let oriented_gpu = GpuGraph::from_csr_arrays(oriented, &device()).unwrap();
    let oriented_result = triangle_counting::triangle_count_oriented(&oriented_gpu).unwrap();
    assert_eq!(
        oriented_result.total_triangles, cpu,
        "{name}: triangle_count_oriented"
    );
}

fn check_bfs(name: &str, cpu_store: &Db, gpu: &GpuGraph, source: u32) {
    let ids = cpu_store.node_ids();
    let index = index_of(ids.clone());
    let snap = cpu_store.snap();
    let layers = algorithms::bfs_layers(snap.store(), snap.view(), ids[source as usize]).unwrap();
    let mut expected = vec![-1i32; ids.len()];
    for (depth, layer) in layers.iter().enumerate() {
        for id in layer {
            expected[index[id] as usize] = depth as i32;
        }
    }

    let result = bfs::bfs(gpu, source).unwrap();
    assert_eq!(result.distances, expected, "{name}: BFS from {source}");
    let reachable = expected.iter().filter(|&&d| d >= 0).count() as u32;
    assert_eq!(
        result.reachable, reachable,
        "{name}: reachable from {source}"
    );
    assert_eq!(
        result.max_depth,
        layers.len() as i32 - 1,
        "{name}: max depth from {source}"
    );
}

/// GPU PageRank on the graph shape the CPU reads for `directed` (the directed
/// multigraph, or the simple undirected graph), against Grafeo's CPU
/// PageRank with the same arguments.
fn check_pagerank(name: &str, cpu_store: &Db, directed: bool) {
    let ids = cpu_store.node_ids();
    let snap = cpu_store.snap();
    let cpu = algorithms::pagerank(snap.store(), snap.view(), 0.85, 100, 1e-6, directed).unwrap();
    let csr = cpu_store.export(!directed);
    let gpu = GpuGraph::from_csr_arrays(csr, &device()).expect("GPU transfer failed");
    let result = pagerank::pagerank(&gpu, 0.85, 100, 1e-6, None).unwrap();
    assert_eq!(result.ranks.len(), ids.len(), "{name}: rank count");
    for (index, node) in ids.iter().enumerate() {
        let diff = (result.ranks[index] - cpu[node]).abs();
        assert!(
            diff <= 1e-12,
            "{name} (directed {directed}): node {node:?} gpu {} cpu {}",
            result.ranks[index],
            cpu[node]
        );
    }
}

/// A seeded directed multigraph (duplicates and self-loops kept), from a small
/// inline LCG so no random-number crate is needed.
fn random_graph(nodes: u32, edges: usize, seed: u64) -> CsrArrays {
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

fn upload_directed(csr: &CsrArrays) -> GpuGraph {
    GpuGraph::from_csr_arrays(csr.clone(), &device()).expect("GPU transfer failed")
}

/// A database with `n` nodes and exactly these directed edges.
fn directed_db(n: usize, edges: &[(usize, usize)]) -> Db {
    let store = Db::new();
    let ids: Vec<_> = (0..n).map(|_| store.create_node(&["Node"])).collect();
    for &(a, b) in edges {
        store.create_edge(ids[a], ids[b], "EDGE");
    }
    store
}

fn check_k_truss(name: &str, cpu_store: &Db, gpu: &GpuGraph) {
    let index = index_of(cpu_store.node_ids());
    for k in 3..=8u32 {
        let snap = cpu_store.snap();
        let cpu: BTreeSet<(u32, u32)> = algorithms::k_truss(snap.store(), snap.view(), k as usize)
            .unwrap()
            .into_iter()
            .map(|(a, b)| {
                let (u, v) = (index[&a], index[&b]);
                (u.min(v), u.max(v))
            })
            .collect();
        let result = k_truss::k_truss(gpu, k, None).unwrap();
        let gpu_edges: BTreeSet<(u32, u32)> = result.edges.iter().copied().collect();
        assert_eq!(
            result.edges.len(),
            gpu_edges.len(),
            "{name}: duplicate edges"
        );
        assert_eq!(gpu_edges, cpu, "{name}: {k}-truss");
    }
}

/// GPU truss decomposition against Grafeo's CPU `ktruss_decomposition`, then
/// every k-truss from 3 to one past the largest against `KTrussResult::k_truss`.
fn check_truss_decomposition(name: &str, cpu_store: &Db, gpu: &GpuGraph) {
    let ids = cpu_store.node_ids();
    let snap = cpu_store.snap();
    let cpu = algorithms::ktruss_decomposition(snap.store(), snap.view()).unwrap();
    let result = k_truss::truss_decomposition(gpu, None).unwrap();
    assert_eq!(
        result.max_truss as usize, cpu.max_truss,
        "{name}: max truss"
    );
    assert_eq!(
        result.edges.len(),
        cpu.truss_numbers.len(),
        "{name}: edge count"
    );
    for &(u, v, truss) in &result.edges {
        assert!(u < v, "{name}: edge ({u}, {v}) not ordered");
        let (a, b) = (ids[u as usize], ids[v as usize]);
        let pair = (a.min(b), a.max(b));
        assert_eq!(
            truss as usize, cpu.truss_numbers[&pair],
            "{name}: truss number of {pair:?}"
        );
    }
    let index = index_of(ids);
    for k in 3..=result.max_truss + 1 {
        let expected: BTreeSet<(u32, u32)> = cpu
            .k_truss(k as usize)
            .into_iter()
            .map(|(a, b)| {
                let (u, v) = (index[&a], index[&b]);
                (u.min(v), u.max(v))
            })
            .collect();
        let gpu_edges: BTreeSet<(u32, u32)> = k_truss::k_truss(gpu, k, None)
            .unwrap()
            .edges
            .into_iter()
            .collect();
        assert_eq!(gpu_edges, expected, "{name}: {k}-truss");
    }
}

/// GPU triangles per node and coefficients against the CPU's, bit for bit.
fn check_clustering(name: &str, cpu_store: &Db, gpu: &GpuGraph) {
    let ids = cpu_store.node_ids();
    let snap = cpu_store.snap();
    let cpu = algorithms::clustering_coefficient(snap.store(), snap.view()).unwrap();
    let result = clustering::clustering_coefficient(gpu, None).unwrap();
    let counts: Vec<u64> = ids.iter().map(|id| cpu.triangle_counts[id]).collect();
    let bits: Vec<u64> = ids
        .iter()
        .map(|id| cpu.coefficients[id].to_bits())
        .collect();
    assert_eq!(result.triangle_counts, counts, "{name}: triangles per node");
    assert_eq!(
        result
            .coefficients
            .iter()
            .map(|c| c.to_bits())
            .collect::<Vec<_>>(),
        bits,
        "{name}: coefficients"
    );
    assert_eq!(result.total_triangles, cpu.total_triangles, "{name}: total");
    assert_eq!(
        result.global_coefficient.to_bits(),
        cpu.global_coefficient.to_bits(),
        "{name}: global coefficient"
    );
}

fn check_k_core(name: &str, cpu_store: &Db, gpu: &GpuGraph) {
    let snap = cpu_store.snap();
    let cpu = algorithms::kcore_decomposition(snap.store(), snap.view()).unwrap();
    let result = k_core::core_numbers(gpu, None).unwrap();
    let expected: Vec<u32> = cpu_store
        .node_ids()
        .iter()
        .map(|id| cpu.core_numbers[id] as u32)
        .collect();
    assert_eq!(result.core_numbers, expected, "{name}: core numbers");
    assert_eq!(result.max_core as usize, cpu.max_core, "{name}: max core");
}

fn check_components(name: &str, cpu_store: &Db, gpu: &GpuGraph) {
    let snap = cpu_store.snap();
    let cpu = algorithms::connected_components(snap.store(), snap.view()).unwrap();
    let result = components::connected_components(gpu, None).unwrap();
    let expected: Vec<u64> = cpu_store.node_ids().iter().map(|id| cpu[id]).collect();
    assert_eq!(result.components, expected, "{name}: components");
    let distinct: BTreeSet<u64> = expected.into_iter().collect();
    assert_eq!(
        result.count,
        distinct.len() as u64,
        "{name}: component count"
    );
}

/// The three algorithms above, which all read the simple undirected graph.
fn check_structure(name: &str, cpu_store: &Db, gpu: &GpuGraph) {
    check_clustering(name, cpu_store, gpu);
    check_k_core(name, cpu_store, gpu);
    check_components(name, cpu_store, gpu);
}

/// GPU betweenness on the directed multigraph against the CPU's.
fn check_betweenness(name: &str, cpu_store: &Db) {
    let gpu = upload_directed(&cpu_store.export(false));
    let snap = cpu_store.snap();
    for normalized in [true, false] {
        let cpu =
            algorithms::betweenness_centrality(snap.store(), snap.view(), normalized).unwrap();
        let scores = betweenness::betweenness_centrality(&gpu, normalized, None).unwrap();
        assert_eq!(scores.len(), cpu.len(), "{name}: score count");
        for (node, score) in cpu_store.node_ids().iter().zip(scores) {
            let diff = (score - cpu[node]).abs();
            assert!(
                diff <= 1e-9 * cpu[node].abs(),
                "{name} (normalized {normalized}): node {node:?} gpu {score} cpu {}",
                cpu[node]
            );
        }
    }
}

/// Modularity of a partition, computed from the edge list alone.
fn modularity_of(csr: &CsrArrays, communities: &[u64], resolution: f64) -> f64 {
    let count = communities.iter().max().map_or(0, |&max| max as usize + 1);
    let (mut inside, mut total) = (vec![0.0; count], vec![0.0; count]);
    for u in 0..csr.num_nodes as usize {
        for &v in &csr.targets[csr.offsets[u] as usize..csr.offsets[u + 1] as usize] {
            let (a, b) = (communities[u] as usize, communities[v as usize] as usize);
            total[a] += 1.0;
            total[b] += 1.0;
            if a == b {
                inside[a] += 2.0;
            }
        }
    }
    let doubled = 2.0 * csr.targets.len() as f64;
    if doubled == 0.0 {
        return 0.0;
    }
    (0..count)
        .map(|c| inside[c] / doubled - resolution * (total[c] / doubled).powi(2))
        .sum()
}

/// Communities are numbered 0, 1, 2, ... by their first node; returns how many.
fn assert_numbered_by_first_node(name: &str, communities: &[u64]) -> u64 {
    let mut next = 0;
    for &community in communities {
        assert!(community <= next, "{name}: {community} before {next}");
        next = next.max(community + 1);
    }
    next
}

/// Louvain: the CPU's own answer on a small graph; on a larger one a valid
/// partition whose modularity is as reported and at least 95% of the CPU's.
fn check_louvain(name: &str, cpu_store: &Db) {
    let csr = cpu_store.export(false);
    let gpu = upload_directed(&csr);
    let snap = cpu_store.snap();
    for resolution in [1.0, 0.5, 1.7] {
        let cpu = algorithms::louvain(snap.store(), snap.view(), resolution).unwrap();
        let result = community::louvain(&gpu, resolution, None).unwrap();
        assert_eq!(result.communities.len(), csr.num_nodes as usize, "{name}");
        if 2 * csr.targets.len() <= community::HOST_ENTRIES {
            let ids = cpu_store.node_ids();
            let expected: Vec<u64> = ids.iter().map(|id| cpu.communities[id]).collect();
            assert_eq!(result.communities, expected, "{name}: communities");
            assert_eq!(
                result.modularity.to_bits(),
                cpu.modularity.to_bits(),
                "{name}: modularity"
            );
        }
        let count = assert_numbered_by_first_node(name, &result.communities);
        assert_eq!(result.count, count, "{name}: community count");
        let quality = modularity_of(&csr, &result.communities, resolution);
        assert!(
            (result.modularity - quality).abs() <= 1e-12,
            "{name}: says {}, is {quality}",
            result.modularity
        );
        assert!(
            cpu.modularity <= 0.0 || quality >= 0.95 * cpu.modularity,
            "{name} (resolution {resolution}): gpu {quality} cpu {}",
            cpu.modularity
        );
    }
}

/// Label propagation: every node ends with the smallest of its most frequent
/// neighbour labels' groups, which is where the CPU stops too.
fn check_label_propagation(name: &str, csr: &CsrArrays) {
    let gpu = upload_directed(csr);
    let labels = community::label_propagation(&gpu, 0, None).unwrap();
    assert_numbered_by_first_node(name, &labels);
    let mut counts = vec![HashMap::<u64, usize>::new(); csr.num_nodes as usize];
    for u in 0..csr.num_nodes as usize {
        for &v in &csr.targets[csr.offsets[u] as usize..csr.offsets[u + 1] as usize] {
            *counts[u].entry(labels[v as usize]).or_default() += 1;
            *counts[v as usize].entry(labels[u]).or_default() += 1;
        }
    }
    for (node, counts) in counts.iter().enumerate() {
        if let Some(most) = counts.values().max() {
            assert_eq!(
                counts.get(&labels[node]),
                Some(most),
                "{name}: node {node} has another label than most of its neighbours"
            );
        }
    }
}

// ---- existing spot checks ----

#[test]
#[ignore = "needs a CUDA device"]
fn test_triangles_k4_cpu_vs_gpu() {
    let store = create_complete(4);
    let (_, gpu) = upload(&store, &device());
    let snap = store.snap();
    let cpu_count = algorithms::total_triangles(snap.store(), snap.view()).unwrap();
    let gpu_result = triangle_counting::triangle_count(&gpu, None).unwrap();
    assert_eq!(cpu_count, 4);
    assert_eq!(gpu_result.total_triangles, cpu_count);
}

#[test]
#[ignore = "needs a CUDA device"]
fn test_triangles_k5_cpu_vs_gpu() {
    let store = create_complete(5);
    let (_, gpu) = upload(&store, &device());
    let snap = store.snap();
    let cpu_count = algorithms::total_triangles(snap.store(), snap.view()).unwrap();
    let gpu_result = triangle_counting::triangle_count(&gpu, None).unwrap();
    assert_eq!(cpu_count, 10);
    assert_eq!(gpu_result.total_triangles, cpu_count);
}

#[test]
#[ignore = "needs a CUDA device"]
fn test_bfs_path_cpu_vs_gpu() {
    let store = create_path(6);
    let (_, gpu) = upload(&store, &device());
    let gpu_result = bfs::bfs(&gpu, 0).unwrap();
    assert_eq!(gpu_result.max_depth, 5);
    assert_eq!(gpu_result.reachable, 6);
    check_bfs("path", &store, &gpu, 0);
}

#[test]
#[ignore = "needs a CUDA device"]
fn test_pagerank_k4_cpu_vs_gpu() {
    let store = create_complete(4);
    let (_, gpu) = upload(&store, &device());
    let gpu_result = pagerank::pagerank(&gpu, 0.85, 100, 1e-6, None).unwrap();
    assert!(gpu_result.converged, "GPU PageRank should converge on K4");
    check_pagerank("K4", &store, false);
    check_pagerank("K4", &store, true);
}

#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_all_dangling() {
    let store = directed_db(5, &[]);
    let gpu = upload_directed(&store.export(false));
    let result = pagerank::pagerank(&gpu, 0.85, 100, 1e-6, None).unwrap();
    assert!(result.converged);
    assert!(result.ranks.iter().all(|&rank| (rank - 0.2).abs() <= 1e-15));
    check_pagerank("all dangling", &store, true);
}

#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_self_loop_only() {
    let store = directed_db(3, &[(0, 0), (1, 1), (2, 2)]);
    check_pagerank("self-loops only", &store, true);
    check_pagerank("self-loops only", &store, false);
}

#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_empty_graph() {
    let gpu = upload_directed(&directed_db(0, &[]).export(false));
    let result = pagerank::pagerank(&gpu, 0.85, 100, 1e-6, None).unwrap();
    assert_eq!(result.ranks, Vec::<f64>::new());
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
}

#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_is_bitwise_repeatable() {
    let gpu = upload_directed(&random_graph(2_000, 20_000, 7));
    let first = pagerank::pagerank(&gpu, 0.85, 100, 1e-9, None).unwrap();
    let second = pagerank::pagerank(&gpu, 0.85, 100, 1e-9, None).unwrap();
    let bits =
        |r: &pagerank::PageRankResult| r.ranks.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&first), bits(&second));
    assert_eq!(first.iterations, second.iterations);
}

#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_past_deadline_fails_before_launch() {
    let gpu = upload_directed(&random_graph(100, 500, 1));
    let past = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
    assert!(matches!(
        pagerank::pagerank(&gpu, 0.85, 100, 1e-6, Some(past)),
        Err(CudaError::DeadlineExceeded)
    ));
}

#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_stops_at_deadline_between_iterations() {
    let gpu = upload_directed(&random_graph(200_000, 2_000_000, 5));
    let soon = Instant::now() + Duration::from_millis(5);
    // tolerance 0.0 never converges, so only the deadline can stop it
    assert!(matches!(
        pagerank::pagerank(&gpu, 0.85, u32::MAX, 0.0, Some(soon)),
        Err(CudaError::DeadlineExceeded)
    ));
}

#[test]
#[ignore = "needs a CUDA device"]
fn test_ktruss_k5_cpu_vs_gpu() {
    let store = create_complete(5);
    let (_, gpu) = upload(&store, &device());
    assert_eq!(k_truss::k_truss(&gpu, 5, None).unwrap().edges.len(), 10);
    assert_eq!(
        k_truss::k_truss(&gpu, 6, None).unwrap().edges,
        Vec::<(u32, u32)>::new()
    );
    check_k_truss("K5", &store, &gpu);
}

// ---- catalog sweeps ----

#[test]
#[ignore = "needs a CUDA device"]
fn triangles_match_cpu_on_catalog() {
    let device = device();
    for (name, store) in catalog() {
        let (csr, gpu) = upload(&store, &device);
        check_triangles(name, &store, &csr, &gpu);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn bfs_matches_cpu_on_catalog_from_every_source() {
    let device = device();
    for (name, store) in catalog() {
        let (csr, gpu) = upload(&store, &device);
        for source in 0..csr.num_nodes {
            check_bfs(name, &store, &gpu, source);
        }
    }
}

/// Regression: the GPU kernel dropped the rank of dangling (here: isolated)
/// nodes, so ranks no longer summed to 1 and disagreed with Grafeo's CPU
/// PageRank, which spreads that rank over all nodes.
#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_matches_cpu_on_catalog_undirected() {
    for (name, store) in catalog() {
        check_pagerank(name, &store, false);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_matches_cpu_on_catalog_directed() {
    for (name, store) in catalog() {
        check_pagerank(name, &store, true);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn pagerank_matches_cpu_with_parallel_edges_and_self_loops() {
    let store = messy(true, true, false);
    check_pagerank("messy", &store, true);
    check_pagerank("messy", &store, false);
}

#[test]
#[ignore = "needs a CUDA device"]
fn k_truss_matches_cpu_on_catalog() {
    let device = device();
    for (name, store) in catalog() {
        let (_, gpu) = upload(&store, &device);
        check_k_truss(name, &store, &gpu);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn truss_decomposition_matches_cpu_on_catalog() {
    let device = device();
    for (name, store) in catalog() {
        let (_, gpu) = upload(&store, &device);
        check_truss_decomposition(name, &store, &gpu);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn truss_decomposition_matches_cpu_on_messy_graphs() {
    let device = device();
    for self_loops in [false, true] {
        for parallel_edges in [false, true] {
            for detach in [false, true] {
                let store = messy(self_loops, parallel_edges, detach);
                let (csr, gpu) = upload(&store, &device);
                let name = format!("messy {self_loops} {parallel_edges} {detach}");
                check_truss_decomposition(&name, &store, &gpu);
                check_triangles(&name, &store, &csr, &gpu);
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn truss_of_graph_without_edges() {
    let (_, gpu) = upload(&undirected(5, &[]), &device());
    let result = k_truss::truss_decomposition(&gpu, None).unwrap();
    assert_eq!(result.edges, Vec::<(u32, u32, u32)>::new());
    assert_eq!(result.max_truss, 0);
}

#[test]
#[ignore = "needs a CUDA device"]
fn triangle_and_truss_refuse_directed_shape() {
    let gpu = upload_directed(&random_graph(10, 30, 3));
    assert!(matches!(
        triangle_counting::triangle_count(&gpu, None),
        Err(CudaError::WrongShape {
            algorithm: "total_triangles",
            ..
        })
    ));
    assert!(matches!(
        k_truss::k_truss(&gpu, 3, None),
        Err(CudaError::WrongShape {
            algorithm: "ktruss",
            ..
        })
    ));
    assert!(matches!(
        k_truss::truss_decomposition(&gpu, None),
        Err(CudaError::WrongShape {
            algorithm: "ktruss",
            ..
        })
    ));
}

#[test]
#[ignore = "needs a CUDA device"]
fn truss_past_deadline_fails() {
    let (_, gpu) = upload(&create_complete(7), &device());
    let past = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
    assert!(matches!(
        k_truss::truss_decomposition(&gpu, Some(past)),
        Err(CudaError::DeadlineExceeded)
    ));
}

/// Regression: the deadline was only checked before the first of the three
/// kernels. The second is one GPU thread over every node, so on four million it
/// takes far longer than the deadline allows.
#[test]
#[ignore = "needs a CUDA device"]
fn triangle_count_checks_the_deadline_between_kernels() {
    let pairs: Vec<(u32, u32)> = (1..4_000_000).map(|v| (v - 1, v)).collect();
    let gpu = symmetric_gpu(&pairs, 4_000_000);
    triangle_counting::triangle_count(&gpu, None).unwrap(); // compiles the kernels
    let soon = Instant::now() + Duration::from_millis(1);
    assert!(matches!(
        triangle_counting::triangle_count(&gpu, Some(soon)),
        Err(CudaError::DeadlineExceeded)
    ));
}

// ---- clustering, k-core and components ----

fn symmetric_gpu(pairs: &[(u32, u32)], nodes: u32) -> GpuGraph {
    GpuGraph::from_csr_arrays(from_edge_pairs(pairs, nodes, true), &device()).unwrap()
}

#[test]
#[ignore = "needs a CUDA device"]
fn structure_matches_cpu_on_catalog() {
    let device = device();
    for (name, store) in catalog() {
        let (_, gpu) = upload(&store, &device);
        check_structure(name, &store, &gpu);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn structure_matches_cpu_on_messy_graphs() {
    let device = device();
    for detach in [false, true] {
        let store = messy(true, true, detach);
        let (_, gpu) = upload(&store, &device);
        check_structure("messy", &store, &gpu);
    }
}

/// Sparse enough for many components, dense enough for cores and triangles.
#[test]
#[ignore = "needs a CUDA device"]
fn structure_matches_cpu_on_larger_random_graphs() {
    let device = device();
    for (nodes, edges, seed) in [(3_000u32, 1_800usize, 11u64), (400, 6_000, 12)] {
        let csr = random_graph(nodes, edges, seed);
        let store = directed_db(nodes as usize, &edge_list(&csr));
        let (_, gpu) = upload(&store, &device);
        check_structure(&format!("random {nodes}"), &store, &gpu);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn structure_of_a_hub_with_100_000_leaves() {
    let leaves = 100_000u32;
    let pairs: Vec<(u32, u32)> = (1..=leaves).map(|leaf| (0, leaf)).collect();
    let gpu = symmetric_gpu(&pairs, leaves + 1);
    let clustering = clustering::clustering_coefficient(&gpu, None).unwrap();
    assert_eq!(clustering.total_triangles, 0);
    assert!(clustering.coefficients.iter().all(|&c| c == 0.0));
    let cores = k_core::core_numbers(&gpu, None).unwrap();
    assert_eq!(cores.max_core, 1);
    assert!(cores.core_numbers.iter().all(|&core| core == 1));
    let components = components::connected_components(&gpu, None).unwrap();
    assert_eq!(components.count, 1);
}

/// Two long paths: peeling takes 50,000 rounds, components take none.
#[test]
#[ignore = "needs a CUDA device"]
fn structure_of_paths_of_100_000_nodes() {
    let half = 100_000u32;
    let pairs: Vec<(u32, u32)> = (1..2 * half)
        .filter(|&v| v != half)
        .map(|v| (v - 1, v))
        .collect();
    let gpu = symmetric_gpu(&pairs, 2 * half);
    let components = components::connected_components(&gpu, None).unwrap();
    assert_eq!(components.count, 2);
    assert!(
        components
            .components
            .iter()
            .enumerate()
            .all(|(v, &c)| c == u64::from(v as u32 >= half))
    );
    let cores = k_core::core_numbers(&gpu, None).unwrap();
    assert!(cores.core_numbers.iter().all(|&core| core == 1));
}

#[test]
#[ignore = "needs a CUDA device"]
fn structure_of_an_empty_graph() {
    let gpu = symmetric_gpu(&[], 0);
    let clustering = clustering::clustering_coefficient(&gpu, None).unwrap();
    assert_eq!(clustering.global_coefficient, 0.0);
    assert_eq!(clustering.coefficients, Vec::<f64>::new());
    assert_eq!(k_core::core_numbers(&gpu, None).unwrap().max_core, 0);
    assert_eq!(
        components::connected_components(&gpu, None).unwrap().count,
        0
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn structure_refuses_directed_shape_and_past_deadlines() {
    let directed = upload_directed(&random_graph(10, 30, 3));
    let wrong = |algorithm: &str, error: CudaError| {
        assert!(
            matches!(error, CudaError::WrongShape { algorithm: named, .. } if named == algorithm),
            "{algorithm}: {error}"
        );
    };
    wrong(
        "clustering_coefficient",
        clustering::clustering_coefficient(&directed, None).unwrap_err(),
    );
    wrong("kcore", k_core::core_numbers(&directed, None).unwrap_err());
    wrong(
        "connected_components",
        components::connected_components(&directed, None).unwrap_err(),
    );

    let (_, gpu) = upload(&create_complete(7), &device());
    let past = Some(Instant::now().checked_sub(Duration::from_secs(1)).unwrap());
    for error in [
        clustering::clustering_coefficient(&gpu, past).unwrap_err(),
        k_core::core_numbers(&gpu, past).unwrap_err(),
        components::connected_components(&gpu, past).unwrap_err(),
    ] {
        assert!(matches!(error, CudaError::DeadlineExceeded), "{error}");
    }
}

// ---- betweenness ----

#[test]
#[ignore = "needs a CUDA device"]
fn betweenness_matches_cpu_on_catalog_and_messy_graphs() {
    for (name, store) in catalog() {
        check_betweenness(name, &store);
    }
    check_betweenness("messy", &messy(true, true, false));
    // Two edges 0 -> 1 make two shortest paths through 1, against one through 2.
    let parallel = directed_db(4, &[(0, 1), (0, 1), (1, 3), (0, 2), (2, 3)]);
    check_betweenness("parallel edges", &parallel);
}

#[test]
#[ignore = "needs a CUDA device"]
fn betweenness_matches_cpu_on_a_larger_random_graph() {
    let csr = random_graph(500, 2_500, 21);
    let pairs: Vec<(usize, usize)> = edge_list(&csr);
    check_betweenness("random 500", &directed_db(500, &pairs));
}

/// More nodes than run in one batch, and the same bits twice.
#[test]
#[ignore = "needs a CUDA device"]
fn betweenness_is_bitwise_repeatable_over_batches() {
    let nodes = 5_000;
    assert!(betweenness::batch_rows(nodes) < nodes);
    let gpu = upload_directed(&random_graph(nodes, 25_000, 22));
    let bits = || {
        betweenness::betweenness_centrality(&gpu, true, None)
            .unwrap()
            .iter()
            .map(|score| score.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(), bits());
}

#[test]
#[ignore = "needs a CUDA device"]
fn betweenness_on_a_long_path_stops_at_its_deadline() {
    let pairs: Vec<(u32, u32)> = (1..100_000).map(|v| (v - 1, v)).collect();
    let gpu = upload_directed(&from_edge_pairs(&pairs, 100_000, false));
    let start = Instant::now();
    let soon = start + Duration::from_millis(50);
    assert!(matches!(
        betweenness::betweenness_centrality(&gpu, true, Some(soon)),
        Err(CudaError::DeadlineExceeded)
    ));
    assert!(start.elapsed() < Duration::from_secs(5));
}

// ---- communities ----

/// Every directed edge of a CSR as a pair.
fn edge_list(csr: &CsrArrays) -> Vec<(usize, usize)> {
    (0..csr.num_nodes as usize)
        .flat_map(|u| {
            let range = csr.offsets[u] as usize..csr.offsets[u + 1] as usize;
            csr.targets[range].iter().map(move |&v| (u, v as usize))
        })
        .collect()
}

/// 20 groups of 50 nodes: 10 random edges per node inside, 1 to anywhere.
fn planted_partition(seed: u64) -> Vec<(usize, usize)> {
    let random = edge_list(&random_graph(1_000, 11_000, seed));
    random
        .into_iter()
        .enumerate()
        .map(|(i, (u, v))| {
            if i % 11 == 0 {
                (u, v)
            } else {
                (u, u / 50 * 50 + v % 50)
            }
        })
        .collect()
}

#[test]
#[ignore = "needs a CUDA device"]
fn louvain_is_as_good_as_the_cpu() {
    for (name, store) in catalog() {
        check_louvain(name, &store);
    }
    check_louvain("messy", &messy(true, true, false));
    for seed in [31, 32, 33] {
        let store = directed_db(1_000, &planted_partition(seed));
        check_louvain("planted partition", &store);
    }
    let sparse = edge_list(&random_graph(2_000, 6_000, 34));
    check_louvain("random 2000", &directed_db(2_000, &sparse));
}

#[test]
#[ignore = "needs a CUDA device"]
fn communities_of_two_cliques_joined_by_an_edge() {
    let mut edges = complete_edges(5);
    edges.extend(complete_edges(5).into_iter().map(|(a, b)| (a + 5, b + 5)));
    edges.push((4, 5));
    let gpu = upload_directed(&undirected(11, &edges).export(false));
    // Node 10 has no edges.
    let expected = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2];
    assert_eq!(
        community::louvain(&gpu, 1.0, None).unwrap().communities,
        expected
    );
    assert_eq!(
        community::label_propagation(&gpu, 100, None).unwrap(),
        expected
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn label_propagation_settles() {
    for (name, store) in catalog() {
        check_label_propagation(name, &store.export(false));
    }
    check_label_propagation("messy", &messy(true, true, false).export(false));
    let planted: Vec<(u32, u32)> = planted_partition(41)
        .into_iter()
        .map(|(u, v)| (u as u32, v as u32))
        .collect();
    check_label_propagation("planted", &from_edge_pairs(&planted, 1_000, false));
    // Bipartite: moving every node at once would swap the labels for ever.
    let cycle: Vec<(u32, u32)> = (0..100).map(|v| (v, (v + 1) % 100)).collect();
    check_label_propagation("even cycle", &from_edge_pairs(&cycle, 100, false));
    let hub: Vec<(u32, u32)> = (1..=100_000).map(|leaf| (0, leaf)).collect();
    let hub = from_edge_pairs(&hub, 100_001, false);
    let labels = community::label_propagation(&upload_directed(&hub), 100, None).unwrap();
    assert!(labels.iter().all(|&label| label == 0));
}

#[test]
#[ignore = "needs a CUDA device"]
fn communities_are_repeatable() {
    let gpu = upload_directed(&random_graph(10_000, 50_000, 51));
    let first = community::louvain(&gpu, 1.0, None).unwrap();
    let second = community::louvain(&gpu, 1.0, None).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.modularity.to_bits(), second.modularity.to_bits());
    let labels = || community::label_propagation(&gpu, 100, None).unwrap();
    assert_eq!(labels(), labels());
}

/// No resolution, however odd, keeps Louvain running.
#[test]
#[ignore = "needs a CUDA device"]
fn louvain_ends_for_any_resolution() {
    // Moved on the host, and on the GPU.
    for (nodes, edges) in [(200, 1_000), (2_000, 20_000)] {
        let gpu = upload_directed(&random_graph(nodes, edges, 52));
        for resolution in [0.0, -1.0, 1e300, f64::INFINITY, f64::NAN] {
            let result = community::louvain(&gpu, resolution, None).unwrap();
            assert_eq!(result.communities.len(), nodes as usize);
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn directed_algorithms_refuse_symmetric_shape_and_past_deadlines() {
    let past = Some(Instant::now().checked_sub(Duration::from_secs(1)).unwrap());
    let (_, symmetric) = upload(&create_complete(4), &device());
    let directed = upload_directed(&random_graph(10, 30, 3));
    let errors = |graph: &GpuGraph, deadline| {
        [
            betweenness::betweenness_centrality(graph, true, deadline).unwrap_err(),
            community::louvain(graph, 1.0, deadline).unwrap_err(),
            community::label_propagation(graph, 100, deadline).unwrap_err(),
        ]
    };
    for error in errors(&symmetric, None) {
        assert!(matches!(error, CudaError::WrongShape { .. }), "{error}");
    }
    for error in errors(&directed, past) {
        assert!(matches!(error, CudaError::DeadlineExceeded), "{error}");
    }
}

/// Graphs without nodes or edges need no launch.
#[test]
#[ignore = "needs a CUDA device"]
fn directed_algorithms_on_graphs_without_edges() {
    for nodes in [0u32, 1, 4] {
        let gpu = upload_directed(&from_edge_pairs(&[], nodes, false));
        let own: Vec<u64> = (0..u64::from(nodes)).collect();
        assert_eq!(
            betweenness::betweenness_centrality(&gpu, true, None).unwrap(),
            vec![0.0; nodes as usize]
        );
        assert_eq!(
            community::louvain(&gpu, 1.0, None).unwrap().communities,
            own
        );
        assert_eq!(community::label_propagation(&gpu, 100, None).unwrap(), own);
    }
}

// ---- export edge cases end to end ----

/// GPU results on a graph with self-loops, parallel edges and a node deleted
/// without its edges, against Grafeo's CPU algorithms on the same graph.
#[test]
#[ignore = "needs a CUDA device"]
fn messy_graph_matches_cpu() {
    let device = device();
    let store = messy(true, true, false);
    let (csr, gpu) = upload(&store, &device);
    assert_eq!(csr.num_nodes, 6);
    let detached = messy(true, true, true).export(true);
    assert_eq!(
        (&csr.offsets, &csr.targets),
        (&detached.offsets, &detached.targets)
    );

    check_triangles("messy", &store, &csr, &gpu);
    for source in 0..csr.num_nodes {
        check_bfs("messy", &store, &gpu, source);
    }
    check_pagerank("messy", &store, true);
    check_pagerank("messy", &store, false);
    check_k_truss("messy", &store, &gpu);
    check_truss_decomposition("messy", &store, &gpu);
}

#[test]
#[ignore = "needs a CUDA device"]
fn grafeo_db_entry_point_matches_cpu() {
    let store = Db::new();
    let ids: Vec<_> = (0..5).map(|_| store.create_node(&["City"])).collect();
    for (a, b) in complete_edges(4) {
        store.create_edge(ids[a], ids[b], "ROAD");
        store.create_edge(ids[b], ids[a], "ROAD");
    }
    let gpu = GpuGraph::from_grafeo(&store.0, &device()).unwrap();
    assert_eq!(gpu.num_nodes, 5);
    assert_eq!(gpu.num_edges, 12);
    check_triangles("GrafeoDB", &store, &store.export(true), &gpu);
    check_bfs("GrafeoDB", &store, &gpu, 0);
    check_bfs("GrafeoDB", &store, &gpu, 4);
    check_pagerank("GrafeoDB", &store, false);
    check_k_truss("GrafeoDB", &store, &gpu);
}

// ---- property tests ----

fn random_edges() -> impl Strategy<Value = (usize, Vec<(usize, usize)>)> {
    (1usize..16).prop_flat_map(|n| (Just(n), prop::collection::vec((0..n, 0..n), 0..48)))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_on_random_graphs((n, edges) in random_edges()) {
        let device = device();
        let raw = undirected(n, &edges);
        let (csr, gpu) = upload(&raw, &device);

        check_triangles("random", &raw, &csr, &gpu);
        check_bfs("random", &raw, &gpu, 0);
        check_bfs("random", &raw, &gpu, (n - 1) as u32);
        check_pagerank("random", &raw, false);
        check_pagerank("random", &raw, true);
        check_k_truss("random", &raw, &gpu);
        check_truss_decomposition("random", &raw, &gpu);
        check_structure("random", &raw, &gpu);
        check_betweenness("random", &raw);
        check_louvain("random", &raw);
        check_label_propagation("random", &raw.export(false));
    }
}

/// An R-MAT graph with the Graph500 probabilities: a few very large hubs.
fn hub_graph(scale: u32, edges: usize, symmetric: bool) -> CsrArrays {
    let mut state = 7u64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let pairs: Vec<(u32, u32)> = (0..edges)
        .map(|_| {
            (0..scale).fold((0, 0), |(u, v), _| {
                let (down, right) = match random() % 100 {
                    0..57 => (0, 0),
                    57..76 => (0, 1),
                    76..95 => (1, 0),
                    _ => (1, 1),
                };
                (u * 2 + down, v * 2 + right)
            })
        })
        .collect();
    from_edge_pairs(&pairs, 1 << scale, symmetric)
}

fn in_seconds(seconds: u64) -> std::time::Instant {
    std::time::Instant::now() + std::time::Duration::from_secs(seconds)
}

/// Regression: every peeling pass recounted all triangles with one thread per
/// node, so a graph with a few very large hubs took hours.
#[test]
#[ignore = "needs a CUDA device"]
fn truss_decomposition_is_fast_on_hubs() {
    let csr = hub_graph(16, 1 << 20, true);
    let gpu = GpuGraph::from_csr_arrays(csr.clone(), &device()).unwrap();
    let deadline = Some(in_seconds(10));
    let result = k_truss::truss_decomposition(&gpu, deadline).unwrap();
    assert_eq!(result.edges.len(), csr.targets.len() / 2);
    let top = k_truss::k_truss(&gpu, result.max_truss, deadline).unwrap();
    let expected: Vec<_> = result
        .edges
        .iter()
        .filter(|edge| edge.2 == result.max_truss)
        .map(|&(u, v, _)| (u, v))
        .collect();
    assert_eq!(top.edges, expected);
}

/// Regression: one thread added up a hub's links, so Louvain took 20 times as
/// long as the CPU on a graph with a few very large hubs.
#[test]
#[ignore = "needs a CUDA device"]
fn louvain_is_fast_on_hubs() {
    let gpu = upload_directed(&hub_graph(16, 1 << 20, false));
    let result = community::louvain(&gpu, 1.0, Some(in_seconds(3))).unwrap();
    assert!(result.modularity > 0.05, "{}", result.modularity);
    assert_eq!(result, community::louvain(&gpu, 1.0, None).unwrap());
}

/// A hub ends with the label most of its links have, the smallest on a tie.
#[test]
#[ignore = "needs a CUDA device"]
fn label_propagation_settles_hubs_on_their_strongest_label() {
    // Hub 0 links to 3,000 nodes in cliques of 3, 4 and 5, the last ones twice.
    let mut edges = Vec::new();
    let mut next = 1;
    while next < 3_000 {
        for size in [3, 4, 5] {
            for a in next..next + size {
                edges.push((0, a));
                if size == 5 {
                    edges.push((0, a));
                }
                edges.extend((a + 1..next + size).flat_map(|b| [(a, b); 3]));
            }
            next += size;
        }
    }
    let gpu = upload_directed(&from_edge_pairs(&edges, next, false));
    let labels = community::label_propagation(&gpu, 0, None).unwrap();
    let mut links: HashMap<u64, u32> = HashMap::new();
    for &(a, b) in &edges {
        if a == 0 {
            *links.entry(labels[b as usize]).or_default() += 1;
        }
    }
    let most = links.values().max().unwrap();
    assert_eq!(links[&labels[0]], *most);
    assert!(links.len() > 100, "the cliques kept their own labels");
}
