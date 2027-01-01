#[cfg(feature = "grafeo")]
use grafeo_common::types::ReadView;
#[cfg(feature = "grafeo")]
use grafeo_core::graph::{Direction, GraphStore};

use crate::error::CudaError;
use crate::shape::GraphShape;

/// CSR (Compressed Sparse Row) arrays ready for GPU transfer.
///
/// Exported from a Grafeo `GraphStore`. Node IDs are remapped to contiguous
/// 0-based u32 indices.
///
/// Every builder in this module produces a CSR that passes [`validate_csr`]
/// for its [`shape`](Self::shape).
#[derive(Debug, Clone)]
pub struct CsrArrays {
    /// Row pointer array: `offsets[i]` is the start index in `targets` for node `i`.
    /// Length: `num_nodes + 1`. `offsets[num_nodes]` == `targets.len()`.
    pub offsets: Vec<u32>,

    /// Column index array: concatenated sorted neighbor lists.
    /// Length: `num_edges` (directed) or `2 * num_edges` (undirected/symmetric).
    pub targets: Vec<u32>,

    /// Number of nodes (contiguous 0..num_nodes).
    pub num_nodes: u32,

    /// Number of entries in `targets` (may be > logical edge count for symmetric CSR).
    pub num_edges: u32,

    /// How the arrays represent the graph.
    pub shape: GraphShape,
}

impl CsrArrays {
    /// Checks the structural invariants the GPU kernels rely on.
    ///
    /// Equivalent to [`validate_csr`] on `offsets` and `targets` for `shape`,
    /// plus a check that `num_nodes` and `num_edges` agree with the array
    /// lengths.
    pub fn validate(&self) -> Result<(), CudaError> {
        validate_csr(&self.offsets, &self.targets, self.shape)?;
        let nodes = self.offsets.len() - 1;
        if self.num_nodes as usize != nodes {
            return Err(CudaError::InvalidCsr(format!(
                "num_nodes is {} but offsets describe {nodes} nodes",
                self.num_nodes
            )));
        }
        if self.num_edges as usize != self.targets.len() {
            return Err(CudaError::InvalidCsr(format!(
                "num_edges is {} but targets has {} entries",
                self.num_edges,
                self.targets.len()
            )));
        }
        Ok(())
    }
}

/// Checks that `offsets` and `targets` form a well-formed CSR graph of `shape`.
///
/// The GPU kernels index both arrays without bounds checks, so a malformed CSR
/// would make them read (and for some kernels write) outside their buffers.
/// [`GpuGraph`](crate::GpuGraph) calls this before every transfer.
///
/// Requirements for both shapes:
/// - `offsets` is non-empty and `offsets[0] == 0`
/// - `offsets` never decreases and `offsets[n] == targets.len()`
/// - both lengths fit in `u32`
/// - every target is a node index below `offsets.len() - 1`
///
/// [`GraphShape::Directed`]: every neighbor list is sorted ascending;
/// duplicates (parallel edges) and self-loops are allowed.
///
/// [`GraphShape::Symmetric`]: every neighbor list is strictly increasing
/// (sorted, without duplicates), which the merge and binary-search
/// intersections in triangle counting and k-truss depend on, no node lists
/// itself, and every `u -> v` has its `v -> u`.
pub fn validate_csr(offsets: &[u32], targets: &[u32], shape: GraphShape) -> Result<(), CudaError> {
    let Some((&first, _)) = offsets.split_first() else {
        return Err(CudaError::InvalidCsr(
            "offsets must have num_nodes + 1 entries, got an empty array".to_string(),
        ));
    };
    if u32::try_from(offsets.len()).is_err() || u32::try_from(targets.len()).is_err() {
        return Err(CudaError::InvalidCsr(format!(
            "graph too large for u32 indices: {} offsets, {} targets",
            offsets.len(),
            targets.len()
        )));
    }
    if first != 0 {
        return Err(CudaError::InvalidCsr(format!(
            "offsets[0] must be 0, got {first}"
        )));
    }
    let num_nodes = offsets.len() - 1;
    let last = offsets[num_nodes] as usize;
    if last != targets.len() {
        return Err(CudaError::InvalidCsr(format!(
            "offsets[{num_nodes}] is {last} but targets has {} entries",
            targets.len()
        )));
    }
    for node in 0..num_nodes {
        let (start, end) = (offsets[node], offsets[node + 1]);
        if end < start {
            return Err(CudaError::InvalidCsr(format!(
                "offsets decrease at node {node}: {start} then {end}"
            )));
        }
        let list = &targets[start as usize..end as usize];
        for (position, &target) in list.iter().enumerate() {
            if target as usize >= num_nodes {
                return Err(CudaError::InvalidCsr(format!(
                    "node {node} has neighbor {target}, but there are only {num_nodes} nodes"
                )));
            }
            if position > 0 {
                let previous = list[position - 1];
                match shape {
                    GraphShape::Directed if previous > target => {
                        return Err(CudaError::InvalidCsr(format!(
                            "neighbor list of node {node} is not sorted ({previous} then {target})"
                        )));
                    }
                    GraphShape::Symmetric if previous >= target => {
                        return Err(CudaError::InvalidCsr(format!(
                            "neighbor list of node {node} is not strictly increasing \
                             ({previous} then {target})"
                        )));
                    }
                    _ => {}
                }
            }
            if shape == GraphShape::Symmetric && target as usize == node {
                return Err(CudaError::InvalidCsr(format!(
                    "node {node} has a self-loop, which a symmetric graph cannot hold"
                )));
            }
        }
    }
    if shape == GraphShape::Symmetric {
        check_mirrored(offsets, targets)?;
    }
    Ok(())
}

/// Checks that every `u -> v` has its `v -> u`, for strictly increasing lists.
///
/// The nodes that list `v` come by in ascending order, which is the order of
/// `v`'s own list, so each must be the next entry there.
fn check_mirrored(offsets: &[u32], targets: &[u32]) -> Result<(), CudaError> {
    let num_nodes = offsets.len() - 1;
    let mut next = offsets[..num_nodes].to_vec();
    for node in 0..num_nodes {
        for &target in &targets[offsets[node] as usize..offsets[node + 1] as usize] {
            let slot = &mut next[target as usize];
            let listed = (*slot < offsets[target as usize + 1]).then(|| targets[*slot as usize]);
            if listed != Some(node as u32) {
                // An earlier node still waiting there never listed `target`.
                let (from, to) = match listed {
                    Some(earlier) if (earlier as usize) < node => (target, earlier),
                    _ => (node as u32, target),
                };
                return Err(CudaError::InvalidCsr(format!(
                    "node {from} lists node {to}, but node {to} does not list node {from}: \
                     a symmetric graph needs both directions"
                )));
            }
            *slot += 1;
        }
    }
    Ok(())
}

/// The reverse of a CSR: `(offsets, sources)` where node `v`'s list holds every
/// `u` with an entry `u -> v`, ascending, duplicates kept.
///
/// A counting sort by target, filled in source order, so it is stable and the
/// result does not depend on anything but the input.
pub fn transpose(offsets: &[u32], targets: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let num_nodes = offsets.len() - 1;
    let mut reverse_offsets = vec![0u32; num_nodes + 1];
    for &target in targets {
        reverse_offsets[target as usize + 1] += 1;
    }
    for node in 1..=num_nodes {
        reverse_offsets[node] += reverse_offsets[node - 1];
    }
    let mut next = reverse_offsets[..num_nodes].to_vec();
    let mut sources = vec![0u32; targets.len()];
    for source in 0..num_nodes {
        for &target in &targets[offsets[source] as usize..offsets[source + 1] as usize] {
            let slot = &mut next[target as usize];
            sources[*slot as usize] = source as u32;
            *slot += 1;
        }
    }
    (reverse_offsets, sources)
}

/// Bytes a graph of this size and shape takes on the device: the offsets and
/// targets, doubled for [`GraphShape::Directed`], whose reverse CSR is
/// uploaded too.
pub fn required_bytes(num_nodes: u32, num_entries: u32, shape: GraphShape) -> usize {
    let one_way = (num_nodes as usize + 1) * 4 + num_entries as usize * 4;
    match shape {
        GraphShape::Directed => 2 * one_way,
        GraphShape::Symmetric => one_way,
    }
}

/// Export a Grafeo `GraphStore` as a directed multigraph
/// ([`GraphShape::Directed`]), the graph Grafeo's directed CPU algorithms read.
///
/// Reads `store` at `view` (take both from a `grafeo_engine::Snapshot`):
/// `snapshot.store()` and `snapshot.view()`. Only live nodes take part: CSR
/// index `i` is the node `store.node_ids(view)[i]`, so results indexed by CSR
/// position map back to Grafeo nodes through that list. Every outgoing edge to
/// a live node is one entry in its source's list: parallel edges stay separate
/// entries and self-loops are kept. Lists are sorted ascending.
///
/// A failed read is an error, never a smaller graph. Node and CSR entry counts
/// must fit in `u32`.
#[cfg(feature = "grafeo")]
pub fn export_directed_multigraph(
    store: &dyn GraphStore,
    view: ReadView,
) -> Result<CsrArrays, CudaError> {
    export_shaped(store, view, GraphShape::Directed)
}

/// Export a Grafeo `GraphStore` as a simple undirected graph
/// ([`GraphShape::Symmetric`]), the graph Grafeo's undirected CPU algorithms
/// read (undirected PageRank, triangle counting, k-truss).
///
/// CSR indices as in [`export_directed_multigraph`]. Each edge appears in the
/// lists of both endpoints, parallel edges (in either direction) once, and
/// self-loops are dropped. Lists are strictly increasing.
#[cfg(feature = "grafeo")]
pub fn export_simple_undirected(
    store: &dyn GraphStore,
    view: ReadView,
) -> Result<CsrArrays, CudaError> {
    export_shaped(store, view, GraphShape::Symmetric)
}

#[cfg(feature = "grafeo")]
fn export_shaped(
    store: &dyn GraphStore,
    view: ReadView,
    shape: GraphShape,
) -> Result<CsrArrays, CudaError> {
    let node_ids = store
        .node_ids(view)
        .map_err(|e| CudaError::Export(e.to_string()))?;
    let num_nodes = node_ids.len();
    if u32::try_from(num_nodes).is_err() {
        return Err(CudaError::Export(format!(
            "{num_nodes} nodes do not fit u32 indices"
        )));
    }

    let mut id_map = std::collections::HashMap::with_capacity(num_nodes);
    for (idx, &node_id) in node_ids.iter().enumerate() {
        id_map.insert(node_id, idx as u32);
    }

    let mut adjacency: Vec<Vec<u32>> = vec![Vec::new(); num_nodes];
    for (i, &node_id) in node_ids.iter().enumerate() {
        let edges = store
            .edges(node_id, Direction::Outgoing, &[], view)
            .map_err(|e| CudaError::Export(e.to_string()))?;
        for (neighbor, _edge_id) in edges {
            let Some(&j) = id_map.get(&neighbor) else {
                continue;
            };
            match shape {
                GraphShape::Directed => adjacency[i].push(j),
                GraphShape::Symmetric if j as usize != i => {
                    adjacency[i].push(j);
                    adjacency[j as usize].push(i as u32);
                }
                GraphShape::Symmetric => {}
            }
        }
    }

    for list in &mut adjacency {
        list.sort_unstable();
        if shape == GraphShape::Symmetric {
            list.dedup();
        }
    }

    let total: usize = adjacency.iter().map(Vec::len).sum();
    if u32::try_from(total).is_err() {
        return Err(CudaError::Export(format!(
            "{total} CSR entries do not fit u32 indices"
        )));
    }
    let mut offsets = Vec::with_capacity(num_nodes + 1);
    let mut targets = Vec::with_capacity(total);
    offsets.push(0u32);
    for list in &adjacency {
        targets.extend_from_slice(list);
        offsets.push(targets.len() as u32);
    }

    Ok(CsrArrays {
        offsets,
        targets,
        num_nodes: num_nodes as u32,
        num_edges: total as u32,
        shape,
    })
}

/// Build CSR arrays directly from edge pairs, bypassing GraphStore entirely.
///
/// Input: raw `(u32, u32)` edge pairs (external IDs must already be 0-based contiguous).
/// Adjacency lists are sorted. If `symmetric` is true the result is the simple
/// undirected graph ([`GraphShape::Symmetric`]: both directions, parallel edges
/// once, no self-loops); otherwise it is the directed multigraph
/// ([`GraphShape::Directed`]: every pair one entry, self-loops kept), the same
/// shapes the `grafeo` feature's exporters produce from a store.
pub fn from_edge_pairs(edges: &[(u32, u32)], num_nodes: u32, symmetric: bool) -> CsrArrays {
    // Collect all edges (optionally symmetric)
    let capacity = if symmetric {
        edges.len() * 2
    } else {
        edges.len()
    };
    let mut all_edges: Vec<(u32, u32)> = Vec::with_capacity(capacity);
    for &(src, dst) in edges {
        if !symmetric {
            all_edges.push((src, dst));
        } else if src != dst {
            all_edges.push((src, dst));
            all_edges.push((dst, src));
        }
    }

    // Sort by source, then target (enables sorted adjacency lists)
    all_edges.sort_unstable();
    if symmetric {
        all_edges.dedup();
    }

    // Build CSR via prefix scan
    let n = num_nodes as usize;
    let mut offsets = vec![0u32; n + 1];
    for &(src, _) in &all_edges {
        offsets[src as usize + 1] += 1;
    }
    for i in 1..=n {
        offsets[i] += offsets[i - 1];
    }

    let targets: Vec<u32> = all_edges.iter().map(|&(_, dst)| dst).collect();

    CsrArrays {
        offsets,
        targets,
        num_nodes,
        num_edges: all_edges.len() as u32,
        shape: if symmetric {
            GraphShape::Symmetric
        } else {
            GraphShape::Directed
        },
    }
}

/// Parse a TSV edge list file into raw edge pairs with contiguous 0-based IDs.
///
/// Returns `(edge_pairs, num_nodes)`. IDs are assigned in order of first
/// appearance. Skips blank lines, comment lines starting with '#' or '%', and
/// lines whose first two fields are not unsigned integers.
pub fn parse_tsv_to_edges(path: &std::path::Path) -> std::io::Result<(Vec<(u32, u32)>, u32)> {
    use std::collections::HashMap;
    use std::io::BufRead;

    let file = std::fs::File::open(path)?;
    let reader = std::io::BufReader::new(file);

    let mut id_map: HashMap<u64, u32> = HashMap::new();
    let mut next_id = 0u32;
    let mut edges = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('%') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let src: u64 = match parts.next().and_then(|s| s.parse().ok()) {
            Some(v) => v,
            None => continue,
        };
        let dst: u64 = match parts.next().and_then(|s| s.parse().ok()) {
            Some(v) => v,
            None => continue,
        };

        let src_id = *id_map.entry(src).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        let dst_id = *id_map.entry(dst).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        edges.push((src_id, dst_id));
    }

    Ok((edges, next_id))
}

/// Build a degree-oriented CSR from edge pairs.
///
/// Each undirected edge is stored once, directed from the lower-degree endpoint
/// to the higher-degree endpoint (ties broken by vertex ID). This produces a DAG
/// where the maximum out-degree is O(√m), dramatically reducing intersection work
/// for triangle counting.
///
/// The resulting CSR has roughly half the entries of a symmetric CSR.
/// Each triangle in the graph is enumerable exactly once: for edge u→v,
/// any w ∈ N_out(u) ∩ N_out(v) forms a unique triangle (u, v, w).
pub fn from_edge_pairs_oriented(edges: &[(u32, u32)], num_nodes: u32) -> CsrArrays {
    let n = num_nodes as usize;

    // Step 1: Build undirected edge set as canonical (min, max) pairs.
    let mut undirected: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    for &(src, dst) in edges {
        if src != dst {
            undirected.push((src.min(dst), src.max(dst)));
        }
    }
    undirected.sort_unstable();
    undirected.dedup();

    // Step 2: Compute undirected degree of each node.
    let mut degree = vec![0u32; n];
    for &(u, v) in &undirected {
        degree[u as usize] += 1;
        degree[v as usize] += 1;
    }

    // Step 3: Orient each edge from lower-degree to higher-degree vertex.
    let mut oriented: Vec<(u32, u32)> = Vec::with_capacity(undirected.len());
    for &(u, v) in &undirected {
        let du = degree[u as usize];
        let dv = degree[v as usize];
        if du < dv || (du == dv && u < v) {
            oriented.push((u, v));
        } else {
            oriented.push((v, u));
        }
    }

    // Step 4: Sort by source and build CSR.
    oriented.sort_unstable();

    let mut offsets = vec![0u32; n + 1];
    for &(src, _) in &oriented {
        offsets[src as usize + 1] += 1;
    }
    for i in 1..=n {
        offsets[i] += offsets[i - 1];
    }

    let targets: Vec<u32> = oriented.iter().map(|&(_, dst)| dst).collect();

    CsrArrays {
        offsets,
        targets,
        num_nodes,
        num_edges: oriented.len() as u32,
        shape: GraphShape::Directed,
    }
}
