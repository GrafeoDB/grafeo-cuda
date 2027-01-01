//! GPU k-truss via iterative edge peeling, with Grafeo's CPU semantics.
//!
//! The k-truss is the maximal subgraph in which every edge lies in at least
//! `k - 2` triangles. Peeling for `k` repeatedly removes the edges with less
//! support until a pass removes none. The decomposition peels for `k = 3, 4,
//! ...` on what is left, and an edge removed while peeling for `k` gets truss
//! number `k - 1`, as Grafeo's CPU `ktruss_decomposition` assigns it (an edge
//! in no triangle gets 2).
//!
//! Both read the simple undirected graph ([`GraphShape::Symmetric`](grafeo_cuda_core::shape::GraphShape::Symmetric)).
//!
//! The triangles of every edge are counted once; each pass then takes the
//! triangles of the edges it removes off the edges that stay.

use std::time::Instant;

use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;

use crate::{launch, module_cache};

/// Result of GPU k-truss extraction for one `k`.
#[derive(Debug, Clone)]
pub struct KTrussResult {
    /// Edges in the k-truss as `(u, v)` with `u < v`, sorted.
    pub edges: Vec<(u32, u32)>,
    /// The k value used.
    pub k: u32,
    /// Number of peeling passes until nothing more was removed.
    pub iterations: u32,
    /// Wall-clock time.
    pub time_seconds: f64,
}

/// Result of the GPU truss decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct TrussDecomposition {
    /// `(u, v, truss)` for every edge with `u < v`, in CSR order.
    pub edges: Vec<(u32, u32, u32)>,
    /// The largest truss number; 0 for a graph without edges.
    pub max_truss: u32,
    /// Wall-clock time.
    pub time_seconds: f64,
}

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ptx/k_truss.ptx"));
static MODULE: module_cache::ModuleCache = module_cache::ModuleCache::new();

const ALGORITHM: &str = "ktruss";

/// Peeling state on the device, kept across rounds of the decomposition. An
/// edge `u < v` is its CSR entry in `u`'s list; the other entry is unused.
struct Peeling<'a> {
    graph: &'a GpuGraph,
    mark: CudaFunction,
    unsupport: CudaFunction,
    remove: CudaFunction,
    support: CudaSlice<u32>,
    state: CudaSlice<u8>,
    truss: CudaSlice<u32>,
    marked: CudaSlice<u32>,
    config: LaunchConfig,
}

impl<'a> Peeling<'a> {
    /// Counts the triangles of every edge. `graph` must have at least one edge
    /// entry (empty grids are rejected).
    fn new(graph: &'a GpuGraph) -> Result<Self, CudaError> {
        let stream = &graph.stream;
        let funcs = module_cache::get_or_load(
            &MODULE,
            stream.context(),
            PTX,
            &[
                "triangle_support_kernel",
                "mark_kernel",
                "unsupport_kernel",
                "remove_kernel",
            ],
        )?;
        let entries = graph.num_edges as usize;
        let config = launch::thread_per_item(graph.num_edges);
        let mut support = stream.alloc_zeros::<u32>(entries)?;
        // SAFETY: the CSR was validated on transfer (sorted lists, targets in
        // range); support holds one entry per CSR entry.
        unsafe {
            stream
                .launch_builder(&funcs[0])
                .arg(&graph.offsets)
                .arg(&graph.targets)
                .arg(&graph.num_nodes)
                .arg(&graph.num_edges)
                .arg(&mut support)
                .launch(config)
        }
        .map_err(launch::kernel_error("triangle support kernel"))?;
        Ok(Self {
            graph,
            mark: funcs[1].clone(),
            unsupport: funcs[2].clone(),
            remove: funcs[3].clone(),
            support,
            state: stream.alloc_zeros::<u8>(entries)?,
            truss: stream.alloc_zeros::<u32>(entries)?,
            marked: stream.alloc_zeros::<u32>(1)?,
            config,
        })
    }

    /// Peels with `threshold` until a pass removes nothing, labelling removed
    /// edges `label`. Returns `(passes, edges removed)`.
    fn peel(
        &mut self,
        threshold: u32,
        label: u32,
        deadline: Option<Instant>,
    ) -> Result<(u32, u64), CudaError> {
        let graph = self.graph;
        let stream = &graph.stream;
        let mut passes = 0u32;
        let mut removed = 0u64;
        loop {
            launch::check_deadline(deadline)?;
            stream.memset_zeros(&mut self.marked)?;
            // SAFETY: support, state and truss hold num_edges entries; marked
            // one.
            unsafe {
                stream
                    .launch_builder(&self.mark)
                    .arg(&graph.offsets)
                    .arg(&graph.targets)
                    .arg(&self.support)
                    .arg(&graph.num_nodes)
                    .arg(&graph.num_edges)
                    .arg(&threshold)
                    .arg(&label)
                    .arg(&mut self.state)
                    .arg(&mut self.truss)
                    .arg(&mut self.marked)
                    .launch(self.config)
            }
            .map_err(launch::kernel_error("mark kernel"))?;

            passes += 1;
            let marked = stream.clone_dtoh(&self.marked)?[0];
            if marked == 0 {
                return Ok((passes, removed));
            }
            removed += u64::from(marked);

            // SAFETY: as above; the graph is symmetric, so every edge has its
            // entry in both lists.
            unsafe {
                stream
                    .launch_builder(&self.unsupport)
                    .arg(&graph.offsets)
                    .arg(&graph.targets)
                    .arg(&self.state)
                    .arg(&graph.num_nodes)
                    .arg(&graph.num_edges)
                    .arg(&mut self.support)
                    .launch(self.config)
            }
            .map_err(launch::kernel_error("unsupport kernel"))?;
            // SAFETY: state holds num_edges entries.
            unsafe {
                stream
                    .launch_builder(&self.remove)
                    .arg(&graph.num_edges)
                    .arg(&mut self.state)
                    .launch(self.config)
            }
            .map_err(launch::kernel_error("remove kernel"))?;
        }
    }

    /// Host copies of the offsets and targets, to list edges.
    fn host_csr(&self) -> Result<(Vec<u32>, Vec<u32>), CudaError> {
        let stream = &self.graph.stream;
        Ok((
            stream.clone_dtoh(&self.graph.offsets)?,
            stream.clone_dtoh(&self.graph.targets)?,
        ))
    }
}

/// Extract the k-truss from the graph.
///
/// Returns all edges supported by at least `k - 2` triangles after iterative
/// peeling. The graph must be [`GraphShape::Symmetric`](grafeo_cuda_core::shape::GraphShape::Symmetric); `k` must be at least
/// 3. `deadline`, when given, is checked before every peeling pass.
pub fn k_truss(
    graph: &GpuGraph,
    k: u32,
    deadline: Option<Instant>,
) -> Result<KTrussResult, CudaError> {
    if k < 3 {
        return Err(CudaError::Kernel(
            "k must be >= 3 for k-truss decomposition".to_string(),
        ));
    }
    launch::require_symmetric(graph, ALGORITHM)?;
    launch::check_deadline(deadline)?;
    let start = Instant::now();

    // No edges, no truss; the driver would also reject the empty grids.
    if graph.num_edges == 0 {
        return Ok(KTrussResult {
            edges: Vec::new(),
            k,
            iterations: 0,
            time_seconds: start.elapsed().as_secs_f64(),
        });
    }

    let mut peeling = Peeling::new(graph)?;
    let (iterations, _) = peeling.peel(k - 2, k - 1, deadline)?;

    let state = graph.stream.clone_dtoh(&peeling.state)?;
    let (offsets, targets) = peeling.host_csr()?;
    let mut edges = Vec::new();
    for u in 0..graph.num_nodes {
        for idx in offsets[u as usize] as usize..offsets[u as usize + 1] as usize {
            let v = targets[idx];
            // Only emit each undirected edge once (u < v)
            if v > u && state[idx] == 0 {
                edges.push((u, v));
            }
        }
    }

    Ok(KTrussResult {
        edges,
        k,
        iterations,
        time_seconds: start.elapsed().as_secs_f64(),
    })
}

/// The truss number of every edge.
///
/// The graph must be [`GraphShape::Symmetric`](grafeo_cuda_core::shape::GraphShape::Symmetric). `deadline`, when given, is
/// checked before every peeling pass.
pub fn truss_decomposition(
    graph: &GpuGraph,
    deadline: Option<Instant>,
) -> Result<TrussDecomposition, CudaError> {
    launch::require_symmetric(graph, ALGORITHM)?;
    launch::check_deadline(deadline)?;
    let start = Instant::now();

    if graph.num_edges == 0 {
        return Ok(TrussDecomposition {
            edges: Vec::new(),
            max_truss: 0,
            time_seconds: start.elapsed().as_secs_f64(),
        });
    }

    let mut peeling = Peeling::new(graph)?;
    let mut live = u64::from(graph.num_edges / 2);
    let mut k = 3u32;
    while live > 0 {
        let (_, removed) = peeling.peel(k - 2, k - 1, deadline)?;
        live -= removed;
        k += 1;
    }

    let truss = graph.stream.clone_dtoh(&peeling.truss)?;
    let (offsets, targets) = peeling.host_csr()?;
    let mut edges = Vec::with_capacity(graph.num_edges as usize / 2);
    let mut max_truss = 0;
    for u in 0..graph.num_nodes {
        for idx in offsets[u as usize] as usize..offsets[u as usize + 1] as usize {
            let v = targets[idx];
            if v > u {
                edges.push((u, v, truss[idx]));
                max_truss = max_truss.max(truss[idx]);
            }
        }
    }

    Ok(TrussDecomposition {
        edges,
        max_truss,
        time_seconds: start.elapsed().as_secs_f64(),
    })
}
