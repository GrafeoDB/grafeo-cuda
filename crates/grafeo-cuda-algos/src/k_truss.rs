//! GPU k-truss via iterative edge peeling, with Grafeo's CPU semantics.
//!
//! The k-truss is the maximal subgraph in which every edge lies in at least
//! `k - 2` triangles. Peeling for `k` repeatedly removes the edges with less
//! support until a pass removes none. The decomposition peels for `k = 3, 4,
//! ...` on what is left, and an edge removed while peeling for `k` gets truss
//! number `k - 1`, as Grafeo's CPU `ktruss_decomposition` assigns it (an edge
//! in no triangle gets 2).
//!
//! Both read the simple undirected graph ([`GraphShape::Symmetric`]).
//!
//! Two CUDA kernels:
//! 1. `edge_triangle_support_kernel`: compute per-edge triangle support
//! 2. `edge_filter_kernel`: remove edges below the threshold, recording their
//!    truss number

use std::time::Instant;

use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;
use grafeo_cuda_core::shape::GraphShape;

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

fn check_deadline(deadline: Option<Instant>) -> Result<(), CudaError> {
    match deadline {
        Some(deadline) if Instant::now() >= deadline => Err(CudaError::DeadlineExceeded),
        _ => Ok(()),
    }
}

fn check_shape(graph: &GpuGraph) -> Result<(), CudaError> {
    if graph.shape == GraphShape::Symmetric {
        Ok(())
    } else {
        Err(CudaError::WrongShape {
            algorithm: ALGORITHM,
            expected: GraphShape::Symmetric,
        })
    }
}

/// Peeling state on the device: per-entry support, removed mask and truss
/// number, kept across rounds of the decomposition.
struct Peeling<'a> {
    graph: &'a GpuGraph,
    support_func: CudaFunction,
    filter_func: CudaFunction,
    support: CudaSlice<u32>,
    removed: CudaSlice<u8>,
    truss: CudaSlice<u32>,
    removed_count: CudaSlice<u32>,
    node_config: LaunchConfig,
    edge_config: LaunchConfig,
}

impl<'a> Peeling<'a> {
    /// `graph` must have at least one edge entry (empty grids are rejected).
    fn new(graph: &'a GpuGraph) -> Result<Self, CudaError> {
        let funcs = module_cache::get_or_load(
            &MODULE,
            graph.stream.context(),
            PTX,
            &["edge_triangle_support_kernel", "edge_filter_kernel"],
        )?;
        let entries = graph.num_edges as usize;
        Ok(Self {
            graph,
            support_func: funcs[0].clone(),
            filter_func: funcs[1].clone(),
            support: graph.stream.alloc_zeros::<u32>(entries)?,
            removed: graph.stream.alloc_zeros::<u8>(entries)?,
            truss: graph.stream.alloc_zeros::<u32>(entries)?,
            removed_count: graph.stream.alloc_zeros::<u32>(1)?,
            node_config: launch::thread_per_item(graph.num_nodes),
            edge_config: launch::thread_per_item(graph.num_edges),
        })
    }

    /// Peels with `threshold` until a pass removes nothing, labelling removed
    /// entries `label`. Returns `(passes, entries removed)`.
    fn peel(
        &mut self,
        threshold: u32,
        label: u32,
        deadline: Option<Instant>,
    ) -> Result<(u32, u64), CudaError> {
        let graph = self.graph;
        let stream = &graph.stream;
        let mut passes = 0u32;
        let mut removed_total = 0u64;
        loop {
            check_deadline(deadline)?;
            stream.memset_zeros(&mut self.support)?;
            // SAFETY: the CSR was validated on transfer, so every target indexes
            // offsets; support and removed hold one entry per CSR entry.
            unsafe {
                stream
                    .launch_builder(&self.support_func)
                    .arg(&graph.offsets)
                    .arg(&graph.targets)
                    .arg(&self.removed)
                    .arg(&graph.num_nodes)
                    .arg(&mut self.support)
                    .launch(self.node_config)
            }
            .map_err(|e| CudaError::Kernel(format!("support kernel failed: {e}")))?;

            stream.memset_zeros(&mut self.removed_count)?;
            // SAFETY: support, removed and truss hold num_edges entries;
            // removed_count one.
            unsafe {
                stream
                    .launch_builder(&self.filter_func)
                    .arg(&self.support)
                    .arg(&mut self.removed)
                    .arg(&mut self.truss)
                    .arg(&graph.num_edges)
                    .arg(&threshold)
                    .arg(&label)
                    .arg(&mut self.removed_count)
                    .launch(self.edge_config)
            }
            .map_err(|e| CudaError::Kernel(format!("filter kernel failed: {e}")))?;

            passes += 1;
            let removed_now = stream.clone_dtoh(&self.removed_count)?[0];
            if removed_now == 0 {
                return Ok((passes, removed_total));
            }
            removed_total += u64::from(removed_now);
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
/// peeling. The graph must be [`GraphShape::Symmetric`]; `k` must be at least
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
    check_shape(graph)?;
    check_deadline(deadline)?;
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

    let removed = graph.stream.clone_dtoh(&peeling.removed)?;
    let (offsets, targets) = peeling.host_csr()?;
    let mut edges = Vec::new();
    for u in 0..graph.num_nodes {
        for idx in offsets[u as usize] as usize..offsets[u as usize + 1] as usize {
            let v = targets[idx];
            // Only emit each undirected edge once (u < v)
            if v > u && removed[idx] == 0 {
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
/// The graph must be [`GraphShape::Symmetric`]. `deadline`, when given, is
/// checked before every peeling pass.
pub fn truss_decomposition(
    graph: &GpuGraph,
    deadline: Option<Instant>,
) -> Result<TrussDecomposition, CudaError> {
    check_shape(graph)?;
    check_deadline(deadline)?;
    let start = Instant::now();

    if graph.num_edges == 0 {
        return Ok(TrussDecomposition {
            edges: Vec::new(),
            max_truss: 0,
            time_seconds: start.elapsed().as_secs_f64(),
        });
    }

    let mut peeling = Peeling::new(graph)?;
    let mut live = u64::from(graph.num_edges);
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
