//! GPU PageRank with Grafeo's CPU semantics, in `f64`, bitwise repeatable.
//!
//! Each iteration: `new[v] = (1 - d) / n + d * dangling / n + sum(d * old[u] /
//! outdeg[u])` over the in-sources `u` of `v`, where `dangling` is the total
//! rank of nodes without outgoing edges. The run stops when no node's rank
//! changed by `tolerance` or more (Grafeo's CPU rule, the largest per-node
//! change), or after `max_iterations`.
//!
//! The graph's shape decides what PageRank reads, as on the CPU: a
//! [`GraphShape::Directed`] graph is the directed multigraph (parallel edges
//! counted, self-loops kept) and its in-edges come from its reverse CSR; a
//! [`GraphShape::Symmetric`] graph is the simple undirected graph and is its
//! own reverse.
//!
//! Every reduction runs in a fixed order and nothing uses floating point
//! atomics, so a graph gives the same bits on every run on the same device
//! model.

use std::time::Instant;

use cudarc::driver::{CudaSlice, PushKernelArg};
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;
use grafeo_cuda_core::shape::GraphShape;

use crate::{launch, module_cache};

/// Result of GPU PageRank computation.
#[derive(Debug, Clone)]
pub struct PageRankResult {
    /// Rank values indexed by node (contiguous 0-based).
    pub ranks: Vec<f64>,
    /// Number of iterations performed.
    pub iterations: u32,
    /// Whether an iteration changed no rank by `tolerance` or more.
    pub converged: bool,
    /// Wall-clock time including all iterations and transfers.
    pub time_seconds: f64,
}

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ptx/pagerank.ptx"));
static MODULE: module_cache::ModuleCache = module_cache::ModuleCache::new();

fn kernel_error(kernel: &str) -> impl FnOnce(cudarc::driver::DriverError) -> CudaError + '_ {
    move |e| CudaError::Kernel(format!("{kernel} failed: {e}"))
}

/// Run PageRank on the GPU.
///
/// `deadline`, when given, is checked before every iteration; once it has
/// passed the run stops with [`CudaError::DeadlineExceeded`] (a launched
/// iteration always completes).
pub fn pagerank(
    graph: &GpuGraph,
    damping: f64,
    max_iterations: u32,
    tolerance: f64,
    deadline: Option<Instant>,
) -> Result<PageRankResult, CudaError> {
    let start = Instant::now();
    let check_deadline = || match deadline {
        Some(deadline) if Instant::now() >= deadline => Err(CudaError::DeadlineExceeded),
        _ => Ok(()),
    };
    check_deadline()?;

    let n = graph.num_nodes as usize;
    // No nodes, no ranks; the driver would also reject the empty grid.
    if n == 0 {
        return Ok(PageRankResult {
            ranks: Vec::new(),
            iterations: 0,
            converged: true,
            time_seconds: start.elapsed().as_secs_f64(),
        });
    }

    let (in_offsets, in_sources): (&CudaSlice<u32>, &CudaSlice<u32>) = match graph.shape {
        GraphShape::Symmetric => (&graph.offsets, &graph.targets),
        GraphShape::Directed => {
            let reverse = graph.reverse.as_ref().ok_or_else(|| {
                CudaError::Kernel("directed graph without its reverse CSR".to_string())
            })?;
            (&reverse.offsets, &reverse.sources)
        }
    };

    let stream = &graph.stream;
    let funcs = module_cache::get_or_load(
        &MODULE,
        stream.context(),
        PTX,
        &[
            "compute_out_degrees_kernel",
            "pagerank_dangling_partial_kernel",
            "pagerank_diff_partial_kernel",
            "reduce_sum_kernel",
            "reduce_max_kernel",
            "pagerank_pull_kernel",
        ],
    )?;
    let [
        degree_func,
        dangling_func,
        diff_func,
        sum_func,
        max_func,
        pull_func,
    ] = &funcs[..]
    else {
        unreachable!("six kernels requested");
    };

    let node_config = launch::thread_per_item(graph.num_nodes);
    let blocks = node_config.grid_dim.0;
    let single_block = launch::thread_per_item(1);

    let mut ranks_old = stream.clone_htod(&vec![1.0 / n as f64; n])?;
    let mut ranks_new = stream.alloc_zeros::<f64>(n)?;
    let mut out_degrees = stream.alloc_zeros::<u32>(n)?;
    let mut partials = stream.alloc_zeros::<f64>(blocks as usize)?;
    let mut dangling_sum = stream.alloc_zeros::<f64>(1)?;
    let mut max_change = stream.alloc_zeros::<f64>(1)?;

    // SAFETY: offsets has num_nodes + 1 entries and out_degrees num_nodes.
    unsafe {
        stream
            .launch_builder(degree_func)
            .arg(&graph.offsets)
            .arg(&graph.num_nodes)
            .arg(&mut out_degrees)
            .launch(node_config)
    }
    .map_err(kernel_error("degree kernel"))?;

    let mut converged = false;
    let mut iterations = 0u32;
    while iterations < max_iterations {
        check_deadline()?;

        // SAFETY: ranks_old and out_degrees hold num_nodes entries and partials
        // one per block of node_config; the reduction reads blocks partials and
        // writes one result.
        unsafe {
            stream
                .launch_builder(dangling_func)
                .arg(&ranks_old)
                .arg(&out_degrees)
                .arg(&graph.num_nodes)
                .arg(&mut partials)
                .launch(node_config)
                .map_err(kernel_error("dangling kernel"))?;
            stream
                .launch_builder(sum_func)
                .arg(&partials)
                .arg(&blocks)
                .arg(&mut dangling_sum)
                .launch(single_block)
                .map_err(kernel_error("sum kernel"))?;
        }

        // SAFETY: the CSR was validated on transfer, so every in-source indexes
        // ranks_old and out_degrees; in_offsets has num_nodes + 1 entries and
        // ranks_new num_nodes.
        unsafe {
            stream
                .launch_builder(pull_func)
                .arg(in_offsets)
                .arg(in_sources)
                .arg(&ranks_old)
                .arg(&mut ranks_new)
                .arg(&out_degrees)
                .arg(&dangling_sum)
                .arg(&graph.num_nodes)
                .arg(&damping)
                .launch(node_config)
        }
        .map_err(kernel_error("pull kernel"))?;

        // SAFETY: both rank buffers hold num_nodes entries; partials one per
        // block; max_change one.
        unsafe {
            stream
                .launch_builder(diff_func)
                .arg(&ranks_old)
                .arg(&ranks_new)
                .arg(&graph.num_nodes)
                .arg(&mut partials)
                .launch(node_config)
                .map_err(kernel_error("diff kernel"))?;
            stream
                .launch_builder(max_func)
                .arg(&partials)
                .arg(&blocks)
                .arg(&mut max_change)
                .launch(single_block)
                .map_err(kernel_error("max kernel"))?;
        }

        iterations += 1;
        let change = stream.clone_dtoh(&max_change)?[0];
        std::mem::swap(&mut ranks_old, &mut ranks_new);
        if change < tolerance {
            converged = true;
            break;
        }
    }

    let ranks = stream.clone_dtoh(&ranks_old)?;
    Ok(PageRankResult {
        ranks,
        iterations,
        converged,
        time_seconds: start.elapsed().as_secs_f64(),
    })
}
