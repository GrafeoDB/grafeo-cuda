//! GPU betweenness centrality with Grafeo's CPU semantics, in `f64`, bitwise
//! repeatable.
//!
//! Brandes' algorithm from every node, over the directed multigraph
//! ([`GraphShape::Directed`]): paths follow edge direction and parallel edges
//! count as separate paths. Sources run in batches, one row of state each; the
//! batch size depends on the graph only. Scores add up in source order, so they
//! have the same bits on every run. They can differ from the CPU's in the last
//! digits, because the CPU adds a node's dependencies in another order.

use std::time::Instant;

use cudarc::driver::PushKernelArg;
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;

use crate::{launch, module_cache};

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ptx/betweenness.ptx"));
static MODULE: module_cache::ModuleCache = module_cache::ModuleCache::new();

/// Entries of state (sources in a batch times nodes) a run aims for.
const BATCH_ENTRIES: u32 = 1 << 22;

/// Sources that run together on a graph of `num_nodes` nodes (at least one).
pub fn batch_rows(num_nodes: u32) -> u32 {
    (BATCH_ENTRIES / num_nodes.max(1)).clamp(1, num_nodes.max(1))
}

/// Betweenness centrality of every node, by CSR index.
///
/// `normalized` multiplies the scores by `2 / ((n - 1)(n - 2))`, as Grafeo does.
/// The graph must be [`GraphShape::Directed`]. `deadline`, when given, is
/// checked before every level of every batch.
///
/// [`GraphShape::Directed`]: grafeo_cuda_core::shape::GraphShape::Directed
pub fn betweenness_centrality(
    graph: &GpuGraph,
    normalized: bool,
    deadline: Option<Instant>,
) -> Result<Vec<f64>, CudaError> {
    let reverse = launch::require_directed(graph, "betweenness_centrality")?;
    launch::check_deadline(deadline)?;

    let nodes = graph.num_nodes;
    let n = nodes as usize;
    // No node lies between two others; the driver would reject empty grids.
    if n <= 2 || graph.num_edges == 0 {
        return Ok(vec![0.0; n]);
    }

    let stream = &graph.stream;
    let funcs = module_cache::get_or_load(
        &MODULE,
        stream.context(),
        PTX,
        &[
            "start_kernel",
            "forward_kernel",
            "backward_kernel",
            "accumulate_kernel",
        ],
    )?;

    let batch = batch_rows(nodes);
    let entries = (batch * nodes) as usize;
    let mut distance = stream.alloc_zeros::<u32>(entries)?;
    let mut paths = stream.alloc_zeros::<f64>(entries)?;
    let mut dependency = stream.alloc_zeros::<f64>(entries)?;
    let mut scores = stream.alloc_zeros::<f64>(n)?;
    let mut found = stream.alloc_zeros::<u32>(1)?;

    let mut first_source = 0;
    while first_source < nodes {
        let rows = batch.min(nodes - first_source);
        let items = rows * nodes;
        let config = launch::thread_per_item(items);
        // SAFETY: the three state arrays hold batch * num_nodes entries and
        // items never exceeds that.
        unsafe {
            stream
                .launch_builder(&funcs[0])
                .arg(&nodes)
                .arg(&first_source)
                .arg(&items)
                .arg(&mut distance)
                .arg(&mut paths)
                .arg(&mut dependency)
                .launch(config)
        }
        .map_err(launch::kernel_error("start kernel"))?;

        let mut level = 0u32;
        loop {
            launch::check_deadline(deadline)?;
            stream.memset_zeros(&mut found)?;
            // SAFETY: the CSR was validated on transfer, so every in-source is
            // below num_nodes and stays within its row.
            unsafe {
                stream
                    .launch_builder(&funcs[1])
                    .arg(&reverse.offsets)
                    .arg(&reverse.sources)
                    .arg(&nodes)
                    .arg(&items)
                    .arg(&level)
                    .arg(&mut distance)
                    .arg(&mut paths)
                    .arg(&mut found)
                    .launch(config)
            }
            .map_err(launch::kernel_error("forward kernel"))?;
            if stream.clone_dtoh(&found)?[0] == 0 {
                break;
            }
            level += 1;
        }

        // `level` is the greatest distance: nodes there have no dependency, and
        // a source (distance 0) gets none.
        for level in (1..level).rev() {
            launch::check_deadline(deadline)?;
            // SAFETY: as the forward pass, over the forward CSR.
            unsafe {
                stream
                    .launch_builder(&funcs[2])
                    .arg(&graph.offsets)
                    .arg(&graph.targets)
                    .arg(&nodes)
                    .arg(&items)
                    .arg(&level)
                    .arg(&distance)
                    .arg(&paths)
                    .arg(&mut dependency)
                    .launch(config)
            }
            .map_err(launch::kernel_error("backward kernel"))?;
            // Launches queue up; without this the deadline would only be
            // checked against the time to queue them.
            if deadline.is_some() {
                stream.synchronize()?;
            }
        }

        // SAFETY: scores holds num_nodes entries, dependency rows of them.
        unsafe {
            stream
                .launch_builder(&funcs[3])
                .arg(&nodes)
                .arg(&rows)
                .arg(&dependency)
                .arg(&mut scores)
                .launch(launch::thread_per_item(nodes))
        }
        .map_err(launch::kernel_error("accumulate kernel"))?;
        first_source += rows;
    }

    let mut scores = stream.clone_dtoh(&scores)?;
    if normalized {
        let norm = 2.0 / ((n - 1) * (n - 2)) as f64;
        for score in &mut scores {
            *score *= norm;
        }
    }
    Ok(scores)
}
