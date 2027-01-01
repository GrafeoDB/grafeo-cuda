//! GPU k-core decomposition by peeling, equal to Grafeo's CPU
//! `kcore_decomposition` (core numbers are unique).

use std::time::Instant;

use cudarc::driver::PushKernelArg;
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;

use crate::{launch, module_cache};

/// Core number of every node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KCoreResult {
    /// By CSR index: the largest k for which the node is in the k-core.
    pub core_numbers: Vec<u32>,
    /// The largest core number; 0 for a graph without edges.
    pub max_core: u32,
}

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ptx/k_core.ptx"));
static MODULE: module_cache::ModuleCache = module_cache::ModuleCache::new();

/// `NOT_PEELED` in `k_core.cu`.
const NOT_PEELED: u32 = u32::MAX;

/// The core number of every node.
///
/// The graph must be [`GraphShape::Symmetric`]. `deadline`, when given, is
/// checked before every peeling round.
///
/// [`GraphShape::Symmetric`]: grafeo_cuda_core::shape::GraphShape::Symmetric
pub fn core_numbers(graph: &GpuGraph, deadline: Option<Instant>) -> Result<KCoreResult, CudaError> {
    launch::require_symmetric(graph, "kcore")?;
    launch::check_deadline(deadline)?;

    let n = graph.num_nodes as usize;
    // No edges, no core above 0; the driver would also reject an empty grid.
    if graph.num_edges == 0 {
        return Ok(KCoreResult {
            core_numbers: vec![0; n],
            max_core: 0,
        });
    }

    let stream = &graph.stream;
    let funcs = module_cache::get_or_load(
        &MODULE,
        stream.context(),
        PTX,
        &["min_degree_kernel", "collect_kernel", "peel_kernel"],
    )?;
    let node_config = launch::thread_per_item(graph.num_nodes);

    let offsets = stream.clone_dtoh(&graph.offsets)?;
    let degrees: Vec<u32> = offsets
        .windows(2)
        .map(|range| range[1] - range[0])
        .collect();
    let mut degree = stream.clone_htod(&degrees)?;
    let mut core = stream.clone_htod(&vec![NOT_PEELED; n])?;
    let mut frontier = stream.alloc_zeros::<u32>(n)?;
    let mut next = stream.alloc_zeros::<u32>(n)?;
    let mut counter = stream.alloc_zeros::<u32>(1)?;

    let mut left = graph.num_nodes;
    let mut k = 0;
    while left > 0 {
        launch::check_deadline(deadline)?;
        stream.memcpy_htod(&[u32::MAX], &mut counter)?;
        // SAFETY: degree and core hold num_nodes entries, counter one.
        unsafe {
            stream
                .launch_builder(&funcs[0])
                .arg(&degree)
                .arg(&core)
                .arg(&graph.num_nodes)
                .arg(&mut counter)
                .launch(node_config)
        }
        .map_err(launch::kernel_error("min degree kernel"))?;
        k = stream.clone_dtoh(&counter)?[0];

        stream.memset_zeros(&mut counter)?;
        // SAFETY: as above; a frontier lists each node at most once, so
        // num_nodes entries hold it.
        unsafe {
            stream
                .launch_builder(&funcs[1])
                .arg(&degree)
                .arg(&core)
                .arg(&graph.num_nodes)
                .arg(&k)
                .arg(&mut frontier)
                .arg(&mut counter)
                .launch(node_config)
        }
        .map_err(launch::kernel_error("collect kernel"))?;
        let mut size = stream.clone_dtoh(&counter)?[0];

        while size > 0 {
            launch::check_deadline(deadline)?;
            left -= size;
            stream.memset_zeros(&mut counter)?;
            // SAFETY: the CSR was validated on transfer, so every target indexes
            // degree; frontier holds `size` nodes and next has room for all.
            unsafe {
                stream
                    .launch_builder(&funcs[2])
                    .arg(&graph.offsets)
                    .arg(&graph.targets)
                    .arg(&k)
                    .arg(&frontier)
                    .arg(&size)
                    .arg(&mut degree)
                    .arg(&mut core)
                    .arg(&mut next)
                    .arg(&mut counter)
                    .launch(launch::thread_per_item(size))
            }
            .map_err(launch::kernel_error("peel kernel"))?;
            size = stream.clone_dtoh(&counter)?[0];
            std::mem::swap(&mut frontier, &mut next);
        }
    }

    Ok(KCoreResult {
        core_numbers: stream.clone_dtoh(&core)?,
        // The last level peeled is the largest.
        max_core: k,
    })
}
