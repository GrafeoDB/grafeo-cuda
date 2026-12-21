//! GPU connected components by lock-free union-find, equal to Grafeo's CPU
//! `connected_components`, numbering included.

use std::time::Instant;

use cudarc::driver::PushKernelArg;
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;

use crate::{launch, module_cache};

/// The component of every node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentsResult {
    /// By CSR index; components are numbered 0, 1, 2, ... by their first node.
    pub components: Vec<u64>,
    /// Number of components.
    pub count: u64,
}

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ptx/components.ptx"));
static MODULE: module_cache::ModuleCache = module_cache::ModuleCache::new();

/// The connected component of every node, whatever the edges' direction.
///
/// The graph must be [`GraphShape::Symmetric`]. `deadline`, when given, is
/// checked before each of the two kernels.
///
/// [`GraphShape::Symmetric`]: grafeo_cuda_core::shape::GraphShape::Symmetric
pub fn connected_components(
    graph: &GpuGraph,
    deadline: Option<Instant>,
) -> Result<ComponentsResult, CudaError> {
    launch::require_symmetric(graph, "connected_components")?;
    launch::check_deadline(deadline)?;

    let nodes: Vec<u32> = (0..graph.num_nodes).collect();
    // Without edges every node is its own root; the driver rejects empty grids.
    let roots = if graph.num_edges == 0 {
        nodes
    } else {
        let stream = &graph.stream;
        let funcs = module_cache::get_or_load(
            &MODULE,
            stream.context(),
            PTX,
            &["hook_kernel", "flatten_kernel"],
        )?;
        let config = launch::thread_per_item(graph.num_nodes);
        let mut parent = stream.clone_htod(&nodes)?;
        // SAFETY: the CSR was validated on transfer, so every target indexes
        // parent, which holds num_nodes entries.
        unsafe {
            stream
                .launch_builder(&funcs[0])
                .arg(&graph.offsets)
                .arg(&graph.targets)
                .arg(&graph.num_nodes)
                .arg(&mut parent)
                .launch(config)
        }
        .map_err(launch::kernel_error("hook kernel"))?;
        stream.synchronize()?;
        launch::check_deadline(deadline)?;
        // SAFETY: parent holds num_nodes entries, each a node index.
        unsafe {
            stream
                .launch_builder(&funcs[1])
                .arg(&graph.num_nodes)
                .arg(&mut parent)
                .launch(config)
        }
        .map_err(launch::kernel_error("flatten kernel"))?;
        stream.clone_dtoh(&parent)?
    };

    let (components, count) = launch::number_by_first_node(&roots);
    Ok(ComponentsResult { components, count })
}
