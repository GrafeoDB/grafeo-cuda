//! GPU triangles per node and clustering coefficients, equal to Grafeo's CPU
//! `clustering_coefficient`.
//!
//! The GPU counts triangles in integers. The coefficients are computed on the
//! host with the CPU's own expression, in node order, so they have the same
//! bits.

use std::time::Instant;

use cudarc::driver::PushKernelArg;
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;

use crate::{launch, module_cache};

/// Triangles and clustering coefficients of a graph.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusteringResult {
    /// Triangles each node is part of, by CSR index.
    pub triangle_counts: Vec<u64>,
    /// Each node's triangles over the possible ones; 0 below degree 2.
    pub coefficients: Vec<f64>,
    /// Triangles in the graph.
    pub total_triangles: u64,
    /// Mean of the coefficients; 0 for a graph without nodes.
    pub global_coefficient: f64,
}

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ptx/clustering.ptx"));
static MODULE: module_cache::ModuleCache = module_cache::ModuleCache::new();

/// Triangles and clustering coefficient of every node.
///
/// The graph must be [`GraphShape::Symmetric`]. The count is one kernel run, so
/// `deadline`, when given, is checked once before it starts.
///
/// [`GraphShape::Symmetric`]: grafeo_cuda_core::shape::GraphShape::Symmetric
pub fn clustering_coefficient(
    graph: &GpuGraph,
    deadline: Option<Instant>,
) -> Result<ClusteringResult, CudaError> {
    launch::require_symmetric(graph, "clustering_coefficient")?;
    launch::check_deadline(deadline)?;

    let n = graph.num_nodes as usize;
    let stream = &graph.stream;
    // The driver rejects empty grids.
    let triangle_counts = if graph.num_edges == 0 {
        vec![0; n]
    } else {
        let funcs =
            module_cache::get_or_load(&MODULE, stream.context(), PTX, &["node_triangles_kernel"])?;
        let mut counts = stream.alloc_zeros::<u64>(n)?;
        // SAFETY: the CSR was validated on transfer (sorted lists, targets in
        // range); counts holds num_nodes entries.
        unsafe {
            stream
                .launch_builder(&funcs[0])
                .arg(&graph.offsets)
                .arg(&graph.targets)
                .arg(&graph.num_nodes)
                .arg(&graph.num_edges)
                .arg(&mut counts)
                .launch(launch::thread_per_item(graph.num_edges))
        }
        .map_err(launch::kernel_error("node triangles kernel"))?;
        stream.clone_dtoh(&counts)?
    };

    let offsets = stream.clone_dtoh(&graph.offsets)?;
    let coefficients: Vec<f64> = triangle_counts
        .iter()
        .zip(offsets.windows(2))
        .map(|(&triangles, range)| {
            let k = u64::from(range[1] - range[0]);
            if k < 2 {
                0.0
            } else {
                triangles as f64 / ((k * (k - 1)) / 2) as f64
            }
        })
        .collect();
    let global_coefficient = if n == 0 {
        0.0
    } else {
        compensated_sum(&coefficients) / n as f64
    };
    Ok(ClusteringResult {
        total_triangles: triangle_counts.iter().sum::<u64>() / 3,
        triangle_counts,
        coefficients,
        global_coefficient,
    })
}

/// The sum with Neumaier compensation, as Grafeo adds the coefficients.
fn compensated_sum(values: &[f64]) -> f64 {
    let (mut sum, mut compensation) = (0.0_f64, 0.0_f64);
    for &value in values {
        let total = sum + value;
        if sum.abs() >= value.abs() {
            compensation += (sum - total) + value;
        } else {
            compensation += (value - total) + sum;
        }
        sum = total;
    }
    sum + compensation
}
