//! Launch configurations and checks shared by the algorithm modules.

use std::collections::HashMap;
use std::time::Instant;

use cudarc::driver::{DriverError, LaunchConfig};
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::{GpuGraph, ReverseCsr};
use grafeo_cuda_core::shape::GraphShape;

/// Threads per block for every kernel in this crate.
pub(crate) const THREADS_PER_BLOCK: u32 = 256;

/// Threads per warp on all supported NVIDIA GPUs.
const WARP_SIZE: u32 = 32;

/// One thread per item. `items` must be non-zero: the driver rejects empty grids.
pub(crate) fn thread_per_item(items: u32) -> LaunchConfig {
    debug_assert!(items > 0, "empty grids are rejected by the driver");
    LaunchConfig {
        grid_dim: (items.div_ceil(THREADS_PER_BLOCK), 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// One 32-thread warp per item. `items` must be non-zero.
///
/// The warp kernels compute a `u32` global thread index, so the total thread
/// count must fit in `u32`. Larger inputs are refused instead of silently
/// wrapping around and skipping work.
pub(crate) fn warp_per_item(items: u32) -> Result<LaunchConfig, CudaError> {
    debug_assert!(items > 0, "empty grids are rejected by the driver");
    let threads = items.checked_mul(WARP_SIZE).ok_or_else(|| {
        CudaError::Kernel(format!(
            "{items} work items need more than u32::MAX threads at one warp each; \
             at most {} are supported",
            u32::MAX / WARP_SIZE
        ))
    })?;
    Ok(LaunchConfig {
        grid_dim: (threads.div_ceil(THREADS_PER_BLOCK), 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Fails once `deadline` has passed.
pub(crate) fn check_deadline(deadline: Option<Instant>) -> Result<(), CudaError> {
    match deadline {
        Some(deadline) if Instant::now() >= deadline => Err(CudaError::DeadlineExceeded),
        _ => Ok(()),
    }
}

/// Refuses a graph that is not the simple undirected one.
pub(crate) fn require_symmetric(
    graph: &GpuGraph,
    algorithm: &'static str,
) -> Result<(), CudaError> {
    if graph.shape == GraphShape::Symmetric {
        Ok(())
    } else {
        Err(CudaError::WrongShape {
            algorithm,
            expected: GraphShape::Symmetric,
        })
    }
}

/// The in-edges of a directed graph; refuses another shape.
pub(crate) fn require_directed<'a>(
    graph: &'a GpuGraph,
    algorithm: &'static str,
) -> Result<&'a ReverseCsr, CudaError> {
    graph.reverse.as_ref().ok_or(CudaError::WrongShape {
        algorithm,
        expected: GraphShape::Directed,
    })
}

/// Names the kernel in a failed launch.
pub(crate) fn kernel_error(kernel: &str) -> impl FnOnce(DriverError) -> CudaError + '_ {
    move |e| CudaError::Kernel(format!("{kernel} failed: {e}"))
}

/// Numbers groups 0, 1, 2, ... in the order of their first node, as Grafeo's
/// CPU algorithms do. Returns each node's number and how many there are.
pub(crate) fn number_by_first_node(groups: &[u32]) -> (Vec<u64>, u64) {
    let mut numbers = HashMap::new();
    let numbered = groups
        .iter()
        .map(|&group| {
            let next = numbers.len() as u64;
            *numbers.entry(group).or_insert(next)
        })
        .collect();
    (numbered, numbers.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_are_numbered_by_their_first_node() {
        assert_eq!(
            number_by_first_node(&[7, 2, 7, 0, 2]),
            (vec![0, 1, 0, 2, 1], 3)
        );
        assert_eq!(number_by_first_node(&[]), (vec![], 0));
    }

    #[test]
    fn thread_per_item_rounds_up_to_whole_blocks() {
        assert_eq!(thread_per_item(1).grid_dim, (1, 1, 1));
        assert_eq!(thread_per_item(256).grid_dim, (1, 1, 1));
        assert_eq!(thread_per_item(257).grid_dim, (2, 1, 1));
        assert_eq!(thread_per_item(u32::MAX).grid_dim, (16_777_216, 1, 1));
        assert_eq!(thread_per_item(3).block_dim, (THREADS_PER_BLOCK, 1, 1));
    }

    #[test]
    fn warp_per_item_covers_every_item() {
        // 8 warps fit in one 256-thread block.
        assert_eq!(warp_per_item(8).unwrap().grid_dim, (1, 1, 1));
        assert_eq!(warp_per_item(9).unwrap().grid_dim, (2, 1, 1));
        let largest = u32::MAX / WARP_SIZE;
        let config = warp_per_item(largest).unwrap();
        assert!(u64::from(config.grid_dim.0) * 256 >= u64::from(largest) * 32);
    }

    /// Regression: `items * 32` was computed unchecked and wrapped in release
    /// builds, launching far too few warps and undercounting triangles.
    #[test]
    fn warp_per_item_refuses_thread_overflow() {
        let too_many = u32::MAX / WARP_SIZE + 1;
        assert!(matches!(warp_per_item(too_many), Err(CudaError::Kernel(_))));
        assert!(matches!(warp_per_item(u32::MAX), Err(CudaError::Kernel(_))));
    }
}
