//! GPU accelerator for Grafeo's whole-graph algorithms.
//!
//! Grafeo's engine builds the graph an algorithm reads (as CSR, in the shape
//! the CPU algorithm reads), loads it once with
//! [`GpuAccelerator::load_graph`], and runs the [`ALGORITHMS`] on it with
//! [`GpuAccelerator::run`] as long as the graph has not changed. Results are in
//! CSR index order and repeat bitwise from run to run. They equal Grafeo's CPU
//! algorithms: whole numbers and clustering coefficients exactly, PageRank and
//! betweenness within rounding. `louvain` and `label_propagation` can find other
//! communities than the CPU; [`GpuAccelerator::supports`] says so with
//! [`Support::OptIn`].

mod accelerator;
mod params;

pub use accelerator::{ALGORITHMS, DeviceInfo, GpuAccelerator};
pub use grafeo_cuda_algos::clustering::ClusteringResult;
pub use grafeo_cuda_core::{CsrArrays, CudaError, GpuDevice, GraphHandle, GraphShape};
pub use params::{AlgorithmOutput, AlgorithmParams, ParamValue, Support};
