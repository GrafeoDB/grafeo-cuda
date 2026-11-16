//! GPU accelerator for Grafeo's whole-graph algorithms.
//!
//! Grafeo's engine builds the graph an algorithm reads (as CSR, in the shape
//! the CPU algorithm reads), loads it once with
//! [`GpuAccelerator::load_graph`], and runs `pagerank`, `total_triangles` and
//! `ktruss` on it with [`GpuAccelerator::run`] as long as the graph has not
//! changed. Results are in CSR index order and equal Grafeo's CPU algorithms
//! (integer results exactly, PageRank within its tolerance), and repeat
//! bitwise from run to run.

mod accelerator;
mod params;

pub use accelerator::{ALGORITHMS, DeviceInfo, GpuAccelerator};
pub use grafeo_cuda_core::{CsrArrays, CudaError, GraphHandle, GraphShape};
pub use params::{AlgorithmOutput, AlgorithmParams, ParamValue, Support};
