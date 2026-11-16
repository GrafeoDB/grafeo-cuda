//! GPU acceleration core for Grafeo.
//!
//! Provides device management, CSR graphs of a given shape, host-device memory
//! transfer and (with the `grafeo` feature) CSR export from Grafeo stores.
//! Algorithm kernels live in `grafeo-cuda-algos`.

pub mod csr_export;
pub mod device;
pub mod error;
pub mod gpu_graph;
pub mod registry;
pub mod shape;

pub use csr_export::{
    CsrArrays, from_edge_pairs, from_edge_pairs_oriented, parse_tsv_to_edges, required_bytes,
    transpose, validate_csr,
};
#[cfg(feature = "grafeo")]
pub use csr_export::{export_directed_multigraph, export_simple_undirected};
pub use device::{DeviceProperties, GpuDevice, driver_version};
pub use error::CudaError;
pub use gpu_graph::{GpuGraph, ReverseCsr};
pub use registry::{GraphHandle, GraphRegistry, RunReservation};
pub use shape::GraphShape;
