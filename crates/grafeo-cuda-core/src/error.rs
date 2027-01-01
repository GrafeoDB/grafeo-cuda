use thiserror::Error;

use crate::shape::GraphShape;

/// Errors from GPU operations.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum CudaError {
    /// No CUDA-capable device was found on this system.
    #[error("no CUDA device found")]
    NoDevice,

    /// The CUDA driver returned an error.
    #[error("CUDA driver error: {0}")]
    Driver(#[from] cudarc::driver::DriverError),

    /// The graph alone is larger than the GPU memory budget.
    #[error(
        "graph too large for the GPU memory budget: {required} bytes required, {available} bytes in the budget"
    )]
    OutOfMemory {
        /// Bytes needed for the graph on the device.
        required: usize,
        /// Bytes in the budget.
        available: usize,
    },

    /// The driver refused an allocation: other programs hold the device memory.
    #[error("the GPU has no free memory for {required} bytes (other programs hold it)")]
    DeviceOutOfMemory {
        /// Bytes the allocation needed.
        required: usize,
    },

    /// The call's deadline passed before the algorithm finished.
    #[error("deadline exceeded")]
    DeadlineExceeded,

    /// The algorithm needs a graph of another shape.
    #[error("{algorithm} needs a {expected} graph")]
    WrongShape {
        /// The algorithm's name, as Grafeo names it.
        algorithm: &'static str,
        /// The shape it reads.
        expected: GraphShape,
    },

    /// No graph is loaded under this handle (never loaded, dropped or evicted).
    #[error("no GPU graph under handle {0}")]
    UnknownHandle(u64),

    /// The accelerator does not run this call (the reason says why); the caller
    /// should have asked `supports` first and run it on the CPU.
    #[error("not supported on the GPU: {0}")]
    Unsupported(String),

    /// A kernel launch or execution failed.
    #[error("kernel error: {0}")]
    Kernel(String),

    /// Failed to export the graph from Grafeo to CSR format.
    #[error("CSR export failed: {0}")]
    Export(String),

    /// CSR arrays handed to the GPU are malformed for their shape (see
    /// [`crate::validate_csr`]).
    ///
    /// Rejected before any transfer, because the kernels index `offsets` and
    /// `targets` without bounds checks.
    #[error("invalid CSR: {0}")]
    InvalidCsr(String),
}

impl CudaError {
    /// Whether the driver refused device memory (other programs hold it),
    /// as [`CudaError::DeviceOutOfMemory`] or as a raw driver error.
    pub fn is_device_out_of_memory(&self) -> bool {
        match self {
            Self::DeviceOutOfMemory { .. } => true,
            Self::Driver(error) => {
                error.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
            }
            _ => false,
        }
    }
}
