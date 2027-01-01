//! Python bindings for grafeo-cuda.
//!
//! The native module `grafeo_cuda._native` holds `GpuDevice`, `GpuGraph` and
//! `diagnose`; the `grafeo_cuda` package re-exports them, and
//! `python -m grafeo_cuda` prints the diagnosis.

mod diagnose;
mod gpu_graph;

use pyo3::prelude::*;

use gpu_graph::{PyGpuDevice, PyGpuGraph};

#[pymodule]
#[pyo3(name = "_native")]
fn native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGpuDevice>()?;
    m.add_class::<PyGpuGraph>()?;
    m.add_function(wrap_pyfunction!(diagnose::diagnose, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
