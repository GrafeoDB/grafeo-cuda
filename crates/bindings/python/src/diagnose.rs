//! `grafeo_cuda.diagnose()`: whether the GPU path works on this machine, and
//! if not, why.

use pyo3::prelude::*;
use pyo3::types::PyDict;

use grafeo_cuda::{AlgorithmOutput, AlgorithmParams, GpuAccelerator, ParamValue};
use grafeo_cuda_core::{GpuDevice, driver_version, from_edge_pairs};

/// The driver CUDA version PTX ISA 8.5 needs (CUDA 12.5).
const MINIMUM_DRIVER: i32 = 12050;

/// Runs the K4 smoke test on a private accelerator: triangles, PageRank and
/// the truss decomposition.
fn smoke_test(device: &GpuDevice) -> Result<(), String> {
    let accelerator = GpuAccelerator::new(device.clone(), 1 << 20);
    let k4 = from_edge_pairs(&[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], 4, true);
    let handle = accelerator.load_graph(k4).map_err(|e| e.to_string())?;
    let run = |algorithm: &str, params: &AlgorithmParams| {
        accelerator
            .run(handle, algorithm, params, None)
            .map_err(|e| format!("{algorithm}: {e}"))
    };

    match run("total_triangles", &AlgorithmParams::new())? {
        AlgorithmOutput::Count(4) => {}
        other => return Err(format!("total_triangles gave {other:?}, expected 4")),
    }

    let mut params = AlgorithmParams::new();
    params.set("damping", ParamValue::Float(0.85));
    params.set("max_iterations", ParamValue::Int(100));
    params.set("tolerance", ParamValue::Float(1e-6));
    params.set("directed", ParamValue::Bool(false));
    match run("pagerank", &params)? {
        AlgorithmOutput::NodeValues { values, .. }
            if values.iter().all(|&v| (v - 0.25).abs() <= 1e-12) => {}
        other => return Err(format!("pagerank gave {other:?}, expected 0.25 each")),
    }

    match run("ktruss", &AlgorithmParams::new())? {
        AlgorithmOutput::EdgeTruss { max_truss: 4, .. } => Ok(()),
        other => Err(format!("ktruss gave {other:?}, expected max truss 4")),
    }
}

/// Reports the driver, the device, whether the driver can run the embedded
/// kernels, and a smoke test, with a one-line verdict.
///
/// Returns:
///     dict with keys 'driver_version' (int or None), 'device' (str or None),
///     'total_memory' (int or None), 'ptx_isa' (str), 'ptx_supported' (bool or
///     None), 'smoke_test' (str: 'passed', 'not run' or the error) and
///     'verdict' (str).
#[pyfunction]
pub fn diagnose(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let (driver, properties, smoke, verdict) = py.detach(|| {
        let driver = driver_version();
        let device = driver.map(|_| GpuDevice::new(0));
        let (smoke, verdict) = match (driver, &device) {
            (Some(_), Some(Err(error))) => (
                "not run".to_string(),
                format!("No CUDA device can be used: {error}"),
            ),
            (Some(version), Some(Ok(_))) if version < MINIMUM_DRIVER => (
                "not run".to_string(),
                "Driver too old: needs CUDA 12.5 or newer (driver 555 or newer) for PTX ISA 8.5"
                    .to_string(),
            ),
            (Some(_), Some(Ok(device))) => match smoke_test(device) {
                Ok(()) => (
                    "passed".to_string(),
                    format!("GPU acceleration available on {}", device.properties().name),
                ),
                Err(error) => (error.clone(), format!("Smoke test failed: {error}")),
            },
            _ => ("not run".to_string(), "No NVIDIA driver found".to_string()),
        };
        let properties = device
            .and_then(Result::ok)
            .map(|device| device.properties().clone());
        (driver, properties, smoke, verdict)
    });

    let report = PyDict::new(py);
    report.set_item("ptx_isa", grafeo_cuda_algos::PTX_ISA_VERSION)?;
    report.set_item("driver_version", driver)?;
    report.set_item("ptx_supported", driver.map(|v| v >= MINIMUM_DRIVER))?;
    report.set_item("device", properties.as_ref().map(|p| p.name.clone()))?;
    report.set_item("total_memory", properties.map(|p| p.total_memory))?;
    report.set_item("smoke_test", smoke)?;
    report.set_item("verdict", verdict)?;
    Ok(report)
}
