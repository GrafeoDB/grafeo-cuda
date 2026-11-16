//! The accelerator: graphs kept on one GPU, and the algorithms run on them.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use grafeo_cuda_algos::{k_truss, pagerank, triangle_counting};
use grafeo_cuda_core::{
    CsrArrays, CudaError, GpuDevice, GpuGraph, GraphHandle, GraphRegistry, GraphShape,
};

use crate::params::{AlgorithmOutput, AlgorithmParams, ParamValue, Support};

/// The algorithms the accelerator runs, by Grafeo's names.
pub const ALGORITHMS: &[&str] = &["pagerank", "total_triangles", "ktruss"];

/// The device and what the accelerator holds on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Device name, such as "NVIDIA GeForce RTX 4090".
    pub name: String,
    /// Device ordinal.
    pub ordinal: usize,
    /// Total device memory in bytes.
    pub total_memory: usize,
    /// Bytes the accelerator may keep graphs in.
    pub budget_bytes: usize,
    /// Bytes of the graphs it holds now.
    pub resident_bytes: usize,
    /// Number of graphs it holds now.
    pub resident_graphs: usize,
    /// PTX ISA of the embedded kernels.
    pub ptx_isa: &'static str,
}

/// Graphs kept on one GPU between calls, and the algorithms Grafeo's hook runs
/// on them.
///
/// Use [`shared`](Self::shared) for the process-wide instance of a device,
/// which every database in the process shares (one budget, one eviction
/// order). [`new`](Self::new) makes a private one, for diagnostics and tests.
pub struct GpuAccelerator {
    registry: GraphRegistry,
    /// Runs are serialized, since they share the device's stream: whether a run
    /// holds the device, and a signal when it hands it on. A queued run waits
    /// at most until its own deadline.
    busy: Mutex<bool>,
    free: Condvar,
}

/// One accelerator per device ordinal per process.
static SHARED: OnceLock<Mutex<HashMap<usize, Arc<GpuAccelerator>>>> = OnceLock::new();

impl GpuAccelerator {
    /// A private accelerator on `device` keeping at most `budget_bytes` of
    /// graphs.
    pub fn new(device: GpuDevice, budget_bytes: usize) -> Self {
        Self {
            registry: GraphRegistry::new(device, budget_bytes),
            busy: Mutex::new(false),
            free: Condvar::new(),
        }
    }

    /// The process-wide accelerator for device `ordinal`, created on first use
    /// with the default budget (half of the device's memory).
    pub fn shared(ordinal: usize) -> Result<Arc<Self>, CudaError> {
        Self::shared_inner(ordinal, None)
    }

    /// The process-wide accelerator for device `ordinal`. The first call
    /// creates it with `budget_bytes`; later calls return the existing
    /// instance whatever budget they pass ([`device_info`](Self::device_info)
    /// tells them the budget in force).
    pub fn shared_with_budget(ordinal: usize, budget_bytes: usize) -> Result<Arc<Self>, CudaError> {
        Self::shared_inner(ordinal, Some(budget_bytes))
    }

    fn shared_inner(ordinal: usize, budget: Option<usize>) -> Result<Arc<Self>, CudaError> {
        let mut instances = SHARED
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = instances.get(&ordinal) {
            return Ok(Arc::clone(existing));
        }
        let device = GpuDevice::new(ordinal)?;
        let budget = budget
            .unwrap_or_else(|| GraphRegistry::default_budget(device.properties().total_memory));
        let accelerator = Arc::new(Self::new(device, budget));
        instances.insert(ordinal, Arc::clone(&accelerator));
        Ok(accelerator)
    }

    /// The device and what the accelerator holds on it.
    pub fn device_info(&self) -> DeviceInfo {
        let properties = self.registry.device().properties();
        DeviceInfo {
            name: properties.name.clone(),
            ordinal: properties.ordinal,
            total_memory: properties.total_memory,
            budget_bytes: self.registry.budget_bytes(),
            resident_bytes: self.registry.resident_bytes(),
            resident_graphs: self.registry.len(),
            ptx_isa: grafeo_cuda_algos::PTX_ISA_VERSION,
        }
    }

    /// Whether the accelerator runs `algorithm` with `params` on a graph of
    /// `shape` (with edge weights if `weighted`). Needs no device.
    pub fn supports(
        algorithm: &str,
        shape: GraphShape,
        weighted: bool,
        params: &AlgorithmParams,
    ) -> Support {
        match check(algorithm, shape, weighted, params) {
            Ok(_) => Support::Yes,
            Err(reason) => Support::No(reason),
        }
    }

    /// Validates and uploads `csr`, returning its handle (see
    /// [`GraphRegistry::load`]).
    pub fn load_graph(&self, csr: CsrArrays) -> Result<GraphHandle, CudaError> {
        self.registry.load(csr)
    }

    /// Drops the graph under `handle`; whether it was loaded.
    pub fn drop_graph(&self, handle: GraphHandle) -> bool {
        self.registry.drop_graph(handle)
    }

    /// Runs `algorithm` on the graph under `handle`, with `remaining` time
    /// before the caller's deadline.
    ///
    /// # Errors
    ///
    /// [`CudaError::UnknownHandle`] for a handle not loaded (or evicted);
    /// [`CudaError::Unsupported`] for a call [`supports`](Self::supports)
    /// declines; [`CudaError::DeadlineExceeded`] once the deadline passes; the
    /// algorithm's own errors.
    pub fn run(
        &self,
        handle: GraphHandle,
        algorithm: &str,
        params: &AlgorithmParams,
        remaining: Option<Duration>,
    ) -> Result<AlgorithmOutput, CudaError> {
        let deadline = remaining.map(|remaining| Instant::now() + remaining);
        let graph = self
            .registry
            .get(handle)
            .ok_or(CudaError::UnknownHandle(handle.get()))?;
        let call = check(algorithm, graph.shape, false, params).map_err(CudaError::Unsupported)?;
        let working = call.working_bytes(graph.num_nodes, graph.num_edges);
        drop(graph);

        // Wait for the device within the deadline, then reserve the run's
        // working memory (evicting other graphs, never this one).
        let _turn = self.turn(deadline)?;
        let reservation = self.registry.reserve_for_run(handle, working)?;
        Self::execute(reservation.graph(), &call, deadline).map_err(|error| {
            // The driver refused memory during the run: other programs
            // hold it. Reported as such, so the engine can fall back.
            if error.is_device_out_of_memory() {
                CudaError::DeviceOutOfMemory { required: working }
            } else {
                error
            }
        })
    }

    /// Waits for the device until `deadline`; the turn ends when the returned
    /// guard is dropped.
    fn turn(&self, deadline: Option<Instant>) -> Result<Turn<'_>, CudaError> {
        let mut busy = self.busy.lock().unwrap_or_else(PoisonError::into_inner);
        while *busy {
            busy = match deadline {
                None => self.free.wait(busy).unwrap_or_else(PoisonError::into_inner),
                Some(deadline) => {
                    let left = deadline
                        .checked_duration_since(Instant::now())
                        .ok_or(CudaError::DeadlineExceeded)?;
                    self.free
                        .wait_timeout(busy, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
            };
        }
        *busy = true;
        Ok(Turn { accelerator: self })
    }

    fn execute(
        graph: &GpuGraph,
        call: &Call,
        deadline: Option<Instant>,
    ) -> Result<AlgorithmOutput, CudaError> {
        match *call {
            Call::PageRank {
                damping,
                max_iterations,
                tolerance,
            } => {
                let result =
                    pagerank::pagerank(graph, damping, max_iterations, tolerance, deadline)?;
                Ok(AlgorithmOutput::NodeValues {
                    values: result.ranks,
                    converged: result.converged,
                    iterations: result.iterations,
                })
            }
            Call::TotalTriangles => Ok(AlgorithmOutput::Count(
                triangle_counting::triangle_count(graph, deadline)?.total_triangles,
            )),
            Call::KTruss { k: Some(k) } => Ok(AlgorithmOutput::Edges(
                k_truss::k_truss(graph, k, deadline)?.edges,
            )),
            Call::KTruss { k: None } => {
                let result = k_truss::truss_decomposition(graph, deadline)?;
                Ok(AlgorithmOutput::EdgeTruss {
                    edges: result.edges,
                    max_truss: result.max_truss,
                })
            }
        }
    }
}

/// The device belongs to one run at a time; dropping this hands it on.
struct Turn<'a> {
    accelerator: &'a GpuAccelerator,
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let mut busy = self
            .accelerator
            .busy
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *busy = false;
        self.accelerator.free.notify_one();
    }
}

/// A call the accelerator runs, with its arguments checked and converted.
enum Call {
    PageRank {
        damping: f64,
        max_iterations: u32,
        tolerance: f64,
    },
    TotalTriangles,
    KTruss {
        k: Option<u32>,
    },
}

impl Call {
    /// Device bytes the run allocates besides the graph, from what each driver
    /// allocates (an upper bound, so a run within the budget does not run out).
    fn working_bytes(&self, nodes: u32, entries: u32) -> usize {
        let (n, m) = (nodes as usize, entries as usize);
        match self {
            // two f64 rank vectors, u32 out-degrees, f64 block partials, two
            // f64 results
            Call::PageRank { .. } => 20 * n + 8 * n.div_ceil(256) + 16,
            // u32 forward counts, u32 prefix sums (n + 1), one u64 result
            Call::TotalTriangles => 8 * n + 12,
            // u32 support, u8 removed mask, u32 truss numbers, one u32 counter
            Call::KTruss { .. } => 9 * m + 4,
        }
    }
}

/// Checks a call and converts its arguments, or says why it is declined.
fn check(
    algorithm: &str,
    shape: GraphShape,
    weighted: bool,
    params: &AlgorithmParams,
) -> Result<Call, String> {
    if !ALGORITHMS.contains(&algorithm) {
        return Err(format!("{algorithm} is not accelerated on the GPU"));
    }
    if weighted {
        return Err(format!(
            "{algorithm} on a weighted graph is not accelerated on the GPU"
        ));
    }
    let allowed: &[&str] = match algorithm {
        "pagerank" => &["damping", "max_iterations", "tolerance", "directed"],
        "ktruss" => &["k"],
        _ => &[],
    };
    if let Some(unknown) = params.names().find(|name| !allowed.contains(name)) {
        return Err(format!(
            "{algorithm} on the GPU does not take the argument {unknown}"
        ));
    }
    let needs_shape = |expected: GraphShape| {
        if shape == expected {
            Ok(())
        } else {
            Err(format!(
                "{algorithm} here reads a {expected} graph, not a {shape} one"
            ))
        }
    };
    match algorithm {
        "pagerank" => {
            let directed = match params.get("directed") {
                None => true,
                Some(ParamValue::Bool(directed)) => directed,
                Some(other) => {
                    return Err(format!(
                        "pagerank: directed must be a boolean, got {other:?}"
                    ));
                }
            };
            needs_shape(if directed {
                GraphShape::Directed
            } else {
                GraphShape::Symmetric
            })?;
            Ok(Call::PageRank {
                damping: float(params, "damping")?,
                max_iterations: count(params, "max_iterations", 0)?
                    .ok_or("pagerank: max_iterations is missing")?,
                tolerance: float(params, "tolerance")?,
            })
        }
        "total_triangles" => {
            needs_shape(GraphShape::Symmetric)?;
            Ok(Call::TotalTriangles)
        }
        _ => {
            needs_shape(GraphShape::Symmetric)?;
            Ok(Call::KTruss {
                k: count(params, "k", 3)?,
            })
        }
    }
}

fn float(params: &AlgorithmParams, name: &str) -> Result<f64, String> {
    match params.get(name) {
        Some(ParamValue::Float(value)) => Ok(value),
        Some(other) => Err(format!("{name} must be a number, got {other:?}")),
        None => Err(format!("{name} is missing")),
    }
}

/// An optional integer argument of at least `min` that fits `u32`.
fn count(params: &AlgorithmParams, name: &str, min: i64) -> Result<Option<u32>, String> {
    match params.get(name) {
        None => Ok(None),
        Some(ParamValue::Int(value)) if value >= min => u32::try_from(value)
            .map(Some)
            .map_err(|_| format!("{name} = {value} is too large for the GPU")),
        Some(ParamValue::Int(value)) => Err(format!("{name} must be at least {min}, got {value}")),
        Some(other) => Err(format!("{name} must be an integer, got {other:?}")),
    }
}
