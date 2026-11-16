//! Graphs kept on the GPU between calls, under handles, within a memory budget.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::csr_export::{CsrArrays, required_bytes};
use crate::device::GpuDevice;
use crate::error::CudaError;
use crate::gpu_graph::GpuGraph;

/// Handles come from one process-wide counter, so a handle is never reused,
/// not even by another registry.
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

/// Names a graph loaded into a [`GraphRegistry`]. Never reused within a
/// process: a dropped or evicted graph's handle stays unknown for good.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphHandle(NonZeroU64);

impl GraphHandle {
    /// The handle as a number (for the C interface and error messages).
    pub fn get(self) -> u64 {
        self.0.get()
    }

    fn next() -> Self {
        let value = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
        Self(NonZeroU64::new(value).expect("graph handle counter overflowed"))
    }
}

struct Entry {
    graph: Arc<GpuGraph>,
    bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct State {
    graphs: HashMap<GraphHandle, Entry>,
    /// Bytes of the graphs in `graphs`.
    resident: usize,
    /// Bytes of uploads in flight, counted against the budget before they land.
    reserved: usize,
    /// Logical clock for least-recently-used order.
    clock: u64,
}

impl State {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Evicts least recently used graphs until `required` more bytes fit in
    /// `budget`. Returns whether they fit.
    fn make_room(&mut self, required: usize, budget: usize) -> bool {
        while self.resident + self.reserved + required > budget {
            let Some(oldest) = self
                .graphs
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&handle, _)| handle)
            else {
                return false;
            };
            if let Some(entry) = self.graphs.remove(&oldest) {
                self.resident -= entry.bytes;
            }
        }
        true
    }
}

/// Graphs on one GPU, kept between calls within a memory budget.
///
/// Loading a graph that does not fit evicts the least recently used ones. A
/// graph evicted while someone holds it (from [`get`](Self::get)) stays alive
/// until they drop it; only its handle stops working.
pub struct GraphRegistry {
    device: GpuDevice,
    budget: usize,
    state: Mutex<State>,
}

impl GraphRegistry {
    /// A registry on `device` that keeps at most `budget_bytes` of graphs.
    pub fn new(device: GpuDevice, budget_bytes: usize) -> Self {
        Self {
            device,
            budget: budget_bytes,
            state: Mutex::new(State::default()),
        }
    }

    /// The default budget for a device: half of its total memory, the rest
    /// left for the algorithms' working memory.
    pub fn default_budget(total_memory: usize) -> usize {
        total_memory / 2
    }

    /// Validates and uploads `csr`, evicting least recently used graphs to make
    /// room, and returns its handle.
    ///
    /// # Errors
    ///
    /// [`CudaError::InvalidCsr`] for a malformed CSR; [`CudaError::OutOfMemory`]
    /// when the graph alone exceeds the budget (nothing is evicted then);
    /// [`CudaError::DeviceOutOfMemory`] when the driver refuses the memory.
    pub fn load(&self, csr: CsrArrays) -> Result<GraphHandle, CudaError> {
        csr.validate()?;
        let required = required_bytes(csr.num_nodes, csr.num_edges, csr.shape);
        if required > self.budget {
            return Err(CudaError::OutOfMemory {
                required,
                available: self.budget,
            });
        }
        {
            let mut state = self.lock();
            if !state.make_room(required, self.budget) {
                // Only uploads in flight are left in the way.
                return Err(CudaError::OutOfMemory {
                    required,
                    available: self.budget - state.reserved,
                });
            }
            state.reserved += required;
        }

        // Upload outside the lock, so other handles stay usable meanwhile.
        let uploaded = GpuGraph::from_csr_arrays(csr, &self.device);

        let mut state = self.lock();
        state.reserved -= required;
        let graph = uploaded?;
        let handle = GraphHandle::next();
        let last_used = state.tick();
        state.resident += required;
        state.graphs.insert(
            handle,
            Entry {
                graph: Arc::new(graph),
                bytes: required,
                last_used,
            },
        );
        Ok(handle)
    }

    /// The graph under `handle`, marked most recently used; `None` if it was
    /// never loaded, was dropped or was evicted.
    pub fn get(&self, handle: GraphHandle) -> Option<Arc<GpuGraph>> {
        let mut state = self.lock();
        let now = state.tick();
        let entry = state.graphs.get_mut(&handle)?;
        entry.last_used = now;
        Some(Arc::clone(&entry.graph))
    }

    /// Drops the graph under `handle`; whether it was loaded.
    pub fn drop_graph(&self, handle: GraphHandle) -> bool {
        let mut state = self.lock();
        match state.graphs.remove(&handle) {
            Some(entry) => {
                state.resident -= entry.bytes;
                true
            }
            None => false,
        }
    }

    /// The budget in bytes.
    pub fn budget_bytes(&self) -> usize {
        self.budget
    }

    /// Bytes of the graphs loaded now.
    pub fn resident_bytes(&self) -> usize {
        self.lock().resident
    }

    /// Number of graphs loaded now.
    pub fn len(&self) -> usize {
        self.lock().graphs.len()
    }

    /// Whether no graph is loaded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The device the graphs live on.
    pub fn device(&self) -> &GpuDevice {
        &self.device
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // The state stays consistent at every await-free step, so a panic in
        // another thread does not invalidate it.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
