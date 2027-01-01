//! Graphs kept on the GPU between calls, under handles, within a memory budget.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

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
    /// Runs in progress on it. It is not evicted meanwhile.
    runs: usize,
    /// Dropped during a run: gone for callers, removed when the last run ends.
    dropped: bool,
}

#[derive(Default)]
struct State {
    graphs: HashMap<GraphHandle, Entry>,
    /// Bytes of the graphs in `graphs`.
    resident: usize,
    /// Bytes reserved and not yet resident: uploads in flight and the working
    /// memory of runs in progress.
    reserved: usize,
    /// Logical clock for least-recently-used order.
    clock: u64,
}

impl State {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// The entry under `handle`, unless it was dropped.
    fn live(&mut self, handle: GraphHandle) -> Option<&mut Entry> {
        self.graphs.get_mut(&handle).filter(|entry| !entry.dropped)
    }

    fn remove(&mut self, handle: GraphHandle) {
        if let Some(entry) = self.graphs.remove(&handle) {
            self.resident -= entry.bytes;
        }
    }

    /// Evicts the least recently used graph other than `keep` that no run is
    /// using; whether one was.
    fn evict_one(&mut self, keep: Option<GraphHandle>) -> bool {
        let Some(oldest) = self
            .graphs
            .iter()
            .filter(|(handle, entry)| Some(**handle) != keep && entry.runs == 0)
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(&handle, _)| handle)
        else {
            return false;
        };
        self.remove(oldest);
        true
    }
}

/// Graphs on one GPU, kept between calls within a memory budget.
///
/// The budget covers the resident graphs, the uploads in flight and the
/// working memory of the runs in progress ([`reserve_for_run`]). Making room
/// evicts the least recently used graphs; when only uploads or runs in flight
/// stand in the way, the caller waits for them instead of failing, so whether a
/// graph fits depends only on its size and the budget. A graph is never evicted
/// during a run on it, and one dropped during a run counts until the run ends.
/// A graph evicted while someone holds it from [`get`](Self::get) stays alive
/// until they drop it, but its handle stops working and its memory no longer
/// counts.
///
/// [`reserve_for_run`]: Self::reserve_for_run
pub struct GraphRegistry {
    device: GpuDevice,
    budget: usize,
    state: Mutex<State>,
    /// Signalled whenever reserved bytes are released or a graph goes: a run may
    /// be waiting for room on that graph.
    released: Condvar,
}

impl GraphRegistry {
    /// A registry on `device` that keeps at most `budget_bytes` of graphs.
    pub fn new(device: GpuDevice, budget_bytes: usize) -> Self {
        Self {
            device,
            budget: budget_bytes,
            state: Mutex::new(State::default()),
            released: Condvar::new(),
        }
    }

    /// The default budget for a device: half of its total memory, the rest
    /// left for other programs and the driver.
    pub fn default_budget(total_memory: usize) -> usize {
        total_memory / 2
    }

    /// Reserves `bytes` against the budget, evicting least recently used
    /// graphs other than `keep` and waiting for uploads and runs in flight as
    /// needed, at most until `deadline`. `bytes` (plus `keep`'s own size) must
    /// fit the budget. Fails when `keep` is evicted or dropped during the wait:
    /// two runs waiting for room must not keep each other's graph.
    fn reserve<'a>(
        &'a self,
        mut state: MutexGuard<'a, State>,
        bytes: usize,
        keep: Option<GraphHandle>,
        deadline: Option<Instant>,
    ) -> Result<MutexGuard<'a, State>, CudaError> {
        loop {
            if let Some(handle) = keep
                && state.live(handle).is_none()
            {
                return Err(CudaError::UnknownHandle(handle.get()));
            }
            if state.resident + state.reserved + bytes <= self.budget {
                state.reserved += bytes;
                return Ok(state);
            }
            if state.evict_one(keep) {
                self.released.notify_all();
            } else {
                // Only uploads and runs in flight are in the way: wait for them.
                state = match deadline {
                    None => self
                        .released
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner),
                    Some(deadline) => {
                        let left = deadline
                            .checked_duration_since(Instant::now())
                            .ok_or(CudaError::DeadlineExceeded)?;
                        self.released
                            .wait_timeout(state, left)
                            .unwrap_or_else(PoisonError::into_inner)
                            .0
                    }
                };
            }
        }
    }

    fn release(&self, state: &mut State, bytes: usize) {
        state.reserved -= bytes;
        self.released.notify_all();
    }

    /// Validates and uploads `csr`, evicting least recently used graphs to make
    /// room, and returns its handle. Waits for uploads and runs in the way, without
    /// a deadline, so end your own [`RunReservation`] before you call it.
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
        drop(self.reserve(self.lock(), required, None, None)?);

        // Upload outside the lock, so other handles stay usable meanwhile.
        let uploaded = GpuGraph::upload(&csr.offsets, &csr.targets, csr.shape, &self.device);

        let mut state = self.lock();
        self.release(&mut state, required);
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
                runs: 0,
                dropped: false,
            },
        );
        Ok(handle)
    }

    /// The graph under `handle` with `working_bytes` of the budget reserved
    /// for a run on it, until the reservation is dropped. Other graphs are
    /// evicted to make room, never this one. Waits for uploads and other runs in
    /// the way at most until `deadline`.
    ///
    /// # Errors
    ///
    /// [`CudaError::UnknownHandle`] for a handle not loaded (or evicted, also
    /// while waiting); [`CudaError::OutOfMemory`] when the graph and its working
    /// memory together exceed the budget; [`CudaError::DeadlineExceeded`] when
    /// there is no room before the deadline.
    pub fn reserve_for_run(
        &self,
        handle: GraphHandle,
        working_bytes: usize,
        deadline: Option<Instant>,
    ) -> Result<RunReservation<'_>, CudaError> {
        let mut state = self.lock();
        let now = state.tick();
        let entry = state
            .live(handle)
            .ok_or(CudaError::UnknownHandle(handle.get()))?;
        entry.last_used = now;
        let required = entry.bytes.saturating_add(working_bytes);
        if required > self.budget {
            return Err(CudaError::OutOfMemory {
                required,
                available: self.budget,
            });
        }
        let mut state = self.reserve(state, working_bytes, Some(handle), deadline)?;
        let entry = state.live(handle).expect("reserve keeps the graph");
        entry.runs += 1;
        Ok(RunReservation {
            graph: Arc::clone(&entry.graph),
            registry: self,
            handle,
            bytes: working_bytes,
        })
    }

    /// The graph under `handle`, marked most recently used; `None` if it was
    /// never loaded, was dropped or was evicted.
    pub fn get(&self, handle: GraphHandle) -> Option<Arc<GpuGraph>> {
        let mut state = self.lock();
        let now = state.tick();
        let entry = state.live(handle)?;
        entry.last_used = now;
        Some(Arc::clone(&entry.graph))
    }

    /// Drops the graph under `handle`; whether it was loaded. During a run on
    /// it, its memory is freed when the run ends.
    pub fn drop_graph(&self, handle: GraphHandle) -> bool {
        let mut state = self.lock();
        let Some(entry) = state.live(handle) else {
            return false;
        };
        if entry.runs > 0 {
            entry.dropped = true;
        } else {
            state.remove(handle);
        }
        self.released.notify_all();
        true
    }

    /// The budget in bytes.
    pub fn budget_bytes(&self) -> usize {
        self.budget
    }

    /// Bytes of the graphs on the device now, also of a graph dropped during a
    /// run that has not ended.
    pub fn resident_bytes(&self) -> usize {
        self.lock().resident
    }

    /// Number of graphs loaded now.
    pub fn len(&self) -> usize {
        let state = self.lock();
        state.graphs.values().filter(|entry| !entry.dropped).count()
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
        // Every update leaves the state consistent before it unlocks, so a
        // panic in another thread does not invalidate it.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A graph and the budget reserved for a run on it; the reservation ends when
/// this is dropped.
pub struct RunReservation<'a> {
    graph: Arc<GpuGraph>,
    registry: &'a GraphRegistry,
    handle: GraphHandle,
    bytes: usize,
}

impl RunReservation<'_> {
    /// The graph being run.
    pub fn graph(&self) -> &Arc<GpuGraph> {
        &self.graph
    }
}

impl Drop for RunReservation<'_> {
    fn drop(&mut self) {
        let mut state = self.registry.lock();
        if let Some(entry) = state.graphs.get_mut(&self.handle) {
            entry.runs -= 1;
            if entry.dropped && entry.runs == 0 {
                state.remove(self.handle);
            }
        }
        self.registry.release(&mut state, self.bytes);
    }
}
