use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
#[cfg(feature = "grafeo")]
use grafeo_engine::GrafeoDB;

#[cfg(feature = "grafeo")]
use crate::csr_export::export_simple_undirected;
use crate::csr_export::{CsrArrays, required_bytes, transpose, validate_csr};
use crate::device::GpuDevice;
use crate::error::CudaError;
use crate::shape::GraphShape;

/// A graph stored in GPU memory as CSR arrays.
///
/// The graph is a read-only copy: changes to its source after transfer are not
/// reflected.
pub struct GpuGraph {
    /// CSR row pointers on GPU.
    pub offsets: CudaSlice<u32>,
    /// CSR column indices on GPU.
    pub targets: CudaSlice<u32>,
    /// Number of nodes.
    pub num_nodes: u32,
    /// Number of edge entries in the CSR (may be 2x logical edges if symmetric).
    pub num_edges: u32,
    /// How the arrays represent the graph.
    pub shape: GraphShape,
    /// The reverse CSR (in-edges), uploaded for [`GraphShape::Directed`] graphs
    /// only: a symmetric graph is its own reverse.
    pub reverse: Option<ReverseCsr>,
    /// Reference to the stream this graph was created on.
    pub stream: Arc<CudaStream>,
}

/// The in-edges of a directed graph on the GPU: node `v`'s sources are
/// `sources[offsets[v]..offsets[v + 1]]`, ascending, duplicates kept.
pub struct ReverseCsr {
    /// Row pointers, one per node plus one.
    pub offsets: CudaSlice<u32>,
    /// Source node of each in-edge.
    pub sources: CudaSlice<u32>,
}

impl GpuGraph {
    /// Transfer a Grafeo graph to GPU memory.
    ///
    /// Exports the current graph state as the simple undirected graph
    /// ([`GraphShape::Symmetric`]) and copies the arrays to the GPU.
    ///
    /// Reads through [`GrafeoDB::snapshot`], so databases backed by an external
    /// store (`GrafeoDB::with_store`, `GrafeoDB::with_read_store`) work too.
    /// CSR index `i` is the node at position `i` of the store's `node_ids(view)`,
    /// see [`export_simple_undirected`].
    #[cfg(feature = "grafeo")]
    pub fn from_grafeo(db: &GrafeoDB, gpu_device: &GpuDevice) -> Result<Self, CudaError> {
        Self::from_csr_arrays(snapshot_csr(db)?, gpu_device)
    }

    /// Transfer pre-built CSR arrays to GPU memory.
    ///
    /// The arrays are checked with [`CsrArrays::validate`] first. A
    /// [`GraphShape::Directed`] graph also gets its reverse CSR uploaded.
    pub fn from_csr_arrays(csr: CsrArrays, gpu_device: &GpuDevice) -> Result<Self, CudaError> {
        csr.validate()?;
        Self::upload(&csr.offsets, &csr.targets, csr.shape, gpu_device)
    }

    /// Transfer pre-built CSR slices to GPU memory.
    ///
    /// Takes borrowed slices instead of owned vecs, copying the data.
    /// The slices are checked with [`validate_csr`] for `shape` first.
    pub fn from_csr_slices(
        offsets: &[u32],
        targets: &[u32],
        shape: GraphShape,
        gpu_device: &GpuDevice,
    ) -> Result<Self, CudaError> {
        validate_csr(offsets, targets, shape)?;
        Self::upload(offsets, targets, shape, gpu_device)
    }

    /// Bytes the graph takes on the device ([`required_bytes`] of its counts
    /// and shape).
    pub fn device_bytes(&self) -> usize {
        required_bytes(self.num_nodes, self.num_edges, self.shape)
    }

    /// Uploads validated arrays (and the reverse CSR of a directed graph).
    pub(crate) fn upload(
        offsets: &[u32],
        targets: &[u32],
        shape: GraphShape,
        gpu_device: &GpuDevice,
    ) -> Result<Self, CudaError> {
        let stream = Arc::clone(gpu_device.stream());
        // Uploads may come from any thread (the registry uploads outside its
        // lock, Python releases the GIL): make the device's context current.
        stream.context().bind_to_thread()?;
        let num_nodes = (offsets.len() - 1) as u32;
        let num_edges = targets.len() as u32;
        let required = required_bytes(num_nodes, num_edges, shape);

        let offsets_gpu = copy_to_device(&stream, offsets, required)?;
        let targets_gpu = copy_to_device(&stream, targets, required)?;
        let reverse = match shape {
            GraphShape::Directed => {
                let (reverse_offsets, sources) = transpose(offsets, targets);
                Some(ReverseCsr {
                    offsets: copy_to_device(&stream, &reverse_offsets, required)?,
                    sources: copy_to_device(&stream, &sources, required)?,
                })
            }
            GraphShape::Symmetric => None,
        };

        Ok(Self {
            offsets: offsets_gpu,
            targets: targets_gpu,
            num_nodes,
            num_edges,
            shape,
            reverse,
            stream,
        })
    }
}

/// A graph can be dropped on any thread (an eviction, a Python finalizer).
/// cudarc frees each buffer without making its context current, and a free on
/// a thread without it fails and is recorded on the context, to be returned by
/// the next unrelated call. Binding first makes the frees succeed.
impl Drop for GpuGraph {
    fn drop(&mut self) {
        let context = self.stream.context();
        context.record_err(context.bind_to_thread());
    }
}

/// Copies `data` to the device. An allocation the driver refuses for lack of
/// memory (other programs hold it) becomes [`CudaError::DeviceOutOfMemory`],
/// naming the bytes the whole graph needs.
fn copy_to_device(
    stream: &Arc<CudaStream>,
    data: &[u32],
    required: usize,
) -> Result<CudaSlice<u32>, CudaError> {
    stream.clone_htod(data).map_err(|error| {
        if error.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
            CudaError::DeviceOutOfMemory { required }
        } else {
            CudaError::Driver(error)
        }
    })
}

/// Exports the active graph of `db` as the simple undirected graph, pinned at
/// the current committed epoch via [`GrafeoDB::snapshot`].
#[cfg(feature = "grafeo")]
fn snapshot_csr(db: &GrafeoDB) -> Result<CsrArrays, CudaError> {
    let snapshot = db
        .snapshot()
        .map_err(|e| CudaError::Export(e.to_string()))?;
    export_simple_undirected(snapshot.store(), snapshot.view())
}

#[cfg(all(test, feature = "grafeo"))]
mod tests {
    use std::sync::Arc;

    use grafeo_core::RowGroupStore;
    use grafeo_engine::database::BatchEdge;
    use grafeo_engine::{Config, GrafeoDB};

    use super::snapshot_csr;

    /// Regression: `from_grafeo` used `GrafeoDB::store()`, which panics for
    /// databases created via `with_store` over an external store.
    #[test]
    fn snapshot_reads_external_store() {
        let store = Arc::new(RowGroupStore::new());
        let db = GrafeoDB::with_store(store, Config::in_memory()).unwrap();
        let alix = db.create_node(&["Person"]).unwrap();
        let gus = db.create_node(&["Person"]).unwrap();
        let vincent = db.create_node(&["Person"]).unwrap();
        db.batch_create_edges(vec![
            BatchEdge::new(alix, gus, "KNOWS"),
            BatchEdge::new(gus, vincent, "KNOWS"),
        ])
        .unwrap();

        let csr = snapshot_csr(&db).unwrap();
        assert_eq!(csr.num_nodes, 3);
        assert_eq!(csr.offsets, vec![0, 1, 3, 4]);
        assert_eq!(csr.targets, vec![1, 0, 2, 1]);
        csr.validate().unwrap();
    }

    #[test]
    fn snapshot_reads_built_in_store() {
        let db = GrafeoDB::new_in_memory();
        let amsterdam = db.create_node(&["City"]).unwrap();
        let berlin = db.create_node(&["City"]).unwrap();
        db.batch_create_edges(vec![BatchEdge::new(amsterdam, berlin, "ROAD")])
            .unwrap();

        let csr = snapshot_csr(&db).unwrap();
        assert_eq!(csr.offsets, vec![0, 1, 2]);
        assert_eq!(csr.targets, vec![1, 0]);
    }
}
