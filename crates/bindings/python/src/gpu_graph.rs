//! Python wrappers for `GpuDevice` and `GpuGraph`.

use pyo3::prelude::*;
use pyo3::types::PyDict;

use grafeo_cuda_algos::{
    betweenness, bfs, clustering, community, components, k_core, k_truss, pagerank,
    triangle_counting,
};
use grafeo_cuda_core::csr_export::from_edge_pairs;
use grafeo_cuda_core::device::GpuDevice;
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;
use grafeo_cuda_core::shape::GraphShape;

fn runtime_error(error: CudaError) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(error.to_string())
}

/// A CUDA GPU device.
#[pyclass(name = "GpuDevice")]
pub struct PyGpuDevice {
    pub(crate) inner: GpuDevice,
}

#[pymethods]
impl PyGpuDevice {
    /// Initialize a GPU device by ordinal (0 = first GPU).
    #[new]
    #[pyo3(signature = (ordinal=0))]
    fn new(ordinal: usize) -> PyResult<Self> {
        let inner = GpuDevice::new(ordinal).map_err(runtime_error)?;
        Ok(Self { inner })
    }

    /// Device name.
    #[getter]
    fn name(&self) -> String {
        self.inner.properties().name.clone()
    }

    /// Total GPU memory in bytes.
    #[getter]
    fn total_memory(&self) -> usize {
        self.inner.properties().total_memory
    }
}

/// A graph stored in GPU memory (CSR format).
#[pyclass(name = "GpuGraph")]
pub struct PyGpuGraph {
    inner: GpuGraph,
}

#[pymethods]
impl PyGpuGraph {
    /// Create a GpuGraph from raw CSR arrays.
    ///
    /// Args:
    ///     offsets (list[int]): CSR row pointer array.
    ///     targets (list[int]): CSR column index array.
    ///     device: A GpuDevice instance.
    ///     directed (bool): False (default) for a simple undirected graph
    ///         (each edge in both lists, strictly increasing lists, no
    ///         self-loops); True for a directed multigraph (sorted lists,
    ///         parallel edges and self-loops allowed). PageRank and BFS read
    ///         either; betweenness, Louvain and label propagation need a
    ///         directed graph, everything else an undirected one.
    #[staticmethod]
    #[pyo3(signature = (offsets, targets, device, directed=false))]
    fn from_csr(
        py: Python<'_>,
        offsets: Vec<u32>,
        targets: Vec<u32>,
        device: &PyGpuDevice,
        directed: bool,
    ) -> PyResult<Self> {
        let shape = if directed {
            GraphShape::Directed
        } else {
            GraphShape::Symmetric
        };
        let inner = py
            .detach(|| GpuGraph::from_csr_slices(&offsets, &targets, shape, &device.inner))
            .map_err(runtime_error)?;
        Ok(Self { inner })
    }

    /// Create a GpuGraph from edges, in any order.
    ///
    /// Args:
    ///     sources (list[int]): Source node index of each edge, 0-based.
    ///     targets (list[int]): Target node index of each edge.
    ///     num_nodes (int): Number of nodes; isolated nodes count.
    ///     device: A GpuDevice instance.
    ///     directed (bool): False (default) builds the simple undirected graph:
    ///         duplicates and self-loops are dropped. True keeps every edge.
    ///
    /// Raises:
    ///     ValueError: the lists differ in length, or an index is not below
    ///         num_nodes.
    #[staticmethod]
    #[pyo3(signature = (sources, targets, num_nodes, device, directed=false))]
    fn from_edges(
        py: Python<'_>,
        sources: Vec<u32>,
        targets: Vec<u32>,
        num_nodes: u32,
        device: &PyGpuDevice,
        directed: bool,
    ) -> PyResult<Self> {
        let value_error = pyo3::exceptions::PyValueError::new_err::<String>;
        if sources.len() != targets.len() {
            return Err(value_error(format!(
                "sources and targets must have the same length, got {} and {}",
                sources.len(),
                targets.len()
            )));
        }
        if let Some(node) = sources.iter().chain(&targets).find(|&&v| v >= num_nodes) {
            return Err(value_error(format!(
                "an edge names node {node}, but there are {num_nodes} nodes"
            )));
        }
        let inner = py
            .detach(|| {
                let pairs: Vec<(u32, u32)> = sources.into_iter().zip(targets).collect();
                let csr = from_edge_pairs(&pairs, num_nodes, !directed);
                GpuGraph::from_csr_arrays(csr, &device.inner)
            })
            .map_err(runtime_error)?;
        Ok(Self { inner })
    }

    /// Whether the graph is a directed multigraph (False: simple undirected).
    #[getter]
    fn directed(&self) -> bool {
        self.inner.shape == GraphShape::Directed
    }

    /// Number of nodes.
    #[getter]
    fn num_nodes(&self) -> u32 {
        self.inner.num_nodes
    }

    /// Number of edge entries in CSR.
    #[getter]
    fn num_edges(&self) -> u32 {
        self.inner.num_edges
    }

    /// Count all triangles in the graph on GPU.
    ///
    /// Returns:
    ///     dict with keys 'total_triangles' (int) and 'time_seconds' (float).
    fn triangle_count<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| triangle_counting::triangle_count(&self.inner, None))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("total_triangles", result.total_triangles)?;
        dict.set_item("time_seconds", result.time_seconds)?;
        Ok(dict)
    }

    /// Run PageRank on GPU.
    ///
    /// Args:
    ///     damping (float): Damping factor (default 0.85).
    ///     max_iterations (int): Maximum iterations (default 100).
    ///     tolerance (float): Convergence tolerance (default 1e-6).
    ///
    /// Returns:
    ///     dict with keys 'ranks' (list[float]), 'iterations' (int),
    ///     'converged' (bool), 'time_seconds' (float).
    #[pyo3(signature = (damping=0.85, max_iterations=100, tolerance=1e-6))]
    fn pagerank<'py>(
        &self,
        py: Python<'py>,
        damping: f64,
        max_iterations: u32,
        tolerance: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| pagerank::pagerank(&self.inner, damping, max_iterations, tolerance, None))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("ranks", result.ranks)?;
        dict.set_item("iterations", result.iterations)?;
        dict.set_item("converged", result.converged)?;
        dict.set_item("time_seconds", result.time_seconds)?;
        Ok(dict)
    }

    /// Run BFS from a source node on GPU.
    ///
    /// Args:
    ///     source (int): Source node index (0-based).
    ///
    /// Returns:
    ///     dict with keys 'distances' (list[int]), 'reachable' (int),
    ///     'max_depth' (int), 'time_seconds' (float).
    fn bfs<'py>(&self, py: Python<'py>, source: u32) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| bfs::bfs(&self.inner, source))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("distances", result.distances)?;
        dict.set_item("reachable", result.reachable)?;
        dict.set_item("max_depth", result.max_depth)?;
        dict.set_item("time_seconds", result.time_seconds)?;
        Ok(dict)
    }

    /// Extract the k-truss from the graph.
    ///
    /// Args:
    ///     k (int): Truss number (minimum 3).
    ///
    /// Returns:
    ///     dict with keys 'edges' (list[tuple[int,int]]), 'k' (int),
    ///     'iterations' (int), 'time_seconds' (float).
    fn k_truss<'py>(&self, py: Python<'py>, k: u32) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| k_truss::k_truss(&self.inner, k, None))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("edges", result.edges)?;
        dict.set_item("k", result.k)?;
        dict.set_item("iterations", result.iterations)?;
        dict.set_item("time_seconds", result.time_seconds)?;
        Ok(dict)
    }

    /// The truss number of every edge (as Grafeo's CPU `ktruss()` gives it).
    ///
    /// Returns:
    ///     dict with keys 'edges' (list[tuple[int,int,int]], each (u, v, truss)
    ///     with u < v), 'max_truss' (int) and 'time_seconds' (float).
    fn truss_decomposition<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| k_truss::truss_decomposition(&self.inner, None))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("edges", result.edges)?;
        dict.set_item("max_truss", result.max_truss)?;
        dict.set_item("time_seconds", result.time_seconds)?;
        Ok(dict)
    }

    /// Triangles and clustering coefficient of every node.
    ///
    /// Returns:
    ///     dict with keys 'triangle_counts' (list[int]), 'coefficients'
    ///     (list[float]), 'total_triangles' (int) and 'global_coefficient'
    ///     (float).
    fn clustering_coefficient<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| clustering::clustering_coefficient(&self.inner, None))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("triangle_counts", result.triangle_counts)?;
        dict.set_item("coefficients", result.coefficients)?;
        dict.set_item("total_triangles", result.total_triangles)?;
        dict.set_item("global_coefficient", result.global_coefficient)?;
        Ok(dict)
    }

    /// The core number of every node.
    ///
    /// Returns:
    ///     dict with keys 'core_numbers' (list[int]) and 'max_core' (int).
    fn core_numbers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| k_core::core_numbers(&self.inner, None))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("core_numbers", result.core_numbers)?;
        dict.set_item("max_core", result.max_core)?;
        Ok(dict)
    }

    /// The connected component of every node, numbered by their first node.
    ///
    /// Returns:
    ///     dict with keys 'components' (list[int]) and 'count' (int).
    fn connected_components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| components::connected_components(&self.inner, None))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("components", result.components)?;
        dict.set_item("count", result.count)?;
        Ok(dict)
    }

    /// Betweenness centrality of every node (needs a directed graph).
    ///
    /// Args:
    ///     normalized (bool): Scale by 2 / ((n - 1)(n - 2)) (default True).
    ///
    /// Returns:
    ///     list[float]: one score per node.
    #[pyo3(signature = (normalized=true))]
    fn betweenness_centrality(&self, py: Python<'_>, normalized: bool) -> PyResult<Vec<f64>> {
        py.detach(|| betweenness::betweenness_centrality(&self.inner, normalized, None))
            .map_err(runtime_error)
    }

    /// Louvain communities (needs a directed graph, read as undirected).
    ///
    /// The same graph gives the same communities on every run, but they can
    /// differ from Grafeo's CPU `louvain()`.
    ///
    /// Args:
    ///     resolution (float): Higher finds smaller communities (default 1.0).
    ///
    /// Returns:
    ///     dict with keys 'communities' (list[int]), 'modularity' (float) and
    ///     'count' (int).
    #[pyo3(signature = (resolution=1.0))]
    fn louvain<'py>(&self, py: Python<'py>, resolution: f64) -> PyResult<Bound<'py, PyDict>> {
        let result = py
            .detach(|| community::louvain(&self.inner, resolution, None))
            .map_err(runtime_error)?;

        let dict = PyDict::new(py);
        dict.set_item("communities", result.communities)?;
        dict.set_item("modularity", result.modularity)?;
        dict.set_item("count", result.count)?;
        Ok(dict)
    }

    /// Label propagation communities (needs a directed graph, read as
    /// undirected).
    ///
    /// The same graph gives the same communities on every run, but they can
    /// differ from Grafeo's CPU `label_propagation()`.
    ///
    /// Args:
    ///     max_iterations (int): Sweeps at most (default 100; 0 for ten per
    ///         node).
    ///
    /// Returns:
    ///     list[int]: the community of each node.
    #[pyo3(signature = (max_iterations=100))]
    fn label_propagation(&self, py: Python<'_>, max_iterations: u32) -> PyResult<Vec<u64>> {
        py.detach(|| community::label_propagation(&self.inner, max_iterations, None))
            .map_err(runtime_error)
    }
}
