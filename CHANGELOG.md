# Changelog

All notable changes to this project are documented in this file.

## [0.6.6] - Unreleased

Accelerator release: grafeo-cuda becomes the GPU accelerator behind Grafeo 0.6.6's `pagerank`, `total_triangles` and `ktruss`, with graphs kept on the GPU between calls and results equal to Grafeo's CPU algorithms; its version now follows Grafeo's. Rust code must be updated: `pagerank`, `triangle_count` and `k_truss` take a deadline, PageRank ranks are `f64`, CSR arrays and `GpuGraph::from_csr_slices` take a graph shape, `export_to_csr` is gone, and Grafeo crates need the `grafeo` feature. In Python, `GpuGraph.from_csr` without `directed=True` refuses self-loops and duplicate entries, and PageRank results change in the last digits (double precision, Grafeo's convergence rule).

### Added

- **The `grafeo-cuda` crate and `GpuAccelerator`**: one accelerator per device per process (`GpuAccelerator::shared`), shared by every database, keeps graphs on the GPU and runs `pagerank`, `total_triangles` and `ktruss` on them by Grafeo's names and arguments (`GpuAccelerator::run`). `GpuAccelerator::supports` says, without a GPU, whether a call runs there and why not, and `device_info` reports the device, the budget and the graphs held.
- **`python -m grafeo_cuda` says whether the GPU path works**: it prints the driver version, the device and its memory, whether the driver supports the embedded PTX ISA, and a smoke test on K4, then a one-line verdict; it exits with 0 when GPU acceleration is available and 1 when not. `grafeo_cuda.diagnose()` returns the same report as a dict.
- **Python `GpuGraph.from_csr(..., directed=False)` and `GpuGraph.truss_decomposition()`**: `directed=True` loads a directed multigraph for PageRank; `truss_decomposition()` returns every edge's truss number and the largest. PageRank ranks are double precision.
- **`grafeo-cuda-bench` measures cold and warm runs against Grafeo's CPU**: per dataset and algorithm it writes the CPU time, the cold GPU time (graph build, upload, first run), the warm GPU time and whether the results agree, with `--budget-gb` to stand for a smaller card. On a random graph of 1M edges on an RTX 4090, warm runs are 53x (directed PageRank) to 134x (undirected PageRank) faster than the CPU, cold runs 0.9x to 8x.
- **Truss decomposition on the GPU**: `k_truss::truss_decomposition` gives every edge's truss number and the largest one, equal to Grafeo's CPU `ktruss_decomposition` (an edge in no triangle gets 2).
- **`transpose` and `required_bytes`**: the reverse of a CSR (stable, duplicates kept) and the device bytes a graph of a given shape takes.
- **Graphs stay on the GPU between calls**: `GraphRegistry` keeps uploaded graphs under `GraphHandle`s that are never reused, within a memory budget (by default half of the device's memory) that also covers each run's working memory (`reserve_for_run`), and evicts the least recently used graph to make room. A graph that, with its working memory, exceeds the budget is refused with `CudaError::OutOfMemory`; a load or run that only other uploads stand in the way of waits for them, so whether a graph fits depends only on its size and the budget.
- **A run queued behind another one keeps its deadline**: `GpuAccelerator::run` waits for the device at most until the call's deadline, then fails with `CudaError::DeadlineExceeded`.
- **Directed GPU graphs carry their in-edges**: `GpuGraph.shape` and `GpuGraph.reverse` (a `ReverseCsr`, uploaded for directed graphs), and `GpuGraph::device_bytes`.
- **Exporters for each graph shape**: `export_directed_multigraph` (parallel edges and self-loops kept, as Grafeo's directed PageRank reads the graph) and `export_simple_undirected` (as its undirected algorithms read it).

### Changed

- **PageRank matches Grafeo's CPU PageRank**: `pagerank` computes in `f64` (ranks are `Vec<f64>`, `damping` and `tolerance` are `f64`), stops when no rank changed by `tolerance` or more (was an L1 norm), and reads a directed graph as the directed multigraph (parallel edges counted, self-loops kept) and a symmetric graph as the simple undirected one. Ranks agree with the CPU's within `1e-12` on the test graphs.
- **PageRank is bitwise repeatable and takes a deadline**: every reduction runs in a fixed order without floating point atomics, so a graph gives the same bits on every run; `pagerank` takes `deadline: Option<Instant>` and stops between iterations with `CudaError::DeadlineExceeded` once it passes.
- **Triangle counting and k-truss check the graph shape and take a deadline**: `triangle_count(graph, deadline)` and `k_truss(graph, k, deadline)` refuse a directed graph with `CudaError::WrongShape`; `KTrussResult.edges` is sorted with `u < v`.
- **CSR arrays carry a graph shape**: `CsrArrays.shape` is `GraphShape::Directed` (sorted lists, parallel edges and self-loops kept) or `GraphShape::Symmetric` (strictly increasing lists, no self-loops), and `validate_csr` and `GpuGraph::from_csr_slices` take the shape. Symmetric graphs no longer hold self-loops, matching Grafeo's undirected CPU algorithms; Python's `GpuGraph.from_csr` builds a symmetric graph unless `directed=True`, so it now refuses self-loops and duplicate entries there.- **Grafeo crates are optional**: `grafeo-cuda-core` needs them only with its `grafeo` feature (the exporters and `GpuGraph::from_grafeo`); `grafeo-cuda-algos` turns it on by default for the benchmark harness and binaries, and builds without any Grafeo crate under `default-features = false`.
- **`from_edge_pairs(.., false)` keeps parallel edges**: the directed result is the multigraph, the same shape as `export_directed_multigraph`.
- **`CudaError` is `#[non_exhaustive]`**: it gains `DeadlineExceeded`, `WrongShape`, `UnknownHandle`, `Unsupported` and `DeviceOutOfMemory`; `OutOfMemory` now means a graph (with a run's working memory) exceeds the GPU memory budget.

### Removed

- **`export_to_csr`**: use `export_directed_multigraph` for directed algorithms and `export_simple_undirected` for undirected ones (it was `export_to_csr(.., true)`, without the self-loops).

### Fixed

- **Freeing a GPU graph on another thread no longer breaks later calls**: a graph dropped on a thread where the device's context was not current (an upload thread, a Python finalizer) made cudarc record a failed free and return `CUDA_ERROR_INVALID_CONTEXT` from the next unrelated call; uploads and frees now make the context current first.

## [0.3.0] - Unreleased

Toolchain release: grafeo-cuda follows grafeo 0.6.3 and needs Rust 1.100 or newer to build; stay on 0.2.0 for grafeo 0.6.2 or an older Rust. From the next release on, grafeo-cuda carries grafeo's version number and ships with it.

### Changed

- **Rust 1.100 is the minimum** (was 1.99): `rust-version = "1.100.0"` and the MSRV job in CI, the same as grafeo 0.6.3.

### Dependencies

- **grafeo 0.6.3** (requires `=0.6.3`): `grafeo-engine`, `grafeo-adapters`, `grafeo-core` and `grafeo-common` move from `=0.6.2` together.

## [0.2.0] - 2026-11-14

### Added

- `validate_csr` and `CsrArrays::validate` check the CSR invariants the kernels rely on.
- `CudaError::InvalidCsr`, returned by `GpuGraph::from_csr_slices` and
  `GpuGraph::from_csr_arrays` for malformed input.
- Tests for the CSR bridge that need no GPU: empty graphs, isolated nodes,
  self-loops, parallel edges, edge direction, deleted nodes and edges, the
  edge-pair builders, the TSV parser and CSR validation, plus property tests
  against a reference model.
- GPU tests that compare every algorithm with Grafeo's CPU implementation on a
  catalog of small graphs, on graphs with self-loops, parallel edges and deleted
  nodes, and on random graphs. They are marked
  `#[ignore = "needs a CUDA device"]`; run them with
  `cargo test --workspace -- --include-ignored`.
- Committed PTX for every kernel in `crates/grafeo-cuda-algos/kernels/ptx/`
  (target `sm_70`, PTX ISA 8.5, generated with nvcc 12.6), with a
  `manifest.toml` recording the SHA-256 of each `.cu` and `.ptx` file, the
  nvcc version and the ISA version.
- `cargo xtask check-ptx` (no toolkit needed) and `cargo xtask regenerate-ptx`
  (needs nvcc) to check and rebuild the committed PTX.
- `GRAFEO_CUDA_BUILD_PTX=1` compiles the kernels with nvcc into the build
  directory for one build, to try kernel changes before regenerating.
- `grafeo_cuda_algos::PTX_ISA_VERSION`, the PTX ISA of the embedded kernels.
  Kernel load errors name it.

### Changed

- **grafeo 0.6.2**: the engine crates are pinned to `=0.6.2`. grafeo 0.6 removed
  the standalone `LpgStore` and made store reads take a `ReadView`, so `export_to_csr` now takes
  `(store, view, symmetric)` and returns `Result` (take both from `GrafeoDB::snapshot()`), and
  `GpuGraph::from_grafeo` reads through `snapshot()` instead of the removed `graph_store()`. Tests
  build graphs on an in-memory `GrafeoDB` (direct `create_node`/`batch_create_edges`, GQL for deletes).
  Other dependencies updated to their latest semver-compatible versions.
- Requires Grafeo 0.6. Grafeo comes from crates.io instead of a
  sibling `../grafeo` checkout. `grafeo-engine`, `grafeo-core` and
  `grafeo-adapters` are pinned to `=0.6.2`: they are implementation
  crates whose API may change in any Grafeo release, and the stable `grafeo`
  crate does not yet re-export the items this workspace uses (`Direction` and
  the CPU algorithms). `Cargo.toml` has a commented `[patch.crates-io]` section
  for building against a local Grafeo checkout.
- The minimum supported Rust version is 1.99.0 (was 1.91.1), as for Grafeo 0.6.
- Removed unused dependencies: `grafeo-engine` in the Python binding.
  `grafeo-core` is now a dev-dependency of `grafeo-cuda-algos`.
- The Python binding uses pyo3 0.30 (was 0.27), matching Grafeo. It no longer
  enables pyo3's deprecated `extension-module` feature: maturin 1.9.4 and newer
  (`pyproject.toml` requires 1.15.0) sets `PYO3_BUILD_EXTENSION_MODULE` itself.
- The Python binding is abi3 (pyo3 `abi3-py312`), as in Grafeo: each platform
  gets one wheel, tagged `cp312-abi3`, for CPython 3.12 and later (the Windows
  wheel used to cover Python 3.12 only). Tested on Python 3.15; CI builds the
  wheel and imports it on Python 3.12 to 3.15, and the classifiers list 3.12
  to 3.15.
- Dependency updates: cudarc 0.19.10, sha2 0.11 (PTX manifest hashing, same
  hashes), proptest 1.12, and the GitHub Actions used by the workflows
  (`actions/checkout` v7, `actions/setup-python` v7, `actions/upload-artifact`
  v7, `actions/download-artifact` v8, `softprops/action-gh-release` v3).
- The GPU correctness tests compare with Grafeo's CPU algorithms on graphs with
  self-loops and with nodes deleted without their edges, without the
  workarounds 0.5.x needed: Grafeo 0.6 leaves self-loops out of k-truss and its
  traversals skip deleted nodes.
- `export_to_csr` documents its index contract: CSR index `i` is
  `store.node_ids()[i]`.
- The CUDA kernels moved from `kernels/` at the repository root into
  `crates/grafeo-cuda-algos/kernels/`, so they ship with the crate.
- Building no longer needs the CUDA toolkit: the build embeds the committed PTX
  and fails with instructions if it does not match the `.cu` sources. It never
  writes into the source tree. At run time only the NVIDIA driver is needed,
  and it must support PTX ISA 8.5 (a CUDA 12.5 or newer driver: 555.42.02+ on
  Linux, 555.85+ on Windows).
- cudarc is built for a fixed CUDA version (`cuda-12060`) instead of asking nvcc,
  so builds do not depend on the build machine. `CUDARC_CUDA_VERSION` is no
  longer needed; setting it to another version makes cudarc fail to compile.
- CI runs on hosted runners without a GPU: formatting, the committed PTX check,
  Clippy for all targets, the CPU tests on Linux and Windows, packaging of the
  crates.io crates, and a check with the minimum supported Rust version
  (1.99.0). The self-hosted GPU runner runs the GPU tests against the committed
  PTX, then regenerates it with its own nvcc and runs them again.
- The release workflow publishes with `cargo publish --workspace`, which
  verifies each crate from its packaged files, instead of
  `--no-verify` and ignoring errors. The Python binding is `publish = false`
  (it is released through PyPI).
- The PyPI workflow checks the committed PTX before building, instead of
  needing nvcc on the runners.

### Removed

- The placeholder PTX that the build wrote when nvcc was missing. Builds without
  nvcc now embed the committed PTX.

### Fixed

- BFS wrote past the end of its one-entry initial frontier buffer from the
  second level on, overwriting device memory and returning wrong distances on
  graphs with wide levels.
- PageRank dropped the rank held by dangling nodes (nodes without outgoing
  edges, such as isolated nodes), so ranks did not sum to 1 and differed from
  Grafeo's CPU PageRank.
- `GpuGraph::from_grafeo` panicked for databases created with
  `GrafeoDB::with_store` or `GrafeoDB::with_read_store`.
- Triangle counting, PageRank and k-truss failed with
  `CUDA_ERROR_INVALID_VALUE` on graphs without nodes or edges. They now return
  empty results.
- Loaded kernels were cached once per process instead of once per CUDA context,
  so a second GPU reused function handles that belong to the first.
- A PTX module that failed to load panicked instead of returning an error.
- The warp-per-edge triangle counting launches computed `edges * 32` without an
  overflow check. Graphs with more than 134,217,727 forward (or oriented) edges
  now get an error instead of a wrong count.
- Malformed CSR passed to `GpuGraph::from_csr_slices` (also reachable from
  Python through `GpuGraph.from_csr`) made the kernels read outside their
  buffers.
- CI had failed since April 2026 because it checked out Grafeo outside the
  workspace. The PyPI and release workflows had the same problem.
- `grafeo-cuda-algos` could not be built from its crates.io package or from the
  Python sdist, because its kernels and their PTX lived outside the crate
  directory. Wheels built without nvcc carried placeholder kernels.
- The build script wrote compiled PTX into the source tree, so builds with and
  without nvcc overwrote each other's kernels.

[0.2.0]: https://github.com/GrafeoDB/grafeo-cuda/compare/v0.1.0...v0.2.0

---

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
