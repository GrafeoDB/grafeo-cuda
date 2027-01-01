<picture>
  <source media="(max-width: 556px) and (prefers-color-scheme: dark), (min-width: 768px) and (max-width: 844px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GrafeoDB/grafeo-cuda/main/.github/readme/header-narrow-dark.svg">
  <source media="(max-width: 556px), (min-width: 768px) and (max-width: 844px)" srcset="https://raw.githubusercontent.com/GrafeoDB/grafeo-cuda/main/.github/readme/header-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GrafeoDB/grafeo-cuda/main/.github/readme/header-dark.svg">
  <img alt="grafeo-cuda: Graph algorithms on the GPU: triangle counting, BFS, PageRank and k-truss." src="https://raw.githubusercontent.com/GrafeoDB/grafeo-cuda/main/.github/readme/header-light.svg" width="100%">
</picture>

GPU-accelerated graph algorithms for the [Grafeo](https://github.com/GrafeoDB/grafeo) graph database.

## Overview

Ten graph algorithms on the GPU, from PageRank to Louvain, called from Rust or
Python on data read from Grafeo. Their answers are tested against Grafeo's own
CPU algorithms; see [Algorithms](#algorithms) for what is exact. The project has
its own repository to keep GPU dependencies out of Grafeo.

Grafeo itself does not use the GPU yet: `db.algorithms` and `CALL` run on the
CPU, and grafeo-cuda is called directly. A hook that lets Grafeo do so is
planned for Grafeo 0.6.8.

**Supported hardware**: NVIDIA GPUs with Compute Capability 7.0+ (RTX 20xx and newer).

## Architecture

```
Grafeo (snapshot) -> CSR export -> GPU transfer -> CUDA kernel -> Results
```

A Grafeo snapshot is exported to CSR (Compressed Sparse Row) format,
transferred to GPU memory via cudarc, and processed by CUDA kernels shipped as
PTX, which the NVIDIA driver compiles for the GPU at load time. Results are
transferred back to host memory.

## Quick Start

### Prerequisites

To build: Rust 1.100.0+. No CUDA toolkit is needed.

To run:

- an NVIDIA GPU with Compute Capability 7.0 or newer (RTX 20xx and newer)
- an NVIDIA driver that supports PTX ISA 8.5, which means a driver for CUDA
  12.5 or newer: 555.42.02+ on Linux, 555.85+ on Windows

Only the driver is needed at run time, not the CUDA toolkit.
`grafeo_cuda_algos::PTX_ISA_VERSION` reports the ISA of the embedded kernels.

To change the kernels: the CUDA Toolkit 12.x (`nvcc` on PATH; on Windows also
the MSVC build tools), see [CUDA kernels and PTX](#cuda-kernels-and-ptx).

### Grafeo dependency

grafeo-cuda 0.6.5 works with Grafeo 0.6.5. Grafeo comes from crates.io. The
workspace depends on the implementation crates `grafeo-engine`, `grafeo-core`
and `grafeo-adapters`, pinned to an exact version (`=0.6.5`) because
their API may change in any Grafeo release. The stable `grafeo` crate does not
yet re-export everything this workspace needs (`Direction`, used to walk edges
through `GraphStore`, and the CPU reference algorithms used by the tests). Bump
all pins together.

To build against a local Grafeo checkout instead, uncomment the
`[patch.crates-io]` section at the end of `Cargo.toml`. The patch only applies
when the checkout has the same version as the pins.

### Build

```bash
cargo build --release
```

The build embeds the PTX committed in `crates/grafeo-cuda-algos/kernels/ptx/`,
so every build, wheel and published crate carries the same kernels whatever
toolkit the build machine has. cudarc is built for a fixed CUDA version (12.6)
and loads the driver at run time. Leave `CUDARC_CUDA_VERSION` unset: a
different value makes cudarc fail to compile.

### CUDA kernels and PTX

The kernel sources are `crates/grafeo-cuda-algos/kernels/*.cu`. Next to them,
`kernels/ptx/` holds the PTX generated from them (target `sm_70`, which the
driver JIT-compiles for every newer GPU) and `manifest.toml`, which records the
SHA-256 of each source and PTX file, the nvcc version and the PTX ISA version.

- Every build checks the manifest and stops if a `.cu` file changed since its
  PTX was generated, or if a PTX file was edited by hand. CI runs the same
  check with `cargo xtask check-ptx`, which needs no toolkit.
- After changing a kernel, run `cargo xtask regenerate-ptx` (needs `nvcc`) and
  commit `kernels/ptx/` together with the `.cu` change.
- To try a kernel change without regenerating, build with
  `GRAFEO_CUDA_BUILD_PTX=1`: the kernels are then compiled with `nvcc` into the
  build directory for that build only. The source tree is never written by the
  build.

The committed PTX was generated with nvcc 12.6, which emits PTX ISA 8.5; that
sets the driver requirement above. Regenerating with a newer toolkit can raise
it, so check the `ptx_isa` line of the manifest before committing.

### Tests

```bash
cargo test --workspace                          # CPU tests; GPU tests are ignored
cargo test --workspace -- --include-ignored     # everything, needs a CUDA device
```

Tests that need a GPU are marked `#[ignore = "needs a CUDA device"]`. The GPU
correctness tests compare each algorithm with Grafeo's CPU implementation on the
same graph.

CI has no GPU and skips them. Before a release, run them on a machine with a CUDA
device, then again on PTX regenerated with `nvcc` 12.x (`nvcc` 13 cannot build for
`sm_70`):

```bash
cargo test --workspace -- --include-ignored
cargo xtask regenerate-ptx
cargo test --workspace -- --include-ignored
```

### Usage (Python)

```bash
uv add grafeo-cuda      # or: pip install grafeo-cuda
python -m grafeo_cuda   # says whether GPU acceleration works here, and why not
```

Read the graph with two queries, run the algorithm, and map the answers back to
Grafeo's node ids:

```python
import grafeo
from grafeo_cuda import GpuDevice, GpuGraph

db = grafeo.GrafeoDB("graph.grafeo")

ids = [row["id"] for row in db.execute("MATCH (n) RETURN id(n) AS id ORDER BY id")]
index = {node: i for i, node in enumerate(ids)}
edges = list(db.execute("MATCH (a)-[e]->(b) RETURN id(a) AS source, id(b) AS target"))

graph = GpuGraph.from_edges(
    [index[row["source"]] for row in edges],
    [index[row["target"]] for row in edges],
    len(ids),
    GpuDevice(0),
    directed=True,
)
ranks = dict(zip(ids, graph.pagerank()["ranks"]))
```

`directed=True` keeps every edge, as Grafeo's directed algorithms read the graph.
Without it, the graph is the simple undirected one: duplicates and self-loops are
dropped. The [table](#algorithms) says which one an algorithm needs.
`GpuGraph.from_csr` takes ready CSR arrays.

### Usage (Rust)

```rust
use grafeo_cuda_algos::{community, pagerank};
use grafeo_cuda_core::{GpuDevice, GpuGraph, export_directed_multigraph};
use grafeo_engine::GrafeoDB;

let db = GrafeoDB::new_in_memory();
db.import_tsv("graph.tsv", "E", true)?;
let snapshot = db.snapshot()?;

let csr = export_directed_multigraph(snapshot.store(), snapshot.view())?;
let gpu = GpuGraph::from_csr_arrays(csr, &GpuDevice::new(0)?)?;

let ranks = pagerank::pagerank(&gpu, 0.85, 100, 1e-6, None)?.ranks;
let communities = community::louvain(&gpu, 1.0, None)?.communities;

// Results are indexed by CSR position: index i is node_ids[i].
let node_ids = snapshot.store().node_ids(snapshot.view())?;
```

The last argument is a deadline (`Option<Instant>`). `export_simple_undirected`,
or `GpuGraph::from_grafeo(&db, &device)` in one step, builds the undirected graph.

The `grafeo-cuda` crate has `GpuAccelerator`, which keeps graphs on the GPU within
a memory budget and runs the algorithms by Grafeo's names and arguments.

### Benchmark Binaries

```bash
# Triangle counting
cargo run --release --bin gpu-triangles -- --dataset graph.tsv --save

# PageRank
cargo run --release --bin gpu-pagerank -- --dataset graph.tsv --save

# BFS
cargo run --release --bin gpu-bfs -- --dataset graph.tsv --save

# K-Truss decomposition
cargo run --release --bin gpu-ktruss -- --dataset graph.tsv --k 4 --save
```

### Accelerator benchmark

`grafeo-cuda-bench` loads each dataset into an in-memory Grafeo database and
compares the accelerator with Grafeo's CPU algorithms. Betweenness takes time
quadratic in the nodes, so it runs only with `--algorithm betweenness`:

```bash
cargo run --release -p grafeo-cuda-bench -- --dataset graph.tsv --budget-gb 16 --runs 3
```

- **cold** is what a first call costs: building the graph from the snapshot,
  uploading it, and the first run.
- **warm** is the best later run on the graph already on the GPU, which is
  what repeated calls on unchanged data cost.

Each result (CPU time, cold and warm GPU time, speedups, and whether the GPU
result equals the CPU's, or both modularities for communities) goes to `results/raw/accel_<algorithm>_<dataset>.json`.
`--budget-gb 16` caps the GPU memory budget to stand for a 16 GB card on a
larger one; `--cpu-runs 0` skips the CPU for graphs where it would take too long.

Measured on 22 December 2026 with one CPU run and the best of three repeated GPU
runs, on an RTX 4090 and Windows, against Grafeo 0.6.4 on the same machine. The
random graph has 100,000 nodes and 1 million edges; the skewed one is a
Graph500-style graph with 174,000 nodes and 4.2 million edges, where one node has
about 60,000 of them.

| Algorithm | Random: CPU | first | repeated | Skewed: CPU | first | repeated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PageRank | 84.7 ms | 94.1 ms | 0.7 ms | 227 ms | 381 ms | 103 ms |
| Triangle count | 514 ms | 432 ms | 1.9 ms | 2.8 s | 666 ms | 76.3 ms |
| Truss decomposition | 869 ms | 134 ms | 6.3 ms | 44.9 s | 2.0 s | 1.3 s |
| Clustering coefficients | 185 ms | 129 ms | 0.6 ms | 5.0 s | 494 ms | 64.4 ms |
| Core numbers | 124 ms | 143 ms | 3.1 ms | 340 ms | 505 ms | 85.9 ms |
| Connected components | 69.5 ms | 143 ms | 1.1 ms | 186 ms | 416 ms | 2.6 ms |
| Louvain | 6.4 s | 1.3 s | 1.1 s | 1.3 s | 2.0 s | 1.7 s |
| Label propagation | 459 ms | 111 ms | 24.1 ms | 1.5 s | 453 ms | 168 ms |

Betweenness on a random graph of 10,000 nodes and 100,000 edges takes 33.1 s
on the CPU, 414 ms on the first GPU call and 186 ms on a repeated one.

- A single call is not always faster: most of it is building and uploading the
  graph. The GPU pays off on repeated calls and on the heavy algorithms.
- Every result that must equal the CPU's does. Louvain scored a modularity of
  0.166 against the CPU's 0.158 on the random graph, and 0.073 against 0.078 on
  the skewed one, where the CPU was also faster.

## Crate Structure

| Crate | Purpose |
| ----- | ------- |
| `grafeo-cuda-core` | GPU device management, graph shapes, CSR export, the graph registry |
| `grafeo-cuda-algos` | Algorithm implementations, CUDA kernels with their PTX, benchmark binaries |
| `grafeo-cuda` | `GpuAccelerator`: graphs kept on the GPU, algorithms by Grafeo's names |
| `grafeo-cuda-python` | Python bindings via PyO3 (published to PyPI) |
| `grafeo-cuda-bench` | Accelerator benchmark against Grafeo's CPU (not published) |
| `xtask` | Repository tasks: `cargo xtask check-ptx`, `cargo xtask regenerate-ptx` (not published) |

## Algorithms

| Algorithm | Python (`GpuGraph`) | Graph | Compared with Grafeo's CPU |
| --------- | ------------------- | ----- | -------------------------- |
| PageRank | `pagerank()` | either | within 1e-12 |
| Triangle count | `triangle_count()` | undirected | equal |
| Clustering coefficients | `clustering_coefficient()` | undirected | equal, to the last bit |
| K-truss | `truss_decomposition()`, `k_truss(k)` | undirected | equal |
| K-core | `core_numbers()` | undirected | equal |
| Connected components | `connected_components()` | undirected | equal, same numbers |
| BFS distances | `bfs(source)` | either | equal |
| Betweenness centrality | `betweenness_centrality()` | directed | within 1e-9 |
| Louvain | `louvain()` | directed | can differ |
| Label propagation | `label_propagation()` | directed | can differ |

Every algorithm gives the same answer on every run, to the last bit.

**Communities can differ.** The CPU moves one node at a time; the GPU moves many
that are not neighbours at once. Both follow the same rules, but the order leads
to other communities. Up to 4,096 edges Louvain gives the CPU's own
communities; beyond that its modularity can be a little higher or lower.
`GpuAccelerator::supports` reports both as `OptIn`.

Kernel sources are in `crates/grafeo-cuda-algos/kernels/`.

## License

Apache-2.0
