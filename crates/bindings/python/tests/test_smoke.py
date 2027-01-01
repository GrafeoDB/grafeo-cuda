"""Smoke tests for the grafeo_cuda package. GPU tests skip without a CUDA device."""

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import grafeo_cuda

K4_OFFSETS = [0, 3, 6, 9, 12]
K4_TARGETS = [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2]


def has_gpu() -> bool:
    return grafeo_cuda.diagnose()["device"] is not None


def test_diagnose_keys():
    report = grafeo_cuda.diagnose()
    assert set(report) == {
        "driver_version",
        "device",
        "total_memory",
        "ptx_isa",
        "ptx_supported",
        "smoke_test",
        "verdict",
    }
    assert report["ptx_isa"] == "8.5"
    assert isinstance(report["verdict"], str) and report["verdict"]


def test_version_is_exposed():
    assert isinstance(grafeo_cuda.__version__, str)


def test_module_entry_point_prints_a_verdict():
    result = subprocess.run(
        [sys.executable, "-m", "grafeo_cuda"], capture_output=True, text=True
    )
    assert result.returncode in (0, 1)
    assert grafeo_cuda.diagnose()["verdict"] in result.stdout
    assert (result.returncode == 0) == has_gpu()


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_gpu_path_works():
    report = grafeo_cuda.diagnose()
    assert report["smoke_test"] == "passed"
    assert report["verdict"].startswith("GPU acceleration available on ")


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_diagnose_says_why_there_is_no_device():
    """With a driver but no usable device, the verdict has the driver's reason."""
    result = subprocess.run(
        [sys.executable, "-m", "grafeo_cuda"],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
    )
    assert result.returncode == 1
    assert "CUDA_ERROR_NO_DEVICE" in result.stdout


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_from_csr_refuses_a_one_way_graph():
    device = grafeo_cuda.GpuDevice(0)
    with pytest.raises(RuntimeError, match="node 0 lists node 1, but node 1 does not"):
        grafeo_cuda.GpuGraph.from_csr([0, 1, 1], [1], device)
    assert grafeo_cuda.GpuGraph.from_csr([0, 1, 1], [1], device, directed=True).directed


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_pagerank_returns_f64_and_truss_decomposition():
    g = grafeo_cuda.GpuGraph.from_csr(K4_OFFSETS, K4_TARGETS, grafeo_cuda.GpuDevice(0))
    ranks = g.pagerank()["ranks"]
    assert all(abs(r - 0.25) < 1e-12 for r in ranks)
    truss = g.truss_decomposition()
    assert truss["max_truss"] == 4
    assert len(truss["edges"]) == 6
    assert all(t == 4 for (_, _, t) in truss["edges"])


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_directed_graph():
    # 0 -> 1 twice, 1 -> 2
    g = grafeo_cuda.GpuGraph.from_csr(
        [0, 2, 3, 3], [1, 1, 2], grafeo_cuda.GpuDevice(0), directed=True
    )
    ranks = g.pagerank()["ranks"]
    assert abs(sum(ranks) - 1.0) < 1e-12
    with pytest.raises(RuntimeError, match="symmetric"):
        g.triangle_count()


# Two triangles (0, 1, 2) and (3, 4, 5) joined by the edge 2 to 3; node 6 is alone.
SOURCES = [0, 1, 2, 3, 4, 5, 2]
TARGETS = [1, 2, 0, 4, 5, 3, 3]


def two_triangles(directed: bool) -> grafeo_cuda.GpuGraph:
    sources, targets = SOURCES, TARGETS
    if directed:
        # Both directions, as an undirected graph is stored
        sources, targets = SOURCES + TARGETS, TARGETS + SOURCES
    device = grafeo_cuda.GpuDevice(0)
    return grafeo_cuda.GpuGraph.from_edges(sources, targets, 7, device, directed=directed)


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_from_edges_builds_either_shape():
    device = grafeo_cuda.GpuDevice(0)
    # A duplicate, its reverse and a self-loop: one undirected edge, four directed ones
    edges = ([1, 1, 0, 1], [0, 0, 1, 1])
    undirected = grafeo_cuda.GpuGraph.from_edges(*edges, 3, device)
    assert (undirected.directed, undirected.num_nodes, undirected.num_edges) == (False, 3, 2)
    directed = grafeo_cuda.GpuGraph.from_edges(*edges, 3, device, directed=True)
    assert (directed.directed, directed.num_nodes, directed.num_edges) == (True, 3, 4)


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_from_edges_refuses_bad_input():
    device = grafeo_cuda.GpuDevice(0)
    with pytest.raises(ValueError, match="node 3"):
        grafeo_cuda.GpuGraph.from_edges([0], [3], 3, device)
    with pytest.raises(ValueError, match="same length"):
        grafeo_cuda.GpuGraph.from_edges([0, 1], [1], 3, device)


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_algorithms_on_the_undirected_graph():
    g = two_triangles(directed=False)
    clustering = g.clustering_coefficient()
    assert clustering["triangle_counts"] == [1, 1, 1, 1, 1, 1, 0]
    assert clustering["coefficients"] == [1.0, 1.0, 1 / 3, 1 / 3, 1.0, 1.0, 0.0]
    assert clustering["total_triangles"] == 2
    assert clustering["global_coefficient"] == pytest.approx(14 / 21)
    assert g.core_numbers() == {"core_numbers": [2, 2, 2, 2, 2, 2, 0], "max_core": 2}
    assert g.connected_components() == {"components": [0, 0, 0, 0, 0, 0, 1], "count": 2}


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_algorithms_on_the_directed_graph():
    g = two_triangles(directed=True)
    # Nodes 2 and 3 lie on the paths between the triangles: 2 * (2 * 3) each
    assert g.betweenness_centrality(normalized=False) == [0, 0, 12, 12, 0, 0, 0]
    assert g.betweenness_centrality()[2] == pytest.approx(12 * 2 / 30)
    louvain = g.louvain()
    assert louvain["communities"] == [0, 0, 0, 1, 1, 1, 2]
    assert louvain["count"] == 3
    assert louvain["modularity"] == pytest.approx(5 / 14)
    assert g.label_propagation() == [0, 0, 0, 1, 1, 1, 2]


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_the_wrong_shape_is_named():
    with pytest.raises(RuntimeError, match="louvain needs a directed"):
        two_triangles(directed=False).louvain()


def ticks_during(call) -> int:
    """How often this thread ran while another one was inside `call`."""
    span, ticks = [], []

    def timed():
        span.append(time.perf_counter())
        call()
        span.append(time.perf_counter())

    worker = threading.Thread(target=timed)
    worker.start()
    while worker.is_alive():
        ticks.append(time.perf_counter())
        time.sleep(0.001)
    worker.join()
    print(f"{(span[1] - span[0]) * 1000:.1f} ms")
    return sum(span[0] < tick < span[1] for tick in ticks)


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
@pytest.mark.parametrize("call", ["betweenness", "from_csr", "diagnose"])
def test_other_threads_run_during_a_gpu_call(call):
    """The GIL is released: with it held, the other thread ticks at most twice."""
    device = grafeo_cuda.GpuDevice(0)
    nodes = 4_000_000 if call == "from_csr" else 3
    offsets = list(range(0, 2 * nodes + 1, 2))
    targets = [v for i in range(nodes) for v in sorted(((i - 1) % nodes, (i + 1) % nodes))]
    ring = grafeo_cuda.GpuGraph.from_edges(
        list(range(3000)), [(i + 1) % 3000 for i in range(3000)], 3000, device, directed=True
    )
    calls = {
        "betweenness": ring.betweenness_centrality,
        "from_csr": lambda: grafeo_cuda.GpuGraph.from_csr(offsets, targets, device),
        "diagnose": grafeo_cuda.diagnose,
    }
    ticks = ticks_during(calls[call])
    print(f"{call}: {ticks} ticks")
    assert ticks > 4


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_calls_from_several_threads_agree():
    g = two_triangles(directed=True)
    expected = g.betweenness_centrality()
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: g.betweenness_centrality(), range(16)))
    assert all(result == expected for result in results)


@pytest.mark.skipif(not has_gpu(), reason="no CUDA device")
def test_a_grafeo_graph_gives_the_cpu_answer():
    """The README's example: read a graph with two queries, run it on the GPU."""
    grafeo = pytest.importorskip("grafeo")
    db = grafeo.GrafeoDB()
    for a, b in [("Alix", "Gus"), ("Gus", "Vincent"), ("Vincent", "Alix"), ("Mia", "Alix")]:
        for name in (a, b):
            db.execute(f"MERGE (:Person {{name: '{name}'}})")
        db.execute(
            f"MATCH (a:Person {{name: '{a}'}}), (b:Person {{name: '{b}'}}) INSERT (a)-[:KNOWS]->(b)"
        )

    ids = [row["id"] for row in db.execute("MATCH (n) RETURN id(n) AS id ORDER BY id")]
    index = {node: i for i, node in enumerate(ids)}
    edges = list(db.execute("MATCH (a)-[e]->(b) RETURN id(a) AS source, id(b) AS target"))
    graph = grafeo_cuda.GpuGraph.from_edges(
        [index[row["source"]] for row in edges],
        [index[row["target"]] for row in edges],
        len(ids),
        grafeo_cuda.GpuDevice(0),
        directed=True,
    )
    ranks = dict(zip(ids, graph.pagerank()["ranks"]))

    assert (len(ids), len(edges)) == (4, 4)
    assert ranks == pytest.approx(db.algorithms.pagerank(), rel=1e-9)
