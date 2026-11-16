"""Smoke tests for the grafeo_cuda package. GPU tests skip without a CUDA device."""

import subprocess
import sys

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
