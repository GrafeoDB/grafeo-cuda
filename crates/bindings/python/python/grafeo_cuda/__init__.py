"""GPU acceleration for the Grafeo graph database.

`diagnose()` reports whether the GPU path works on this machine; run
`python -m grafeo_cuda` to print it.
"""

from grafeo_cuda._native import GpuDevice, GpuGraph, __version__, diagnose

__all__ = ["GpuDevice", "GpuGraph", "__version__", "diagnose"]
