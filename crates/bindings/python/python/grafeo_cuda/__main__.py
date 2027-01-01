"""Print whether GPU acceleration works here: `python -m grafeo_cuda`.

Exits with 0 when it does, 1 when it does not.
"""

import sys

from grafeo_cuda import diagnose

KEYS = ("driver_version", "device", "total_memory", "ptx_isa", "ptx_supported", "smoke_test")


def main() -> int:
    report = diagnose()
    for key in KEYS:
        print(f"{key}: {report[key]}")
    print(report["verdict"])
    return 0 if report["smoke_test"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
