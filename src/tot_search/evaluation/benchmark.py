import sys
from math import ceil
from pathlib import Path

if sys.platform == "win32":
    import psutil
else:
    import resource


def peak_mb():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 1_000_000
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1_000_000 if sys.platform == "darwin" else 1000)


def disk_mb(path):
    path = Path(path)
    files = path.rglob("*") if path.is_dir() else [path]
    return sum(f.stat().st_size for f in files if f.is_file()) / 1_000_000


def percentiles(values):
    values = sorted(values)
    return {f"p{p}": values[ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)}
