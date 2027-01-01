"""Exact pairwise distances and k-nearest neighbors with bounded memory.

Every distance is the result of a plain float64 loop in index order, for
example ``acc += (x[k] - y[k]) ** 2`` for the squared Euclidean distance.
The result does not depend on the CPU, the number of threads or the memory
budget.
"""

import numpy as np

from . import _core

__all__ = ["knn", "pdist", "cdist", "simd_path"]
__version__ = "0.1.1"

_UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def _memory(value):
    """Bytes from a number or from text such as "512M" or "4G" (None = 1 GiB)."""
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError(f"cannot read memory size {value!r}")
    if isinstance(value, str):
        text = value.strip().upper().rstrip("B").rstrip("I")
        if text and text[-1] in _UNITS:
            num, mult = text[:-1].strip(), _UNITS[text[-1]]
        else:
            num, mult = text, 1
        try:
            v = float(num)
        except ValueError as e:
            raise ValueError(f"cannot read memory size {value!r}") from e
        raw = v * mult
    elif isinstance(value, (int, float, np.integer, np.floating)):
        raw = float(value)
    else:
        raise ValueError(f"cannot read memory size {value!r}")
    if not np.isfinite(raw) or raw <= 0.0:
        raise ValueError(f"memory size {value!r} is not positive")
    if not (1.0 <= raw < 1.8e19):
        raise ValueError(f"memory size {value!r} is not between 1 byte and the address space")
    return int(raw)


def _array(x, name):
    """A contiguous, aligned 2-D float32 or float64 array, without a copy if possible."""
    a = np.asarray(x)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (points in rows)")
    dtype = np.dtype(np.float32 if a.dtype == np.float32 else np.float64)
    usable = (
        a.dtype == dtype
        and a.dtype.isnative
        and a.flags.aligned
        and (a.flags.c_contiguous or a.flags.f_contiguous)
    )
    if not usable:
        a = np.ascontiguousarray(a, dtype=dtype)
    return a


def knn(x, k, *, queries=None, metric="euclidean", threads=0, memory=None):
    """Exact k nearest neighbors.

    Parameters
    ----------
    x : array (n, d), float32 or float64
        Reference points, one per row. A ``numpy.memmap`` is accepted and is
        not loaded in memory.
    k : int
        Number of neighbors.
    queries : array (m, d), optional
        Query points. Without it, the queries are the points of ``x`` and a
        point is not its own neighbor. Mixed float32 and float64 inputs are
        read in place without a copy.
    metric : "euclidean", "sqeuclidean" or "cosine"
    threads : int
        Number of threads (0 = all available).
    memory : int or str, optional
        Budget for the working buffers, in bytes or as text ("512M", "4G").
        Default: 1 GiB. The result does not depend on it.

    Returns
    -------
    indices : array (m, k), uint32
        Neighbors ordered by distance, then by index.
    distances : array (m, k), float64
    """
    x = _array(x, "x")
    mem = _memory(memory)
    if queries is None:
        fn = _core.knn_f32 if x.dtype == np.float32 else _core.knn_f64
        return fn(x, int(k), None, metric, int(threads), mem)
    queries = _array(queries, "queries")
    key = (x.dtype == np.float32, queries.dtype == np.float32)
    fn = {
        (True, True): _core.knn_f32,
        (False, False): _core.knn_f64,
        (True, False): _core.knn_f32_f64,
        (False, True): _core.knn_f64_f32,
    }[key]
    return fn(x, int(k), queries, metric, int(threads), mem)


def pdist(x, metric="euclidean", *, threads=0):
    """Exact condensed distance matrix, in the order of ``scipy.spatial.distance.pdist``."""
    x = _array(x, "x")
    fn = _core.pdist_f32 if x.dtype == np.float32 else _core.pdist_f64
    return fn(x, metric, int(threads))


def cdist(a, b, metric="euclidean", *, threads=0):
    """Exact distance matrix between the rows of ``a`` and the rows of ``b``."""
    a = _array(a, "a")
    b = _array(b, "b")
    key = (a.dtype == np.float32, b.dtype == np.float32)
    fn = {
        (True, True): _core.cdist_f32,
        (False, False): _core.cdist_f64,
        (True, False): _core.cdist_f32_f64,
        (False, True): _core.cdist_f64_f32,
    }[key]
    return fn(a, b, metric, int(threads))


def simd_path():
    """Name of the SIMD path in use on this CPU."""
    return _core.simd_path()
