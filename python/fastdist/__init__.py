"""Exact pairwise distances and k-nearest neighbors with bounded memory.

Every distance is the result of a plain float64 loop in index order, for
example ``acc += (x[k] - y[k]) ** 2`` for the squared Euclidean distance.
The result does not depend on the CPU, the number of threads or the memory
budget.
"""

import numpy as np

from . import _core

__all__ = ["knn", "pdist", "cdist", "simd_path"]
__version__ = "0.1.0"

_UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def _memory(value):
    """Bytes from an int or from text such as "512M" or "4G" (None = 1 GiB)."""
    if value is None:
        return 0
    if isinstance(value, str):
        text = value.strip().upper().rstrip("B").rstrip("I")
        if text and text[-1] in _UNITS:
            return int(float(text[:-1]) * _UNITS[text[-1]])
        return int(float(text))
    return int(value)


def _array(x, name, dtype=None):
    """A contiguous, aligned 2-D float32 or float64 array, without a copy if possible."""
    a = np.asarray(x)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (points in rows)")
    if dtype is None:
        dtype = np.float32 if a.dtype == np.float32 else np.float64
    dtype = np.dtype(dtype)
    usable = (
        a.dtype == dtype
        and a.dtype.isnative
        and a.flags.aligned
        and (a.flags.c_contiguous or a.flags.f_contiguous)
    )
    if not usable:
        a = np.ascontiguousarray(a, dtype=dtype)
    return a


def _pair(a, b, name_a, name_b):
    """Two arrays of one type: float32 only when both are float32, else float64."""
    a = np.asarray(a)
    b = np.asarray(b)
    both32 = a.dtype == np.float32 and b.dtype == np.float32
    dtype = np.float32 if both32 else np.float64
    return _array(a, name_a, dtype), _array(b, name_b, dtype)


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
        point is not its own neighbor. If ``x`` and ``queries`` do not have
        the same type, both are read as float64.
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
    if queries is None:
        x = _array(x, "x")
    else:
        x, queries = _pair(x, queries, "x", "queries")
    fn = _core.knn_f32 if x.dtype == np.float32 else _core.knn_f64
    return fn(x, int(k), queries, metric, int(threads), _memory(memory))


def pdist(x, metric="euclidean", *, threads=0):
    """Exact condensed distance matrix, in the order of ``scipy.spatial.distance.pdist``."""
    x = _array(x, "x")
    fn = _core.pdist_f32 if x.dtype == np.float32 else _core.pdist_f64
    return fn(x, metric, int(threads))


def cdist(a, b, metric="euclidean", *, threads=0):
    """Exact distance matrix between the rows of ``a`` and the rows of ``b``."""
    a, b = _pair(a, b, "a", "b")
    fn = _core.cdist_f32 if a.dtype == np.float32 else _core.cdist_f64
    return fn(a, b, metric, int(threads))


def simd_path():
    """Name of the SIMD path in use on this CPU."""
    return _core.simd_path()
