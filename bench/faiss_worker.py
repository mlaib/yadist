"""Exact search with FAISS IndexFlatL2. Prints one JSON line.

Usage: python faiss_worker.py <base.npy> <queries.npy or -> <k> <output.npy>

With "-" the queries are the base points and the point itself is removed.
The number of threads is the number of CPUs in the affinity mask, or THREADS where there is no mask.
FAISS_NO_BLAS=1 selects the SIMD path of FAISS in place of the matrix product.
FAISS_QUERY_BS and FAISS_DB_BS set the block sizes of the matrix product.
The script uses numpy and faiss only, so it runs in any environment.
"""
import json
import os
import sys
import time

import numpy as np

import faiss

base, queries, k, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
# Linux: the CPUs of the affinity mask. Elsewhere: THREADS.
threads = int(os.environ.get("THREADS") or len(os.sched_getaffinity(0)))
faiss.omp_set_num_threads(threads)
if os.environ.get("FAISS_NO_BLAS") == "1":
    faiss.cvar.distance_compute_blas_threshold = 2**31 - 1

if os.environ.get("FAISS_QUERY_BS"):
    faiss.cvar.distance_compute_blas_query_bs = int(os.environ["FAISS_QUERY_BS"])
if os.environ.get("FAISS_DB_BS"):
    faiss.cvar.distance_compute_blas_database_bs = int(os.environ["FAISS_DB_BS"])

x = np.ascontiguousarray(np.load(base), dtype=np.float32)
self_join = queries == "-"
q = x if self_join else np.ascontiguousarray(np.load(queries), dtype=np.float32)

t = time.perf_counter()
index = faiss.IndexFlatL2(x.shape[1])
index.add(x)
dist, idx = index.search(q, k + 1 if self_join else k)
seconds = time.perf_counter() - t

if self_join:
    # Remove the point itself. With duplicate points it is not always in column 0.
    own = idx == np.arange(len(idx))[:, None]
    own[~own.any(axis=1), -1] = True
    idx = idx[~own].reshape(len(idx), k)
np.save(out, idx.astype(np.uint32))

if os.path.exists("/proc/self/status"):
    with open("/proc/self/status") as f:
        rss = next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmHWM"))
else:
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
blas = "unknown"
try:
    from threadpoolctl import threadpool_info
    for lib in threadpool_info():
        if lib["user_api"] == "blas" and "faiss" in lib["filepath"]:
            blas = f"{lib['internal_api']} {lib.get('version')} {lib.get('architecture', '')}".strip()
except ImportError:
    pass
print(json.dumps({"seconds": round(seconds, 3), "peak_rss_mb": round(rss / 2**20, 1),
                  "threads": threads, "faiss": faiss.__version__, "blas": blas}))
