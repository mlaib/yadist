"""One method on one file. Prints a JSON line with the time and the peak memory.

Usage: python methods.py <method> <points.npy> <k> <result prefix>
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

method, path, k, prefix = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
threads = len(os.sched_getaffinity(0))


def done(seconds, rss_bytes=None, **extra):
    if rss_bytes is None:
        # VmHWM starts again at exec; ru_maxrss would include the parent process.
        with open("/proc/self/status") as f:
            rss_bytes = next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmHWM"))
    print(json.dumps({"method": method, "seconds": round(seconds, 3),
                      "peak_rss_mb": round(rss_bytes / 2**20, 1), **extra}))


if method == "exactdist-knn":
    out = subprocess.run(["exactdist", "knn", path, "-k", str(k), "-o", prefix, "--json"],
                         capture_output=True, text=True, check=True).stdout
    summary = json.loads(out)
    done(summary["seconds"], summary["peak_rss_bytes"])
elif method == "exactdist-pdist":
    import exactdist
    x = np.load(path)
    t = time.perf_counter()
    d = exactdist.pdist(x)
    s = time.perf_counter() - t
    np.save(prefix + ".pdist.npy", d)
    done(s)
elif method in ("sklearn-brute", "sklearn-kdtree"):
    from sklearn.neighbors import NearestNeighbors
    x = np.load(path)
    t = time.perf_counter()
    algo = "brute" if method == "sklearn-brute" else "kd_tree"
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm=algo, n_jobs=-1).fit(x)
    dist, idx = nn.kneighbors(x)
    s = time.perf_counter() - t
    np.save(prefix + f".{method}.npy", idx[:, 1:].astype(np.uint32))
    done(s)
elif method == "faiss-flat":
    import faiss
    faiss.omp_set_num_threads(threads)
    x = np.ascontiguousarray(np.load(path), dtype=np.float32)
    t = time.perf_counter()
    index = faiss.IndexFlatL2(x.shape[1])
    index.add(x)
    dist, idx = index.search(x, k + 1)
    s = time.perf_counter() - t
    np.save(prefix + f".{method}.npy", idx[:, 1:].astype(np.uint32))
    done(s)
elif method == "scipy-pdist":
    from scipy.spatial.distance import pdist
    x = np.load(path)
    t = time.perf_counter()
    d = pdist(x)
    s = time.perf_counter() - t
    np.save(prefix + ".scipy.pdist.npy", d)
    done(s)
elif method == "sklearn-pairwise":
    from sklearn.metrics import pairwise_distances
    x = np.load(path)
    t = time.perf_counter()
    d = pairwise_distances(x, n_jobs=1)
    s = time.perf_counter() - t
    iu = np.triu_indices(len(x), 1)
    np.save(prefix + ".sklearn.pdist.npy", d[iu])
    done(s)
else:
    raise SystemExit(f"unknown method {method}")
