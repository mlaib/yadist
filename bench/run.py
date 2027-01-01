"""Benchmark of exactdist against common libraries.

Usage: python bench/run.py <label>

Run it inside the limits to test, for example 2 cores and 4 GB:
    systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 \
        taskset -c 4,5 python/.venv/bin/python bench/run.py small
Each method runs in its own process. The results go to bench/results/<label>.json.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
K = 10

# name, n, d, dtype, offset, methods
KNN_CASES = [
    ("20k x 32", 20_000, 32, np.float32, 0.0, ["exactdist-knn", "faiss-flat", "sklearn-brute"]),
    ("100k x 8", 100_000, 8, np.float32, 0.0, ["exactdist-knn", "faiss-flat", "sklearn-brute", "sklearn-kdtree"]),
    ("100k x 128", 100_000, 128, np.float32, 0.0, ["exactdist-knn", "faiss-flat", "sklearn-brute"]),
    # The points are far from the origin: the norms are large, the distances small.
    ("20k x 32, offset 1000", 20_000, 32, np.float32, 1000.0, ["exactdist-knn", "faiss-flat", "sklearn-brute"]),
]
PDIST_CASES = [
    ("8k x 64", 8_000, 64, np.float64, 0.0, ["exactdist-pdist", "scipy-pdist", "sklearn-pairwise"]),
    ("8k x 64, offset 1000", 8_000, 64, np.float64, 1000.0, ["exactdist-pdist", "scipy-pdist", "sklearn-pairwise"]),
]


def make(n, d, dtype, offset, seed):
    path = os.path.join(DATA, f"x_{n}_{d}_{np.dtype(dtype).name}_{int(offset)}.npy")
    if not os.path.exists(path):
        rng = np.random.default_rng(seed)
        np.save(path, (offset + rng.standard_normal((n, d))).astype(dtype))
    return path


def run(method, path, prefix):
    cmd = [sys.executable, os.path.join(HERE, "methods.py"), method, path, str(K), prefix]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"method": method, "error": (p.stderr.strip().splitlines() or ["failed"])[-1][:200]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    report = {"label": label, "threads": len(os.sched_getaffinity(0)), "k": K, "knn": [], "pdist": []}

    for seed, (name, n, d, dtype, offset, methods) in enumerate(KNN_CASES):
        path = make(n, d, dtype, offset, seed)
        prefix = os.path.join(DATA, "bench")
        rows = [run(m, path, prefix) for m in methods]
        exact = np.load(prefix + ".indices.npy")
        for r in rows:
            other = prefix + f".{r['method']}.npy"
            if "error" not in r and os.path.exists(other):
                same = (np.load(other) == exact).all(axis=1)
                r["queries_with_exact_result"] = float(same.mean())
            print(name, r, flush=True)
        report["knn"].append({"case": name, "n": n, "d": d, "rows": rows})

    for seed, (name, n, d, dtype, offset, methods) in enumerate(PDIST_CASES):
        path = make(n, d, dtype, offset, 100 + seed)
        prefix = os.path.join(DATA, "bench")
        rows = [run(m, path, prefix) for m in methods]
        exact = np.load(prefix + ".pdist.npy")
        for r in rows:
            other = {"scipy-pdist": ".scipy.pdist.npy", "sklearn-pairwise": ".sklearn.pdist.npy"}.get(r["method"])
            if "error" not in r and other:
                got = np.load(prefix + other)
                r["max_relative_error"] = float(np.max(np.abs(got - exact) / exact))
            print(name, r, flush=True)
        report["pdist"].append({"case": name, "n": n, "d": d, "rows": rows})

    out = os.path.join(HERE, "results", f"{label}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
