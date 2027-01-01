"""Benchmark on public datasets (SIFT1M, GloVe-100) against FAISS in several builds.

Usage:
    python bench/real.py sweep                     one run of each method on each CPU set (SIFT queries)
    python bench/real.py queries <reps> <m:cpus>.. 10,000 queries against the base points
    python bench/real.py selfjoin <reps> <m:cpus>. neighbors of every base point
A method is given with its CPU set, for example exactdist:0-13 faiss-mkl:0,2,4-11.
Options (environment): DATASETS=sift,glove  COOLDOWN=<seconds between runs>.

Each run is a new process pinned to its CPU set. The repetitions are interleaved:
all methods run once, then all run again. Results go to bench/results/real_<stage>.json.
Prepare the data with bench/datasets.py first.
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
K = 10
VENV = os.path.join(HERE, "..", "python", ".venv", "bin", "python")
MKL = os.path.join(HERE, "envs", "faiss-mkl", "bin", "python")
WORKER = os.path.join(HERE, "faiss_worker.py")

# FAISS builds: interpreter and environment variables.
FAISS = {
    # pip wheel as installed: its OpenBLAS 0.3.15 does not know the CPU and selects SSE3 kernels.
    "faiss-pip": (VENV, {}),
    # same wheel, OpenBLAS told to use its AVX2 kernels.
    "faiss-openblas-avx2": (VENV, {"OPENBLAS_CORETYPE": "Haswell"}),
    # same wheel, SIMD path of FAISS, no matrix product.
    "faiss-simd": (VENV, {"FAISS_NO_BLAS": "1"}),
    # conda-forge build linked to Intel MKL.
    "faiss-mkl": (MKL, {"PYTHONNOUSERSITE": "1"}),
    # same, queries in blocks of 1024 in place of 4096.
    "faiss-mkl-bs1024": (MKL, {"PYTHONNOUSERSITE": "1", "FAISS_QUERY_BS": "1024"}),
}
# exactdist builds: binary and environment variables.
EXACTDIST = {
    # the installed build.
    "exactdist": ("exactdist", {}),
    # the build of the working tree.
    "exactdist-new": (os.path.join(HERE, "..", "target", "release", "exactdist"), {}),
    # same, each pair computed twice in the self-join.
    "exactdist-new-nosym": (os.path.join(HERE, "..", "target", "release", "exactdist"), {"EXACTDIST_NO_SYMMETRY": "1"}),
    # same as "exactdist-new", with the float32 screen in place of the int8 screen.
    "exactdist-new-float32": (os.path.join(HERE, "..", "target", "release", "exactdist"), {"EXACTDIST_SCREEN": "float32"}),
}
CPU_SETS = {
    "2 P-cores": "0,2",
    "2 P-cores, 4 threads": "0-3",
    "2 P + 8 E": "0,2,4-11",
    "12 cores": "0,2,4-13",
    "14 threads": "0-13",
}


def count(cpus):
    n = 0
    for part in cpus.split(","):
        a, _, b = part.partition("-")
        n += int(b or a) - int(a) + 1
    return n


def run(method, cpus, base, queries, prefix):
    """One run in a new process. `queries` is a path or None for the self-join."""
    n = count(cpus)
    env = dict(os.environ, OMP_NUM_THREADS=str(n), MKL_NUM_THREADS=str(n), OPENBLAS_NUM_THREADS=str(n))
    if method in EXACTDIST:
        binary, extra = EXACTDIST[method]
        env.update(extra)
        cmd = [binary, "knn", base, "-k", str(K), "-t", str(n), "-o", prefix, "--json"]
        if queries:
            cmd += ["-q", queries]
    else:
        python, extra = FAISS[method]
        env.update(extra)
        cmd = [python, WORKER, base, queries or "-", str(K), f"{prefix}.{method}.npy"]
    # Without taskset (macOS) the CPU set gives the number of threads only.
    pin = ["taskset", "-c", cpus] if shutil.which("taskset") else []
    env["THREADS"] = str(n)
    p = subprocess.run(pin + cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        return {"method": method, "cpus": cpus, "error": (p.stderr.strip().splitlines() or ["failed"])[-1][:300]}
    out = json.loads(p.stdout.strip().splitlines()[-1])
    row = {"method": method, "cpus": cpus, "threads": n, "seconds": out["seconds"]}
    if method in EXACTDIST:
        row["peak_rss_mb"] = round(out["peak_rss_bytes"] / 2**20, 1)
        row["exact_evaluations_share"] = out["exact_evaluations"] / out["pairs"]
    else:
        row["peak_rss_mb"] = out["peak_rss_mb"]
        row["blas"] = out["blas"]
    return row


def true_distances(x, q, idx):
    """Float64 distances from each query to the points in its row of `idx`."""
    out = np.empty(idx.shape, dtype=np.float64)
    for s in range(0, len(idx), 20_000):
        e = min(s + 20_000, len(idx))
        diff = x[idx[s:e]].astype(np.float64) - q[s:e, None, :].astype(np.float64)
        out[s:e] = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    return out


def accuracy(x, q, ref_idx, ref_dist, idx):
    """Share of queries with the exact neighbors (equal distances count as equal), and recall."""
    same = (idx == ref_idx).all(axis=1)
    d = np.sort(true_distances(x, q, idx), axis=1)
    same |= np.isclose(d, ref_dist, rtol=1e-9, atol=0).all(axis=1)
    # Recall by distance: a returned point counts if it is not farther than the true k-th neighbor.
    recall = (d <= ref_dist[:, -1:] * (1 + 1e-9)).mean()
    return float(same.mean()), float(recall)


def check_reference(x, q, ref_idx, ref_dist, self_join, samples=200):
    """Compare the exactdist result with a float64 brute-force search on random queries."""
    rng = np.random.default_rng(0)
    rows = rng.choice(len(q), size=samples, replace=False)
    x64 = x.astype(np.float64)
    ok = 0
    for r in rows:
        d = np.sqrt(((x64 - q[r].astype(np.float64)) ** 2).sum(axis=1))
        if self_join:
            d[r] = np.inf
        best = np.sort(d)[:K]
        ok += bool(np.allclose(best, ref_dist[r], rtol=1e-12, atol=0))
    return ok / samples


def summarise(rows):
    out = []
    keys = dict.fromkeys((r["method"], r["cpus"]) for r in rows)
    for method, cpus in keys:
        mine = [r for r in rows if (r["method"], r["cpus"]) == (method, cpus)]
        good = [r for r in mine if "error" not in r]
        if not good:
            out.append({"method": method, "cpus": cpus, "error": mine[0]["error"]})
            continue
        s = [r["seconds"] for r in good]
        row = {"method": method, "cpus": cpus, "threads": good[0]["threads"], "runs": len(s),
               "seconds_median": round(statistics.median(s), 3), "seconds_min": min(s), "seconds_max": max(s),
               "seconds_all": s, "peak_rss_mb": max(r["peak_rss_mb"] for r in good)}
        for key in ("blas", "exact_evaluations_share", "exact_queries", "recall"):
            if key in good[-1]:
                row[key] = good[-1][key]
        out.append(row)
    return out


def stage(name, datasets, self_join, plan, reps, cooldown):
    report = {"stage": name, "k": K, "self_join": self_join, "cooldown_seconds": cooldown, "cases": []}
    path = os.path.join(HERE, "results", f"real_{name}.json")
    for ds in datasets:
        base = os.path.join(DATA, f"{ds}_base.npy")
        queries = None if self_join else os.path.join(DATA, f"{ds}_query.npy")
        prefix = os.path.join(DATA, f"real_{ds}")
        x = np.load(base, mmap_mode="r")
        q = x if self_join else np.load(queries)
        rows = []
        for rep in range(reps):
            for method, cpus in plan:
                time.sleep(cooldown)
                r = run(method, cpus, base, queries, prefix)
                r["rep"] = rep
                if "error" not in r and method not in EXACTDIST and os.path.exists(prefix + ".indices.npy"):
                    ref_idx, ref_dist = np.load(prefix + ".indices.npy"), np.load(prefix + ".distances.npy")
                    r["exact_queries"], r["recall"] = accuracy(x, q, ref_idx, ref_dist, np.load(f"{prefix}.{method}.npy"))
                rows.append(r)
                print(ds, r, flush=True)
        case = {"dataset": ds, "points": int(x.shape[0]), "dimensions": int(x.shape[1]), "queries": int(len(q)),
                "rows": summarise(rows)}
        if any(m in EXACTDIST for m, _ in plan):
            ref_idx, ref_dist = np.load(prefix + ".indices.npy"), np.load(prefix + ".distances.npy")
            case["exactdist_equal_to_float64_brute_force"] = check_reference(x, q, ref_idx, ref_dist, self_join)
        report["cases"].append(case)
        with open(path, "w") as f:
            json.dump(report, f, indent=1)
    print("written", path)


def main():
    name = sys.argv[1]
    datasets = os.environ.get("DATASETS", "sift,glove").split(",")
    cooldown = float(os.environ.get("COOLDOWN", "20"))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    if name == "sweep":
        plan = [(m, c) for c in CPU_SETS.values() for m in ["exactdist", "faiss-pip", "faiss-openblas-avx2", "faiss-mkl"]]
        stage("sweep", datasets[:1], False, plan, 1, cooldown)
    else:
        reps = int(sys.argv[2])
        plan = [tuple(a.split(":", 1)) for a in sys.argv[3:]]
        stage(name, datasets, name.startswith("selfjoin"), plan, reps, cooldown)


if __name__ == "__main__":
    main()
