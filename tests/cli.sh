#!/usr/bin/env bash
# End-to-end checks of the command line tool against NumPy and SciPy.
set -euo pipefail
BIN=${FASTDIST:-target/release/fastdist}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

python3 - "$TMP" <<'PY'
import sys, numpy as np
tmp = sys.argv[1]
rng = np.random.default_rng(0)
x = rng.standard_normal((300, 5))
q = rng.standard_normal((20, 5))
np.save(f"{tmp}/x.npy", x)
np.save(f"{tmp}/x32.npy", x.astype(np.float32))
np.save(f"{tmp}/xf.npy", np.asfortranarray(x))
np.save(f"{tmp}/q.npy", q)
x.astype(np.float32).tofile(f"{tmp}/x32.bin")
np.savetxt(f"{tmp}/x.csv", x, delimiter=",", header="a,b,c,d,e", comments="", fmt="%.17g")
PY

$BIN info "$TMP/x.npy" | grep -q '"n": 300, "d": 5'
$BIN knn "$TMP/x.npy" -k 4 -o "$TMP/a" --json > "$TMP/a.json"
$BIN knn "$TMP/xf.npy" -k 4 -o "$TMP/f" -t 1 --memory 20K
$BIN knn "$TMP/x.csv" -k 4 -o "$TMP/c"
$BIN knn "$TMP/x.csv" -k 4 -o - > "$TMP/c.csv"
$BIN convert "$TMP/x.csv" "$TMP/conv.npy"
$BIN knn "$TMP/x32.npy" -k 4 -o "$TMP/s"
$BIN knn "$TMP/x32.bin" --dtype f32 --dim 5 -k 4 -o "$TMP/r"
$BIN knn "$TMP/x.npy" -q "$TMP/q.npy" -k 3 -m cosine -o "$TMP/qc"
$BIN pdist "$TMP/x.npy" -o "$TMP/p.npy"
$BIN pdist "$TMP/x.npy" --square -m sqeuclidean -o "$TMP/sq.npy" --memory 10K
$BIN pdist "$TMP/x.npy" -o "$TMP/p32.npy" --out-dtype f32
$BIN pdist "$TMP/x.npy" -o "$TMP/p.csv"
$BIN cdist "$TMP/q.npy" "$TMP/x.npy" -m cosine -o "$TMP/cd.npy"
if $BIN knn "$TMP/x.npy" -k 300 -o "$TMP/bad" 2>/dev/null; then echo "k too large must fail"; exit 1; fi

python3 - "$TMP" <<'PY'
import sys, json, numpy as np
from scipy.spatial.distance import pdist, cdist
tmp = sys.argv[1]
x, q = np.load(f"{tmp}/x.npy"), np.load(f"{tmp}/q.npy")
ld = lambda name: (np.load(f"{tmp}/{name}.indices.npy"), np.load(f"{tmp}/{name}.distances.npy"))
ia, da = ld("a")
full = cdist(x, x); np.fill_diagonal(full, np.inf)
assert (ia == np.argsort(full, axis=1, kind="stable")[:, :4]).all()
assert np.allclose(da, np.sort(full, axis=1)[:, :4], rtol=1e-13)
for name in ["f", "c"]:
    i, d = ld(name)
    assert (i == ia).all() and (d == da).all(), name
assert (np.load(f"{tmp}/conv.npy") == x).all()
t = np.loadtxt(f"{tmp}/c.csv", delimiter=",", skiprows=1)
assert (t[:, 2].reshape(300, 4) == ia).all() and (t[:, 3].reshape(300, 4) == da).all()
(i1, d1), (i2, d2) = ld("s"), ld("r")
assert (i1 == i2).all() and (d1 == d2).all()
iq, dq = ld("qc")
cq = cdist(q, x, "cosine")
assert (iq == np.argsort(cq, axis=1, kind="stable")[:, :3]).all()
p = np.load(f"{tmp}/p.npy")
assert np.allclose(p, pdist(x), rtol=1e-13)
sq = np.load(f"{tmp}/sq.npy")
assert sq.shape == (300, 300) and np.allclose(sq, cdist(x, x, "sqeuclidean"), rtol=1e-13) and (np.diag(sq) == 0).all()
assert (np.load(f"{tmp}/p32.npy") == p.astype(np.float32)).all()
t = np.loadtxt(f"{tmp}/p.csv", delimiter=",", skiprows=1)
assert (t[:, 2] == p).all() and t[-1, 0] == 298 and t[-1, 1] == 299
assert np.allclose(np.load(f"{tmp}/cd.npy"), cq, rtol=1e-12, atol=1e-15)
s = json.load(open(f"{tmp}/a.json"))
assert s["queries"] == 300 and s["k"] == 4
print("command line checks passed")
PY
