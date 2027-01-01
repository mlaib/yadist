#!/usr/bin/env bash
# End-to-end checks of the command line tool against NumPy and SciPy.
set -euo pipefail
BIN=${EXACTDIST:-target/release/exactdist}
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
np.save(f"{tmp}/q1.npy", q[:, :4])
np.save(f"{tmp}/empty.npy", np.zeros((0, 5)))
head = np.lib.format.header_data_from_array_1_0(np.zeros((1, 2)))
head["shape"] = (1 << 60, 2)
with open(f"{tmp}/huge.npy", "wb") as f:
    np.lib.format.write_array_header_1_0(f, head)
    f.write(bytes(64))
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


# An output that is an input is refused, and the input does not change.
sum_before=$(cksum < "$TMP/x.npy")
fails() { if "$@" >/dev/null 2>&1; then echo "must fail: $*"; exit 1; fi; }
fails $BIN pdist "$TMP/x.npy" -o "$TMP/x.npy"
fails $BIN cdist "$TMP/q.npy" "$TMP/x.npy" -o "$TMP/x.npy"
fails $BIN convert "$TMP/x.csv" "$TMP/x.csv"
fails $BIN knn "$TMP/x.csv" -k 2 -o "$TMP/x.csv"
(cd "$TMP" && fails "$OLDPWD/$BIN" pdist x.npy -o ./x.npy)
[ "$sum_before" = "$(cksum < "$TMP/x.npy")" ]
[ -s "$TMP/x.csv" ]

# A command that fails leaves no output file and does not change a file.
cp "$TMP/p.npy" "$TMP/keep.npy"
fails $BIN pdist "$TMP/x.npy" -m manhattan -o "$TMP/keep.npy"
fails $BIN pdist "$TMP/x.npy" --out-dtype f16 -o "$TMP/keep.npy"
fails $BIN pdist "$TMP/x.npy" --memory 0.5 -o "$TMP/keep.npy"
fails $BIN pdist "$TMP/x.npy" --memory 0 -o "$TMP/keep.npy"
cmp -s "$TMP/p.npy" "$TMP/keep.npy"
fails $BIN knn "$TMP/x.npy" -k 0 -o "$TMP/none"
fails $BIN knn "$TMP/x.npy" -k 300 -o "$TMP/none"
fails $BIN knn "$TMP/x.npy" -q "$TMP/q1.npy" -k 2 -o "$TMP/none"
printf '1,2\n3,x\n' > "$TMP/bad.csv"
fails $BIN convert "$TMP/bad.csv" "$TMP/none.npy"
fails $BIN knn "$TMP/bad.csv" -k 1 -o "$TMP/none"
[ -z "$(ls "$TMP" | grep -E '^none|tmp[0-9]+$' || true)" ]

# A header that does not match the size of the file.
fails $BIN info "$TMP/huge.npy"
fails $BIN knn "$TMP/huge.npy" -k 1 -o "$TMP/none"
fails $BIN info "$TMP/x32.bin" --dtype f64 --dim 4611686018427387904

# An empty set.
$BIN cdist "$TMP/x.npy" "$TMP/empty.npy" -o "$TMP/e.csv"
$BIN cdist "$TMP/empty.npy" "$TMP/x.npy" -o "$TMP/e.npy"
$BIN cdist "$TMP/x.npy" "$TMP/empty.npy" -o "$TMP/e2.npy"

# Tabs in a .tsv output; a name with special characters in the summary.
$BIN pdist "$TMP/x.npy" -o "$TMP/p.tsv"
cp "$TMP/x.npy" "$TMP/a\"b.npy"
$BIN info "$TMP/a\"b.npy" > "$TMP/info.json"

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
t = np.loadtxt(f"{tmp}/p.tsv", delimiter="\t", skiprows=1)
assert (t[:, 2] == p).all()
assert np.load(f"{tmp}/e.npy").shape == (0, 300) and np.load(f"{tmp}/e2.npy").shape == (300, 0)
assert json.load(open(f"{tmp}/info.json"))["file"].endswith('a"b.npy')
print("command line checks passed")
PY
