# yadist

Exact pairwise distances and exact k-nearest neighbors, with bounded memory.

The name means **y**et **a**nother **dist**ance tool. Yes, there are many of them.

> **Note.** This work is not fully reviewed yet.

- **Exact.** Every distance is the result of a plain float64 loop in index order. The result has the same bits on every CPU, for every number of threads and for every memory budget.
- **Bounded memory.** The nearest-neighbor search does not build the N × N matrix. It reads a memory-mapped file and works in a fixed memory budget.
- **Self-contained.** One static binary, with SIMD kernels and threads. No BLAS library. The Python and R packages use the same Rust core.

Metrics: Euclidean, squared Euclidean, cosine.

## Install

Python package, from PyPI:

```bash
pip install yadist
```

PyPI has wheels for Linux (x86-64, Arm), macOS (Arm, Intel) and Windows (x86-64), for Python 3.9 and later. On another system, `pip` compiles the source distribution and needs the Rust compiler (1.89 or later).

Command line tool and R package, from this repository (both need Rust):

```bash
cargo build --release                       # command line tool: target/release/yadist
install -m 755 target/release/yadist ~/.local/bin/

R CMD INSTALL r/yadist                      # R package
pip install ./python                        # Python package, from the source tree
```

`r/build.sh` builds a source package of the R package that can be installed outside this repository.

The library needs a 64-bit target.

## Use

### Command line

```bash
yadist info points.npy
yadist knn points.npy -k 10 -o out --json     # out.indices.npy, out.distances.npy
yadist knn refs.npy -k 5 -q queries.npy -o out
yadist knn points.csv -k 3 -o -               # CSV on standard output
yadist pdist points.npy -o d.npy              # condensed matrix, SciPy pdist order
yadist cdist a.npy b.npy -o d.npy
yadist convert big.csv big.npy --dtype f32    # text to .npy, streaming
```

Input: `.npy` (float32 or float64), text (`.csv`, `.tsv`, `.txt`) or raw binary (`--dtype f32 --dim 128`). Binary files are memory-mapped and can be larger than the RAM.

Text input: the first line with data selects the separator for the file (semicolon, tab, comma or spaces). The decimal mark is the point. A first line without a number is a header. An empty field, or text in a line of numbers, is an error.

Output: the tool writes to a temporary file and gives it the final name at the end. A command that fails does not change an existing file. An output file cannot be an input file.

Options: `-m euclidean|sqeuclidean|cosine`, `-t <threads>`, `--memory 512M`, `--json`.

### Python

```python
import yadist
idx, dist = yadist.knn(x, 10)                    # x: (n, d), float32 or float64, or numpy.memmap
idx, dist = yadist.knn(x, 10, queries=q, metric="cosine", threads=4, memory="512M")
d = yadist.pdist(x)                              # condensed, float64
m = yadist.cdist(a, b, "sqeuclidean")
```

### R

```r
library(yadist)
res <- knn(x, 10)                 # list(indices, distances), indices from 1
res <- knn(x, 10, queries = q, metric = "cosine", threads = 4, memory = "512M")
d <- pdist(x)                     # class "dist"
m <- cdist(a, b)
```

R matrices and NumPy arrays (C order or Fortran order) are read in place, without a copy. In Python, two arrays of different types are both read as float64.

## Definition of the result

The squared Euclidean distance between `x` and `y` is the value of this loop in IEEE float64:

```
acc = 0
for k = 0 .. D-1:  acc = acc + (x[k] - y[k]) * (x[k] - y[k])
```

The Euclidean distance is its square root. The cosine distance is `1 - dot / (sqrt(sx) * sqrt(sy))`, where `dot`, `sx` and `sy` are sums in index order; it is 1 if a point is zero. Float32 input is converted to float64 first. A NaN coordinate gives a NaN distance in `pdist` and `cdist`, and is an error in `knn`.

Neighbors are ordered by distance, then by index. For the Euclidean metric, the order is the order of the squared distances: two neighbors with different squared distances can have the same Euclidean distance after the square root.

The definition needs the default IEEE floating-point mode: rounding to nearest, with subnormal numbers. In another mode, such as flush-to-zero, the functions return an error.

The tests compare every result with this loop, bit for bit, in Rust, in Python and in R. SciPy `pdist` returns the same bits for the Euclidean metric.

## Method

### k nearest neighbors

The search screens the pairs in low precision and decides in float64.

1. Each query keeps its `k` best exact distances. The largest one is the threshold.
2. A matrix-product kernel computes the dot products for a tile of queries and reference points, in int8 or in float32.
3. A proven bound gives a lower bound of each distance from the dot product.
4. Only the pairs with a lower bound at or below the threshold get an exact float64 evaluation.

The result is the same as an exact evaluation of every pair.

- **Float32 screen.** The bound covers the rounding error of the float32 dot product of the centered points.
- **Int8 screen.** Each centered point is a step times an int8 code, plus an error. The dot product of the codes is an exact integer, and the triangle inequality gives the bound. A rotation of the points is applied first when it reduces the error. The search uses this screen on CPUs with AVX-VNNI or Arm `SDOT`, and changes to the float32 screen when the bound is weak for the data.
- **Symmetry.** When the queries are the reference points, one dot product serves both points of a pair.
- **Memory.** `--memory` sets the number of queries per pass over the reference points. The result does not depend on it.

The derivations of the bounds are in the documentation of `crates/yadist/src/knn.rs`. The environment variables `YADIST_SCREEN=float32|int8`, `YADIST_NO_ROTATION=1`, `YADIST_NO_SYMMETRY=1`, `YADIST_NO_SCREEN=1` and `YADIST_NO_SIMD=1` select parts of the method, for tests.

### Distance matrix

For `pdist` and `cdist`, every pair needs the exact loop. The kernel computes 16 pairs at a time and keeps the index order for each pair. The command line tool streams the matrix to the file in blocks.

## Indicative times

k = 10, Euclidean distance, 10 threads. SIFT1M: 1,000,000 points, 128 dimensions. GloVe-100: 1,183,514 points, 100 dimensions.

| Machine | Task | SIFT1M | GloVe-100 | Peak memory |
|---|---|---:|---:|---:|
| Apple M4 | 10,000 queries against all points | 1.6 s | 1.8 s | 0.5 GB |
| Apple M4 | all points as queries | 117 s | 149 s | 1.1 GB |
| Intel Core Ultra 7 165U (laptop) | 10,000 queries against all points | 2.9 s | 3.9 s | 0.5 GB |
| Intel Core Ultra 7 165U (laptop) | all points as queries | 293 s | 318 s | 1.1 GB |

The peak memory includes the memory-mapped input file (0.5 GB). The times depend on the CPU and on the data. The scripts are in `bench/`.

## Comparison with FAISS

FAISS `IndexFlatL2` is the reference for exact search with a matrix product. Same data, same machines, k = 10, 10 threads. Times in seconds and peak memory in GB, SIFT1M / GloVe-100.

| Machine | Task | yadist | FAISS flat | yadist memory | FAISS memory |
|---|---|---:|---:|---:|---:|
| Apple M4 | 10,000 queries against all points | 1.6 / 1.8 | 2.8 / 3.0 | 0.5 / 0.5 | 1.0 / 1.0 |
| Apple M4 | all points as queries | 117 / 149 | 358 / 458 | 1.1 / 1.1 | 1.3 / 1.2 |
| Intel laptop | 10,000 queries against all points | 2.9 / 3.9 | 14.4 / 22.7 | 0.5 / 0.5 | 1.0 / 0.9 |
| Intel laptop | first 200,000 points as queries | 19.0 / 11.2 | 89.9 / 80.1 | 0.2 / 0.2 | 0.3 / 0.2 |

Conditions:

- FAISS on the Apple M4: the wheel `faiss-cpu` 1.16 (Apple Accelerate). FAISS on the laptop: the conda-forge build with Intel MKL and a query block of 1,024, the fastest of the four configurations that were tried.
- Each run is a new process. The runs of the two tools alternate. The values are medians of 2 to 5 runs, except "all points" on the Apple M4 (1 run). The FAISS time does not include the load of the file.
- The laptop was in use for other work during its runs, so its times vary more than the times of the Apple M4.
- FAISS returns float32 distances from the expanded formula. It gave the exact neighbors for all queries of SIFT1M and for 99.99 % of the queries of GloVe-100.

Cases where yadist is not faster:

- On a CPU without AVX-VNNI or `SDOT`, the search uses the float32 screen. With this screen on the Apple M4, the 10,000 queries take 4.4 s and 4.2 s, more than FAISS.
- For a few thousand points or fewer, the time of both tools is a few milliseconds.
- In 3 dimensions or fewer, a kd-tree is as fast or faster.
- FAISS also runs on GPUs and has approximate indexes, which are much faster when an approximate result is sufficient. yadist has neither.

The comparison covers two datasets and two machines. The scripts are in `bench/` (`real.py`, `faiss_worker.py`).

## Limits

- The cost is quadratic in the number of points. One million points is practical; one hundred million is not.
- In 3 dimensions or fewer, a kd-tree is as fast or faster.
- The int8 screen needs AVX-VNNI or the Arm `SDOT` instruction, and at most 8,192 dimensions. Other cases use the float32 screen, which is slower.
- There is no AVX-512 kernel, no SME kernel and no GPU support.
- For the distance matrix, the exact float64 loop is the limit of the speed.
- The memory budget is a target. Very large dimensions need buffers of a minimum size, which can exceed it.
- A search cannot be interrupted from Python or R before it ends.
- The benchmarks cover two machines and two public datasets.

## Related work

The search screens the pairs in low precision with a proven error bound and verifies the candidates in high precision. This principle is the floating-point filter of computational geometry (Fortune and Van Wyk, 1993; Shewchuk, 1997). For nearest-neighbor search, see CertEx (arXiv:2610.21325), Zarc (arXiv:2611.29252), Kamome (arXiv:2612.43440), Panorama (arXiv:2510.00566), PDX (arXiv:2503.04422), and Carson, Chen and Liu (arXiv:2407.12208).

## Tests

```bash
cargo test --release                        # exactness tests against the plain loop
cargo test                                  # the same tests with overflow checks
tests/cli.sh                                # command line against NumPy and SciPy
python/.venv/bin/python -m pytest python/tests
Rscript r/yadist/tests/test-yadist.R
```

## Layout

```
crates/yadist       Rust core: exact loops, kernels, kNN search, distance matrix, file formats
crates/yadist-cli   command line tool
python/               Python package (PyO3)
r/yadist/           R package (extendr)
bench/                benchmark scripts
tests/cli.sh          end-to-end checks of the command line tool
```

## Licence

MIT. See `LICENSE`.
