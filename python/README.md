# yadist

Exact pairwise distances and exact k-nearest neighbors, with bounded memory.

The name means **y**et **a**nother **dist**ance tool. Yes, there are many of them.

> **Note.** This work is not fully reviewed yet.

```python
import numpy as np
import yadist

x = np.random.default_rng(0).standard_normal((100_000, 64)).astype(np.float32)

idx, dist = yadist.knn(x, 10)                      # neighbors of each point
idx, dist = yadist.knn(x, 10, queries=x[:100], metric="cosine", threads=4, memory="512M")
d = yadist.pdist(x[:2000])                         # condensed matrix, SciPy pdist order
c = yadist.cdist(x[:100], x[:2000], "sqeuclidean")
```

Every distance is the result of a plain float64 loop in index order. The result has the same bits on every CPU, for every number of threads and for every memory budget. Metrics: Euclidean, squared Euclidean, cosine.

```bash
pip install yadist
```

PyPI has wheels for Linux (x86-64, Arm), macOS (Arm, Intel) and Windows (x86-64), for Python 3.9 and later. On another system, `pip` compiles the source distribution and needs the Rust compiler (1.89 or later).

The method, the limits, the command line tool and the R package are in the repository: https://github.com/mlaib/yadist
