import numpy as np
import pytest

import fastdist


def plain_sq(x, y):
    """The definition: a float64 loop in index order."""
    acc = 0.0
    for a, b in zip(x.astype(np.float64).tolist(), y.astype(np.float64).tolist()):
        t = a - b
        acc += t * t
    return acc


def brute(x, q, k, exclude_self):
    idx, dist = [], []
    for i in range(len(q)):
        all_ = [(plain_sq(q[i], x[j]), j) for j in range(len(x)) if not (exclude_self and i == j)]
        all_.sort()
        idx.append([j for _, j in all_[:k]])
        dist.append([d for d, _ in all_[:k]])
    return np.array(idx, dtype=np.uint32), np.array(dist)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_knn_is_the_plain_loop(dtype, order):
    rng = np.random.default_rng(0)
    x = np.asarray(1e3 + rng.standard_normal((150, 7)), dtype=dtype, order=order)
    idx, dist = fastdist.knn(x, 5, metric="sqeuclidean", threads=2)
    bi, bd = brute(x, x, 5, True)
    assert idx.dtype == np.uint32 and dist.dtype == np.float64
    np.testing.assert_array_equal(idx, bi)
    np.testing.assert_array_equal(dist, bd)


def test_knn_with_queries_and_small_memory():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 12))
    q = rng.standard_normal((90, 12))
    i1, d1 = fastdist.knn(x, 6, queries=q)
    i2, d2 = fastdist.knn(x, 6, queries=q, memory="40K", threads=1)
    bi, bd = brute(x, q, 6, False)
    np.testing.assert_array_equal(i1, bi)
    np.testing.assert_array_equal(d1, np.sqrt(bd))
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_array_equal(d1, d2)


def test_pdist_and_cdist_are_the_plain_loop():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((40, 9))
    y = rng.standard_normal((23, 9))
    p = fastdist.pdist(x, "sqeuclidean")
    want = [plain_sq(x[i], x[j]) for i in range(40) for j in range(i + 1, 40)]
    np.testing.assert_array_equal(p, np.array(want))
    c = fastdist.cdist(x, y)
    want = np.sqrt([[plain_sq(a, b) for b in y] for a in x])
    np.testing.assert_array_equal(c, want)


def test_agrees_with_scipy():
    sp = pytest.importorskip("scipy.spatial.distance")
    rng = np.random.default_rng(3)
    x = rng.standard_normal((60, 20))
    for metric in ["euclidean", "sqeuclidean", "cosine"]:
        np.testing.assert_allclose(fastdist.pdist(x, metric), sp.pdist(x, metric), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(fastdist.cdist(x, x[:7], metric), sp.cdist(x, x[:7], metric), rtol=1e-12, atol=1e-14)


def test_errors():
    with pytest.raises(ValueError):
        fastdist.knn(np.zeros((3, 2)), 3)
    with pytest.raises(ValueError):
        fastdist.knn(np.array([[np.nan, 1.0], [0.0, 1.0]]), 1)
    with pytest.raises(ValueError):
        fastdist.knn(np.zeros((3, 2)), 1, metric="manhattan")
