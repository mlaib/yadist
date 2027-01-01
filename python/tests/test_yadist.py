import numpy as np
import pytest

import yadist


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
    idx, dist = yadist.knn(x, 5, metric="sqeuclidean", threads=2)
    bi, bd = brute(x, x, 5, True)
    assert idx.dtype == np.uint32 and dist.dtype == np.float64
    np.testing.assert_array_equal(idx, bi)
    np.testing.assert_array_equal(dist, bd)


def test_knn_with_queries_and_small_memory():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 12))
    q = rng.standard_normal((90, 12))
    i1, d1 = yadist.knn(x, 6, queries=q)
    i2, d2 = yadist.knn(x, 6, queries=q, memory="40K", threads=1)
    bi, bd = brute(x, q, 6, False)
    np.testing.assert_array_equal(i1, bi)
    np.testing.assert_array_equal(d1, np.sqrt(bd))
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_array_equal(d1, d2)


def test_pdist_and_cdist_are_the_plain_loop():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((40, 9))
    y = rng.standard_normal((23, 9))
    p = yadist.pdist(x, "sqeuclidean")
    want = [plain_sq(x[i], x[j]) for i in range(40) for j in range(i + 1, 40)]
    np.testing.assert_array_equal(p, np.array(want))
    c = yadist.cdist(x, y)
    want = np.sqrt([[plain_sq(a, b) for b in y] for a in x])
    np.testing.assert_array_equal(c, want)


def test_agrees_with_scipy():
    sp = pytest.importorskip("scipy.spatial.distance")
    rng = np.random.default_rng(3)
    x = rng.standard_normal((60, 20))
    for metric in ["euclidean", "sqeuclidean", "cosine"]:
        np.testing.assert_allclose(yadist.pdist(x, metric), sp.pdist(x, metric), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(yadist.cdist(x, x[:7], metric), sp.cdist(x, x[:7], metric), rtol=1e-12, atol=1e-14)


def test_errors():
    with pytest.raises(ValueError):
        yadist.knn(np.zeros((3, 2)), 3)
    with pytest.raises(ValueError):
        yadist.knn(np.array([[np.nan, 1.0], [0.0, 1.0]]), 1)
    with pytest.raises(ValueError):
        yadist.knn(np.zeros((3, 2)), 1, metric="manhattan")


def test_arrays_of_two_types_are_read_as_float64():
    rng = np.random.default_rng(3)
    # Two reference points that are equal in float32 and not in float64.
    x32 = rng.standard_normal((50, 4)).astype(np.float32)
    q64 = x32[:10].astype(np.float64) + 1e-9 * rng.standard_normal((10, 4))
    for x, q in [(x32, q64), (x32.astype(np.float64), q64.astype(np.float32))]:
        idx, dist = yadist.knn(x, 3, queries=q)
        ref_i, ref_d = brute(x.astype(np.float64), q.astype(np.float64), 3, False)
        assert (idx == ref_i).all() and (dist == np.sqrt(ref_d)).all()
        c = yadist.cdist(q, x, "sqeuclidean")
        assert c[2, 5] == plain_sq(q[2], x[5])
    # Both float32: no conversion is needed and the result is the same.
    i32, d32 = yadist.knn(x32, 3, queries=q64.astype(np.float32))
    i64, d64 = yadist.knn(x32.astype(np.float64), 3, queries=q64.astype(np.float32).astype(np.float64))
    assert (i32 == i64).all() and (d32 == d64).all()


def test_unaligned_and_foreign_arrays():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((40, 3))
    ref = yadist.knn(x, 2)
    raw = bytearray(1) + bytearray(x.tobytes())
    shifted = np.frombuffer(raw, dtype=np.float64, offset=1).reshape(40, 3)
    assert not shifted.flags.aligned
    swapped = x.astype(">f8")
    for other in [shifted, swapped, x[::1, ::1], x.tolist(), x.astype(np.float64)[:, ::-1][:, ::-1]]:
        idx, dist = yadist.knn(other, 2)
        assert (idx == ref[0]).all() and (dist == ref[1]).all()


def test_nan_in_a_distance_matrix():
    a = np.array([[1.0, np.nan], [0.5, 0.25]])
    for metric in ["euclidean", "sqeuclidean", "cosine"]:
        c = yadist.cdist(a, a, metric)
        assert np.isnan(c[0]).all() and np.isnan(c[:, 0]).all() and not np.isnan(c[1, 1])
        assert np.isnan(yadist.pdist(a, metric)).all()


def test_a_result_that_is_too_large_is_an_error():
    # Pages of zeros that are never read: the array uses no physical memory.
    x = np.zeros((1 << 30, 1), dtype=np.float32)
    with pytest.raises(MemoryError):
        yadist.cdist(x, x)
    with pytest.raises(MemoryError):
        yadist.pdist(x)
    # Invalid k fails before allocating the output buffer.
    with pytest.raises(ValueError):
        yadist.knn(x, 1 << 30)


def test_mixed_memmap_is_read_without_a_copy(tmp_path):
    rng = np.random.default_rng(5)
    x32 = rng.standard_normal((80, 5)).astype(np.float32)
    q64 = x32[:12].astype(np.float64) + 1e-9 * rng.standard_normal((12, 5))
    path = tmp_path / "refs.bin"
    x32.tofile(path)
    mm = np.memmap(path, dtype=np.float32, mode="r", shape=x32.shape)
    view = yadist._array(mm, "x")
    assert view.dtype == np.float32
    assert view.__array_interface__["data"][0] == mm.__array_interface__["data"][0]
    idx, dist = yadist.knn(mm, 4, queries=q64)
    ref_i, ref_d = brute(x32.astype(np.float64), q64, 4, False)
    np.testing.assert_array_equal(idx, ref_i)
    np.testing.assert_array_equal(dist, np.sqrt(ref_d))
    c = yadist.cdist(q64, mm, "sqeuclidean")
    assert c[3, 7] == plain_sq(q64[3], x32[7])


@pytest.mark.parametrize(
    "bad",
    [0, -1, 0.5, "0", "0.5", "-4M", "abc", "", float("nan"), float("inf"), True, False],
)
def test_invalid_memory_is_an_error(bad):
    x = np.zeros((4, 2))
    with pytest.raises(ValueError):
        yadist.knn(x, 1, memory=bad)
