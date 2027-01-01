"""Prepare the public datasets of the benchmark as .npy files in bench/data.

SIFT1M:    ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz      -> bench/data/dl_sift/
GloVe-100: http://ann-benchmarks.com/glove-100-angular.hdf5        -> bench/data/dl_glove/

Usage: python bench/datasets.py
The GloVe vectors are scaled to unit length. The Euclidean distance between unit
vectors gives the same neighbors as the angular distance.
"""
import os
import tarfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def fvecs(raw):
    a = np.frombuffer(raw, dtype=np.int32)
    d = int(a[0])
    a = a.reshape(-1, d + 1)
    assert (a[:, 0] == d).all()
    return np.ascontiguousarray(a[:, 1:]).view(np.float32)


def sift():
    with tarfile.open(os.path.join(DATA, "dl_sift", "sift.tar.gz")) as tar:
        for member, name in (("sift/sift_base.fvecs", "sift_base"), ("sift/sift_query.fvecs", "sift_query")):
            x = fvecs(tar.extractfile(member).read())
            np.save(os.path.join(DATA, name + ".npy"), x)
            print(name, x.shape, x.dtype)


def glove():
    import h5py
    with h5py.File(os.path.join(DATA, "dl_glove", "glove-100-angular.hdf5"), "r") as f:
        for key, name in (("train", "glove_base"), ("test", "glove_query")):
            x = np.asarray(f[key], dtype=np.float64)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            x = x.astype(np.float32)
            np.save(os.path.join(DATA, name + ".npy"), x)
            print(name, x.shape, x.dtype)


if __name__ == "__main__":
    sift()
    glove()
