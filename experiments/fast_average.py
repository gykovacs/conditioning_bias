"""
A compiled exact average, for timing only: fast_average.c, built with the system C compiler on
first use and loaded with ctypes (no build dependency of the package). It evaluates fitted
scikit-learn trees and forests from flattened copies of their node arrays, with

  predict_leq(model, X)    one prediction with scikit-learn's '<=', the baseline cost
  predict_avg(model, X)    the exact average of the two operators, as the package defines it

so that the cost of the exact average is measured against a single prediction of the same
compiled code. Both return the class-1 probability (classifiers) or the value (regressors).
"""

import ctypes
import hashlib
import os
import subprocess

import numpy as np

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast_average.c")
BUILD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build")

_I64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def _library():
    """Compiles fast_average.c once per source version and loads it."""
    with open(SOURCE, "rb") as file:
        digest = hashlib.sha256(file.read() + b"-O3").hexdigest()[:12]
    path = os.path.join(BUILD_DIR, f"fast_average_{digest}.so")
    if not os.path.exists(path):
        os.makedirs(BUILD_DIR, exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", tmp, SOURCE],
                       check=True)
        os.replace(tmp, path)
    lib = ctypes.CDLL(path)
    common = [_F32, ctypes.c_int64, ctypes.c_int64, _I64, ctypes.c_int64,
              _I64, _I64, _I64, _F64, _F64, _F64]
    lib.predict_leq.argtypes = common
    lib.predict_leq.restype = None
    lib.predict_avg.argtypes = common + [ctypes.POINTER(ctypes.c_int64)]
    lib.predict_avg.restype = None
    return lib


_LIB = None


def _lib():
    global _LIB  # pylint: disable=global-statement
    if _LIB is None:
        _LIB = _library()
    return _LIB


class FlatModel:
    """The node arrays of a fitted tree or forest, concatenated, with global node indices."""

    def __init__(self, model):
        trees = list(model.estimators_) if hasattr(model, "estimators_") else [model]
        roots, left, right, feature, threshold, leaf = [], [], [], [], [], []
        offset = 0
        for tree in trees:
            t = tree.tree_
            is_leaf = t.children_left == -1
            roots.append(offset)
            left.append(np.where(is_leaf, -1, t.children_left + offset))
            right.append(np.where(is_leaf, -1, t.children_right + offset))
            feature.append(np.where(is_leaf, 0, t.feature))
            threshold.append(t.threshold)
            values = t.value[:, 0, :]
            if values.shape[1] > 1:  # classifier: class-1 probability of the node
                leaf.append(values[:, 1] / values.sum(axis=1))
            else:
                leaf.append(values[:, 0])
            offset += t.node_count
        self.roots = np.asarray(roots, dtype=np.int64)
        self.left = np.ascontiguousarray(np.concatenate(left), dtype=np.int64)
        self.right = np.ascontiguousarray(np.concatenate(right), dtype=np.int64)
        self.feature = np.ascontiguousarray(np.concatenate(feature), dtype=np.int64)
        self.threshold = np.ascontiguousarray(np.concatenate(threshold), dtype=np.float64)
        self.leaf = np.ascontiguousarray(np.concatenate(leaf), dtype=np.float64)

    def _args(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        return X, (X, X.shape[0], X.shape[1], self.roots, len(self.roots), self.left,
                   self.right, self.feature, self.threshold, self.leaf)

    def predict_leq(self, X):
        """One prediction with '<=' (scikit-learn's rule)."""
        X, args = self._args(X)
        out = np.empty(X.shape[0])
        _lib().predict_leq(*args, out)
        return out

    def predict_avg(self, X, return_second=False):
        """The exact average; optionally the number of (record, tree) pairs traversed twice."""
        X, args = self._args(X)
        out = np.empty(X.shape[0])
        second = ctypes.c_int64(0)
        _lib().predict_avg(*args, out, ctypes.byref(second))
        return (out, second.value) if return_second else out
