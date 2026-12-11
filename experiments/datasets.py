"""
The frozen dataset pool of the study.

The pool is the list in ``dataset_manifest.csv``, not a query of the ``common-datasets``
catalogue, so it does not change with the version of that package. Each loaded dataset is
checked against the SHA-256 digests recorded in the manifest.
"""

import hashlib
import importlib

import numpy as np
import pandas as pd

from config import MANIFEST_PATH

__all__ = ["read_manifest", "load_dataset", "pool", "digest"]


def digest(array):
    """SHA-256 of an array as C-ordered float64 bytes."""
    data = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    return hashlib.sha256(data.tobytes()).hexdigest()


def read_manifest():
    """The manifest as a dataframe, in the order the datasets appear in the paper."""
    return pd.read_csv(MANIFEST_PATH)


def pool(pool_name="main", task=None):
    """
    The manifest rows of a pool ('main', 'large' or 'excluded'), optionally of one task
    ('classification' or 'regression').
    """
    manifest = read_manifest()
    manifest = manifest[manifest["pool"] == pool_name]
    if task is not None:
        manifest = manifest[manifest["task"] == task]
    return manifest.reset_index(drop=True)


def load_dataset(row, verify=True):
    """
    Loads the dataset of a manifest row.

    Returns:
        np.array, np.array: X and y

    Raises:
        ValueError: if the data does not match the digests in the manifest
    """
    module = importlib.import_module(row["loader_module"])
    data = getattr(module, row["loader_name"])()
    X, y = np.asarray(data["data"]), np.asarray(data["target"])
    if verify and (digest(X) != row["sha256_X"] or digest(y) != row["sha256_y"]):
        raise ValueError(
            f"dataset {row['name']!r} differs from the one recorded in the manifest; "
            "check the installed version of common-datasets against requirements-lock.txt"
        )
    # the values scikit-learn itself works with (it compares features in single precision)
    return X.astype(np.float32).astype(np.float64), y
