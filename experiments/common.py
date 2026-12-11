"""
Shared plumbing of the run scripts: thread limits, atomic writes, the run manifest.
"""

import os

# one BLAS/OpenMP thread per worker process: parallelism is across splits only, so the
# results do not depend on the number of cores. Must be set before numpy is imported.
for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_var] = "1"

# pylint: disable=wrong-import-position
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version, PackageNotFoundError

import config

PACKAGES = ["numpy", "scipy", "scikit-learn", "pandas", "joblib", "matplotlib",
            "common-datasets", "conditioning_bias"]


def default_jobs():
    """Worker processes when --jobs is not given: all cores but two, at least one."""
    return max(1, (os.cpu_count() or 1) - 2)


def config_hash(payload):
    """A short, stable hash of a JSON-serialisable description of a computation."""
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def code_hash(files):
    """
    A short hash of the code a result depends on: the given files of experiments/, every
    module of the conditioning_bias package, and the versions of numpy and scikit-learn. It is
    part of the configuration hash of every result file, so changed code is never mistaken for
    an up-to-date result.
    """
    digest = hashlib.sha256()
    package_dir = os.path.join(config.REPO_DIR, "conditioning_bias")
    paths = [os.path.join(config.EXPERIMENTS_DIR, name) for name in files]
    paths += sorted(os.path.join(package_dir, name) for name in os.listdir(package_dir)
                    if name.endswith(".py"))
    for path in paths:
        with open(path, "rb") as file:
            digest.update(os.path.basename(path).encode() + b"\0" + file.read())
    for package in ["numpy", "scikit-learn"]:
        digest.update(f"{package}=={version(package)}".encode())
    return digest.hexdigest()[:16]


def atomic_path(path):
    """The temporary path to write before ``os.replace(tmp, path)``."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return f"{path}.tmp{os.getpid()}"


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=config.REPO_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    """Code version, package versions and platform of the current process."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        # the tree object of the staged files: identifies the code of an uncommitted run,
        # and equals the tree of the commit made from that index
        "git_staged_tree": _git("write-tree"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
    }


class RunManifest:
    """
    Records what produced the files of a results directory: written at the start of a run
    and completed at its end, as ``run_manifest_<stage>.json``.
    """

    def __init__(self, results_dir, stage, arguments, code_files=()):
        self.path = os.path.join(results_dir, "raw", f"run_manifest_{stage}.json")
        self.content = {
            "stage": stage,
            "arguments": arguments,
            "code_hash": code_hash(code_files),
            "config": {key: value for key, value in vars(config).items()
                       if key.isupper() and not key.endswith("_DIR") and key != "MANIFEST_PATH"},
            "environment": environment(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "finished": None,
            "computed": [],
            "reused": [],
        }
        self._write()

    def _write(self):
        tmp = atomic_path(self.path)
        with open(tmp, "w", encoding="utf-8") as file:
            json.dump(self.content, file, indent=2, default=str)
        os.replace(tmp, self.path)

    def record(self, item, reused):
        """
        Notes one unit of work as computed in this run or reused from an earlier one. A reused
        file was produced by code with the same code hash, recorded above, though possibly at
        a different git commit.
        """
        self.content["reused" if reused else "computed"].append(item)
        self._write()

    def finish(self):
        """Stamps the end of the run."""
        self.content["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._write()
