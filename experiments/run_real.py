"""
The real-data experiments.

  python run_real.py main [--pool main|large|excluded]   nested repeated holdout, stores the
                                                         predictions of every test record
  python run_real.py boosting                            gradient boosting (E5)

Results go to <results-dir>/raw/. One file is written per unit of work (estimator and dataset),
and a file that already exists for the same configuration and the same code is not recomputed,
so an interrupted run continues where it stopped.
"""

import common  # sets the thread limits, must come first

# pylint: disable=wrong-import-position
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import boosting
import config
import core
import datasets

FORMAT_VERSION = 2
CODE_FILES = ["core.py", "datasets.py"]


def _selected(manifest, args):
    if args.smoke:
        manifest = manifest.groupby("task", sort=False).head(config.SMOKE["datasets_per_task"])
    if args.datasets:
        manifest = manifest[manifest["name"].isin(args.datasets.split(","))]
    return manifest


def _existing_hash(path):
    if not os.path.exists(path):
        return None
    try:
        if path.endswith(".npz"):
            with np.load(path) as data:
                return str(data["config_hash"])
        return pd.read_csv(path, nrows=1)["config_hash"].iloc[0]
    except Exception:  # pylint: disable=broad-except
        return None  # unreadable or partial file: recompute


def _hash(payload, code_files=CODE_FILES):
    return common.config_hash({"format": FORMAT_VERSION, "code": common.code_hash(code_files),
                               "seed": config.RANDOM_SEED, **payload})


def run_main(args, manifest_log):
    """Experiment E1 (pool 'main'), E4 (pool 'large') and the excluded datasets."""
    n_repeats = args.repeats or (
        config.SMOKE["n_repeats"] if args.smoke
        else config.N_REPEATS if args.pool != "large" else config.N_REPEATS_LARGE)
    estimators = args.estimators.split(",") if args.estimators else config.ESTIMATORS
    out_dir = os.path.join(args.results_dir, "raw", "real", args.pool)

    for _, row in _selected(datasets.pool(args.pool), args).iterrows():
        X = y = None
        for estimator in config.TASK_ESTIMATORS[row["task"]]:
            if estimator not in estimators:
                continue
            path = os.path.join(out_dir, f"{estimator}__{row['name']}.npz")
            chash = _hash({"estimator": estimator, "n_repeats": n_repeats,
                           "grid": config.MAX_DEPTH_GRID, "train_size": config.TRAIN_SIZE,
                           "inner_folds": config.INNER_FOLDS,
                           "X": row["sha256_X"], "y": row["sha256_y"]})
            item = f"real/{args.pool}/{estimator}/{row['name']}"
            if _existing_hash(path) == chash:
                print(f"{item}: up to date", flush=True)
                manifest_log.record(item, reused=True)
                continue
            if X is None:
                X, y = datasets.load_dataset(row)

            start = time.time()
            splits = core.outer_splits(estimator, X, y, n_repeats)
            folds = Parallel(n_jobs=args.jobs, backend="loky")(
                delayed(core.nested_fold)(estimator, X, y, train, test)
                for train, test in splits)

            arrays = {"config_hash": np.array(chash), "estimator": np.array(estimator),
                      "name": np.array(row["name"]), "n_repeats": np.array(n_repeats)}
            arrays["i_split"] = np.concatenate(
                [np.full(len(fold["i_y"]), idx, dtype=np.int32)
                 for idx, fold in enumerate(folds)])
            for key in folds[0]:
                if key.startswith("i_"):
                    arrays[key] = np.concatenate([fold[key] for fold in folds])
                else:
                    arrays[key] = np.array([fold[key] for fold in folds])

            depth = core.modal_depth(arrays["s_depth"])
            arrays["d_modal_depth"] = np.array(depth)
            arrays["d_all_modal_counts"] = np.array(core.full_data_counts(estimator, X, y, depth))
            arrays["d_all_unc_counts"] = np.array(core.full_data_counts(estimator, X, y, -1))

            tmp = common.atomic_path(path)
            with open(tmp, "wb") as file:
                np.savez_compressed(file, **arrays)
            os.replace(tmp, path)
            manifest_log.record(item, reused=False)
            print(f"{item}: {n_repeats} splits, modal depth {depth}, "
                  f"{time.time() - start:.0f}s", flush=True)


def run_boosting(args, manifest_log):
    """Gradient boosting (E5): one CSV row per split and model."""
    stage = "boosting"
    n_splits = config.SMOKE["boosting_splits"] if args.smoke else config.BOOSTING_SPLITS
    out_dir = os.path.join(args.results_dir, "raw", stage)

    for _, row in _selected(datasets.pool("main"), args).iterrows():
        path = os.path.join(out_dir, f"{row['name']}.csv")
        chash = _hash({"stage": stage, "n_splits": n_splits, "depths": config.BOOSTING_DEPTHS,
                       "train_size": config.TRAIN_SIZE,
                       "X": row["sha256_X"], "y": row["sha256_y"]},
                      CODE_FILES + ["boosting.py"])
        item = f"{stage}/{row['name']}"
        if _existing_hash(path) == chash:
            print(f"{item}: up to date", flush=True)
            manifest_log.record(item, reused=True)
            continue

        start = time.time()
        X, y = datasets.load_dataset(row)
        first = config.TASK_ESTIMATORS[row["task"]][0]
        # the outer splits of the main experiment; the first n_splits of them
        splits = core.outer_splits(first, X, y, config.N_REPEATS)[:n_splits]
        folds = Parallel(n_jobs=args.jobs, backend="loky")(
            delayed(boosting.boosting_fold)(row["task"], X, y, train, test)
            for train, test in splits)
        frame = pd.DataFrame([dict(r, split=idx) for idx, fold in enumerate(folds) for r in fold])
        frame.insert(0, "task", row["task"])
        frame.insert(0, "name", row["name"])
        frame.insert(0, "config_hash", chash)

        tmp = common.atomic_path(path)
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
        manifest_log.record(item, reused=False)
        print(f"{item}: {n_splits} splits, {time.time() - start:.0f}s", flush=True)


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["main", "boosting"])
    parser.add_argument("--pool", choices=["main", "large", "excluded"], default="main")
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    parser.add_argument("--jobs", type=int, default=common.default_jobs(),
                        help="worker processes; the results do not depend on it")
    parser.add_argument("--repeats", type=int, default=None,
                        help="outer splits (default: 100, or 20 for the large pool)")
    parser.add_argument("--datasets", default=None, help="comma-separated names, default all")
    parser.add_argument("--estimators", default=None, help="comma-separated, default all")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny configuration to exercise the code")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning, module="common_datasets")
    stage = f"real_{args.pool}" if args.experiment == "main" else args.experiment
    manifest_log = common.RunManifest(args.results_dir, stage, vars(args), CODE_FILES)
    print(f"{stage}: {args.jobs} worker processes -> {args.results_dir}", flush=True)
    if args.experiment == "main":
        run_main(args, manifest_log)
    else:
        run_boosting(args, manifest_log)
    manifest_log.finish()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
