"""
Experiment E11: the population tail with the depth selected by the Brier score.

  python run_brier_depth.py

E6's cvdepth variant (E2's default process, 100 training records, 1,000 replicates, scored on
50,000 fresh records, same data and random streams) for the two classifiers, with the depth
selected by nested cross-validation on the mean Brier score of the two operators, the measure
the stake is measured with, instead of AUC. The final model is refitted at the selected depth
and scored under both operators and by the exact average.

Results go to <results-dir>/raw/brier_depth/; reused when configuration and code are unchanged.
"""

import common  # sets the thread limits, must come first

# pylint: disable=wrong-import-position
import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import config
import core
import synthetic
from run_synthetic import CLASSES, config_key, seeds

FORMAT_VERSION = 1
CODE_FILES = ["core.py", "synthetic.py", "run_synthetic.py", "run_brier_depth.py"]
N_TRAIN, DOMAIN = 100, 11
ESTIMATORS = ["dtc", "rfc"]


def _brier(y, pred):
    """The negated Brier score of the probability of the positive class."""
    return -float(np.mean((pred - y) ** 2))


def _cv_depth_brier(estimator, X_train, y_train):
    """The depth with the best mean Brier score of the two operators in the inner folds."""
    scores = {d: [] for d in config.MAX_DEPTH_GRID}
    for inner_train, inner_val in core._inner_splits(X_train, y_train, True):  # pylint: disable=protected-access
        for depth in config.MAX_DEPTH_GRID:
            trees = core.fit(estimator, X_train[inner_train], y_train[inner_train], depth)
            preds = core.tree_predictions(trees, X_train[inner_val], True).mean(axis=1)
            scores[depth].append(np.mean([_brier(y_train[inner_val], preds[op])
                                          for op in (0, 1)]))
    return max(config.MAX_DEPTH_GRID, key=lambda d: np.mean(scores[d]))


def replicate(estimator, rep, n_test, n_estimators):
    """One final model: the Brier-selected depth, both operators and the exact average."""
    cfg = {"estimator": estimator, "domain_size": DOMAIN, "depth": None, "n_train": N_TRAIN}
    train_seed, test_seed = seeds(cfg, rep)  # E2's data, as E6's cvdepth variant
    X_train, y_train = synthetic.make_classification(N_TRAIN, domain_size=DOMAIN,
                                                     random_state=train_seed)
    X_test, y_test = synthetic.make_classification(n_test, domain_size=DOMAIN,
                                                   random_state=test_seed)
    depth = _cv_depth_brier(estimator, X_train, y_train)
    kwargs = {"n_estimators": n_estimators} if config.IS_FOREST[estimator] else {}
    model = CLASSES[estimator](max_depth=depth, random_state=config.RANDOM_SEED,
                               **kwargs).fit(X_train, y_train)
    trees = model.estimators_ if config.IS_FOREST[estimator] else [model]
    leq, lt = core.tree_predictions(trees, X_test, True).mean(axis=1)
    return {"rep": rep, "depth": -1 if depth is None else int(depth),
            "share_changed": float(np.mean(leq != lt)), "s_leq": _brier(y_test, leq),
            "s_lt": _brier(y_test, lt), "s_avg": _brier(y_test, (leq + lt) / 2)}


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    parser.add_argument("--jobs", type=int, default=common.default_jobs())
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    smoke = config.SMOKE if args.smoke else {}
    n_test = smoke.get("synth_n_test", config.SYNTH_N_TEST)
    n_rep = smoke.get("synth_n_replicates_tail", config.SYNTH_N_REPLICATES_TAIL)
    n_estimators = smoke.get("synth_n_estimators", config.SYNTH_N_ESTIMATORS)
    out_dir = os.path.join(args.results_dir, "raw", "brier_depth")
    os.makedirs(out_dir, exist_ok=True)
    manifest_log = common.RunManifest(args.results_dir, "brier_depth", vars(args), CODE_FILES)
    for estimator in ESTIMATORS:
        key = config_key({"estimator": estimator, "domain_size": DOMAIN, "depth": None,
                          "n_train": N_TRAIN})
        path = os.path.join(out_dir, f"{key}.csv")
        chash = common.config_hash({"format": FORMAT_VERSION,
                                    "code": common.code_hash(CODE_FILES), "cell": key,
                                    "n_test": n_test, "n_rep": n_rep,
                                    "seed": config.RANDOM_SEED,
                                    "n_estimators": n_estimators
                                    if config.IS_FOREST[estimator] else None})
        if os.path.exists(path) and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash:
            manifest_log.record(f"brier_depth/{key}", reused=True)
            continue
        start = time.time()
        frame = pd.DataFrame(Parallel(n_jobs=args.jobs, backend="loky")(
            delayed(replicate)(estimator, rep, n_test, n_estimators) for rep in range(n_rep)))
        for column, value in [("estimator", estimator), ("config_hash", chash)]:
            frame.insert(0, column, value)
        tmp = common.atomic_path(path)
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
        manifest_log.record(f"brier_depth/{key}", reused=False)
        print(f"brier_depth/{key}: {n_rep} replicates, {time.time() - start:.0f}s", flush=True)
    manifest_log.finish()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
