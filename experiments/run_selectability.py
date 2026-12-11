"""
Experiment E9: can a user learn which operator is better, where one is?

  python run_selectability.py

In processes where one operator is systematically better (E6's skewed and interaction
processes, E8's skewed linear cells), every replicate trains on 100 records at unconstrained
depth and is scored on 50,000 fresh records under: the exact average; '<=' and '<' fixed; the
operator selected by 5-fold cross-validation on the training records (validation predictions
of both operators pooled over the folds, the operator with the better score); and a skew rule,
'<' when the lattice feature's sample skewness is positive (small values common), '<='
otherwise, the direction E8 found for most learners (so on E8's own cells the rule is not
tested out of sample). 500 replicates per process and estimator.

Results go to <results-dir>/raw/selectability/; reused when configuration and code are unchanged.
"""

import common  # sets the thread limits, must come first

# pylint: disable=wrong-import-position
import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import skew

import config
import core
import run_curvature
import run_robustness
from run_synthetic import CLASSES, seeds

FORMAT_VERSION = 1
CODE_FILES = ["core.py", "synthetic.py", "run_synthetic.py", "run_robustness.py",
              "run_curvature.py", "run_selectability.py"]
N_TRAIN, N_REP = 100, 500
PROCESSES = {  # name: generator(n, is_classification, random_state)
    "skewed": lambda n, c, s: run_robustness.generate(
        n, "classification" if c else "regression", 0.5, 1, "skewed", s),
    "interaction": lambda n, c, s: run_robustness.generate(
        n, "classification" if c else "regression", 0.5, 1, "interaction", s),
    "low_linear": lambda n, c, s: run_curvature.generate(n, c, "low", "linear", s),
    "high_linear": lambda n, c, s: run_curvature.generate(n, c, "high", "linear", s),
}


def _score(y, pred, is_classification):
    if is_classification:
        return -float(np.mean((pred - y) ** 2))
    return core.score(y, pred, False)


def replicate(estimator, process, rep, n_test, n_estimators):
    """One training set: the rules' population scores."""
    is_classification = config.IS_CLASSIFICATION[estimator]
    train_seed, test_seed = seeds({"estimator": f"select_{estimator}_{process}",
                                   "domain_size": 11, "depth": None, "n_train": N_TRAIN}, rep)
    make = PROCESSES[process]
    X, y = make(N_TRAIN, is_classification, train_seed)
    X_test, y_test = make(n_test, is_classification, test_seed)
    kwargs = {"n_estimators": n_estimators} if config.IS_FOREST[estimator] else {}

    def predictions(X_fit, y_fit, X_eval):
        model = CLASSES[estimator](random_state=config.RANDOM_SEED, **kwargs).fit(X_fit, y_fit)
        trees = model.estimators_ if config.IS_FOREST[estimator] else [model]
        return core.tree_predictions(trees, X_eval, is_classification).mean(axis=1)

    # cross-validated choice: validation predictions of both operators, pooled over the folds
    cv_pred = np.zeros((2, N_TRAIN))
    for inner_train, inner_val in core._inner_splits(X, y, is_classification):  # pylint: disable=protected-access
        cv_pred[:, inner_val] = predictions(X[inner_train], y[inner_train], X[inner_val])
    cv_scores = [_score(y, cv_pred[op], is_classification) for op in (0, 1)]
    cv_choice = int(cv_scores[1] > cv_scores[0])  # 0: '<=', 1: '<'; '<=' on a tie
    skew_choice = int(skew(X[:, -1]) > 0)

    leq, lt = predictions(X, y, X_test)
    scores = {"s_leq": _score(y_test, leq, is_classification),
              "s_lt": _score(y_test, lt, is_classification),
              "s_avg": _score(y_test, (leq + lt) / 2, is_classification)}
    scores["s_cv"] = scores["s_lt"] if cv_choice else scores["s_leq"]
    scores["s_skew"] = scores["s_lt"] if skew_choice else scores["s_leq"]
    return {"rep": rep, "cv_choice": cv_choice, "skew_choice": skew_choice,
            "cv_tie": int(cv_scores[0] == cv_scores[1]), **scores}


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
    n_rep = smoke.get("synth_n_replicates", N_REP)
    n_estimators = smoke.get("synth_n_estimators", config.SYNTH_N_ESTIMATORS)
    out_dir = os.path.join(args.results_dir, "raw", "selectability")
    os.makedirs(out_dir, exist_ok=True)
    manifest_log = common.RunManifest(args.results_dir, "selectability", vars(args), CODE_FILES)
    for estimator in config.ESTIMATORS:
        for process in PROCESSES:
            item = f"{estimator}_{process}"
            path = os.path.join(out_dir, f"{item}.csv")
            chash = common.config_hash({"format": FORMAT_VERSION,
                                        "code": common.code_hash(CODE_FILES), "cell": item,
                                        "n_test": n_test, "n_rep": n_rep,
                                        "seed": config.RANDOM_SEED,
                                        "n_estimators": n_estimators})
            if (os.path.exists(path)
                    and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash):
                manifest_log.record(f"selectability/{item}", reused=True)
                continue
            start = time.time()
            frame = pd.DataFrame(Parallel(n_jobs=args.jobs, backend="loky")(
                delayed(replicate)(estimator, process, rep, n_test, n_estimators)
                for rep in range(n_rep)))
            for column, value in [("process", process), ("estimator", estimator),
                                  ("config_hash", chash)]:
                frame.insert(0, column, value)
            tmp = common.atomic_path(path)
            frame.to_csv(tmp, index=False)
            os.replace(tmp, path)
            manifest_log.record(f"selectability/{item}", reused=False)
            print(f"selectability/{item}: {n_rep} replicates, {time.time() - start:.0f}s",
                  flush=True)
    manifest_log.finish()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
