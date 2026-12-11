"""
Experiment E10: does retraining on recoded features reproduce the other operator?

  python run_retrain.py

Proposition 1 says that a mid-point learner trained on the features coded the other way round,
x -> -x, grows the mirrored tree, so that it predicts -x under '<=' as the original tree predicts
x under '<', up to the order in which equally good splits are chosen and up to rounding. In the
default population process (lattice size 11, 100 training records), every replicate fits one
model to X and one, with the same random state, to -X, and compares on 50,000 fresh records the
retrained model under '<=' with the original under '<': the share of records on which they
differ, and the difference of their scores, next to the same quantities for '<=' against '<' of
the original model (the operator stake). It also scores the average over the two codings, the
original and the retrained model under the same operator, which Proposition 1 makes the exact
average of the operators, next to that exact average itself and the average of all four
predictions. Depth 3 and unconstrained; 500 replicates. Finally, for single trees at
unconstrained depth, whether averaging over random seeds makes the retrained trees the mirror
of the original ones in distribution (seed_replicate).

Results go to <results-dir>/raw/retrain/; reused when configuration and code are unchanged.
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
from run_synthetic import CLASSES, seeds

FORMAT_VERSION = 3
CODE_FILES = ["core.py", "synthetic.py", "run_synthetic.py", "run_retrain.py"]
N_TRAIN, DOMAIN, N_REP = 100, 11, 500
DEPTHS = {"d3": 3, "dinf": None}
N_SEEDS, N_REP_SEEDS = 100, 200  # the seed-averaged comparison: single trees, unconstrained


def _predict_signed(tree, X, signs, op):
    """
    A tree fitted to the features times signs, mapped back to the original coordinates and
    evaluated there under op: on a flipped feature, '<=' in the original coordinates is '<' in
    the coded ones. Its thresholds are the mid-points of the original values, but the training
    scan ran in the direction the signs give, which decides ties between equally good
    thresholds of a feature (and rounding) by that direction.
    """
    t = tree.tree_
    X_coded = (X * signs).astype(np.float32).astype(np.float64)  # as scikit-learn compares
    leq_coded = (signs > 0) if op == "<=" else (signs < 0)
    node = np.zeros(len(X), dtype=np.int64)
    while True:
        idx = np.where(t.children_left[node] != -1)[0]
        if len(idx) == 0:
            break
        at = node[idx]
        feature = t.feature[at]
        value, threshold = X_coded[idx, feature], t.threshold[at]
        left = np.where(leq_coded[feature], value <= threshold, value < threshold)
        node[idx] = np.where(left, t.children_left[at], t.children_right[at])
    leaf = t.value[node][:, 0, :]
    return leaf[:, 1] / leaf.sum(axis=1) if leaf.shape[1] == 2 else leaf[:, 0]


def seed_replicate(estimator, rep, n_test):
    """
    Proposition 1 in distribution. Equally good splits broken at random, independently of the
    coding, make the trees grown on the recoded data distributed as the mirrors of the trees
    grown on the original data, so that their averages over the random draws coincide. Two
    randomizations, N_SEEDS single trees each (unconstrained): 'feat', scikit-learn's seeds,
    which draw the order of the features and so break ties between features at random, but
    ties between the thresholds of a feature by the direction of the scan; 'dir', in addition a
    random direction of every feature (the tree fitted to randomly sign-flipped features and
    mapped back). For 1 and N_SEEDS trees: the average of the trees retrained on -X under '<='
    against the average of the original trees under '<', next to an average of N_SEEDS
    independent original trees under '<' (the Monte Carlo floor) and the stake.
    """
    is_classification = config.IS_CLASSIFICATION[estimator]
    make = synthetic.make_classification if is_classification else synthetic.make_regression
    train_seed, test_seed = seeds({"estimator": f"retrain_seeds_{estimator}",
                                   "domain_size": DOMAIN, "depth": None, "n_train": N_TRAIN}, rep)
    X, y = make(N_TRAIN, domain_size=DOMAIN, random_state=train_seed)
    X_test, y_test = make(n_test, domain_size=DOMAIN, random_state=test_seed)

    def score(pred):
        return (-float(np.mean((pred - y_test) ** 2)) if is_classification
                else core.score(y_test, pred, False))

    def ensemble(sign, op, draws, random_direction):
        preds = []
        for k in draws:
            signs = (np.random.RandomState(config.RANDOM_SEED + k).choice(
                [-1.0, 1.0], X.shape[1]) if random_direction else np.ones(X.shape[1]))
            tree = CLASSES[estimator](max_depth=None, random_state=k).fit(sign * X * signs, y)
            preds.append(_predict_signed(tree, sign * X_test, signs, op))
        return np.array(preds)

    row = {"rep": rep}
    for name, random_direction in [("feat", False), ("dir", True)]:
        draws = range(N_SEEDS)
        original_lt = ensemble(1.0, "<", draws, random_direction)
        original_leq = ensemble(1.0, "<=", draws, random_direction)
        retrained = ensemble(-1.0, "<=", range(N_SEEDS, 2 * N_SEEDS), random_direction)
        other = ensemble(1.0, "<", range(2 * N_SEEDS, 3 * N_SEEDS), random_direction)
        for k in (1, N_SEEDS):
            s_lt = score(original_lt[:k].mean(axis=0))
            row[f"{name}_k{k}_retrain_gap"] = abs(score(retrained[:k].mean(axis=0)) - s_lt)
            row[f"{name}_k{k}_seed_gap"] = abs(score(other[:k].mean(axis=0)) - s_lt)
            row[f"{name}_k{k}_stake"] = abs(score(original_leq[:k].mean(axis=0)) - s_lt)
    return row


def replicate(estimator, depth, rep, n_test, n_estimators):
    """One training set: the original model and the model retrained on the negated features."""
    is_classification = config.IS_CLASSIFICATION[estimator]
    make = synthetic.make_classification if is_classification else synthetic.make_regression
    train_seed, test_seed = seeds({"estimator": f"retrain_{estimator}", "domain_size": DOMAIN,
                                   "depth": depth, "n_train": N_TRAIN}, rep)
    X, y = make(N_TRAIN, domain_size=DOMAIN, random_state=train_seed)
    X_test, y_test = make(n_test, domain_size=DOMAIN, random_state=test_seed)
    kwargs = {"n_estimators": n_estimators} if config.IS_FOREST[estimator] else {}

    def fit(features):
        model = CLASSES[estimator](max_depth=depth, random_state=config.RANDOM_SEED,
                                   **kwargs).fit(features, y)
        return model.estimators_ if config.IS_FOREST[estimator] else [model]

    leq, lt = core.tree_predictions(fit(X), X_test, is_classification).mean(axis=1)
    g_leq, g_lt = core.tree_predictions(fit(-X), -X_test, is_classification).mean(axis=1)
    retrained = g_leq

    def score(pred):
        return (-float(np.mean((pred - y_test) ** 2)) if is_classification
                else core.score(y_test, pred, False))
    differ = ~np.isclose(retrained, lt, rtol=0.0, atol=1e-12)
    return {"rep": rep, "share_op_differ": float(np.mean(leq != lt)),
            "share_retrain_differ": float(np.mean(differ)), "s_leq": score(leq),
            "s_lt": score(lt), "s_retrain": score(retrained), "s_retrain_lt": score(g_lt),
            "s_avg": score((leq + lt) / 2), "s_coding_lt": score((lt + g_lt) / 2),
            "s_coding_leq": score((leq + g_leq) / 2),
            "s_four": score((leq + lt + g_leq + g_lt) / 4)}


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
    out_dir = os.path.join(args.results_dir, "raw", "retrain")
    os.makedirs(out_dir, exist_ok=True)
    manifest_log = common.RunManifest(args.results_dir, "retrain", vars(args), CODE_FILES)
    for estimator in config.ESTIMATORS:
        for tag, depth in DEPTHS.items():
            item = f"{estimator}_{tag}"
            path = os.path.join(out_dir, f"{item}.csv")
            chash = common.config_hash({"format": FORMAT_VERSION,
                                        "code": common.code_hash(CODE_FILES), "cell": item,
                                        "n_test": n_test, "n_rep": n_rep,
                                        "seed": config.RANDOM_SEED,
                                        "n_estimators": n_estimators})
            if (os.path.exists(path)
                    and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash):
                manifest_log.record(f"retrain/{item}", reused=True)
                continue
            start = time.time()
            frame = pd.DataFrame(Parallel(n_jobs=args.jobs, backend="loky")(
                delayed(replicate)(estimator, depth, rep, n_test, n_estimators)
                for rep in range(n_rep)))
            for column, value in [("depth", tag), ("estimator", estimator),
                                  ("config_hash", chash)]:
                frame.insert(0, column, value)
            tmp = common.atomic_path(path)
            frame.to_csv(tmp, index=False)
            os.replace(tmp, path)
            manifest_log.record(f"retrain/{item}", reused=False)
            print(f"retrain/{item}: {n_rep} replicates, {time.time() - start:.0f}s", flush=True)
    n_rep_seeds = smoke.get("synth_n_replicates", N_REP_SEEDS)
    for estimator in ["dtc", "dtr"]:
        item = f"seeds_{estimator}"
        path = os.path.join(out_dir, f"{item}.csv")
        chash = common.config_hash({"format": FORMAT_VERSION,
                                    "code": common.code_hash(CODE_FILES), "cell": item,
                                    "n_test": n_test, "n_rep": n_rep_seeds, "k": N_SEEDS})
        if os.path.exists(path) and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash:
            manifest_log.record(f"retrain/{item}", reused=True)
            continue
        start = time.time()
        frame = pd.DataFrame(Parallel(n_jobs=args.jobs, backend="loky")(
            delayed(seed_replicate)(estimator, rep, n_test) for rep in range(n_rep_seeds)))
        for column, value in [("estimator", estimator), ("config_hash", chash)]:
            frame.insert(0, column, value)
        tmp = common.atomic_path(path)
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
        manifest_log.record(f"retrain/{item}", reused=False)
        print(f"retrain/{item}: {n_rep_seeds} replicates, {time.time() - start:.0f}s", flush=True)
    manifest_log.finish()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
