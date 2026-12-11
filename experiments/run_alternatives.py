"""
Experiment E7: alternatives to the exact average, and operator selection by the Brier score.

  python run_alternatives.py weighted     the E1 final models with count-weighted routing
  python run_alternatives.py selection    E1's nested selection, by the Brier score

weighted. Every final model of E1 (main and large pools) is refitted as in E1 (same split,
depth and seed, so the same model) and predicts its held-out records with count-weighted
routing: a record at a threshold is sent to both children, weighted by the training records
each received, as C4.5 routes a record with an unknown value. Any fixed weighting removes
the dependence on the operator; with a single tie on a record's path, equal weights would give
the exact average, but at every further tie the routes split again. A record is at a threshold
as everywhere in the study (conditioning_bias.is_tie), ties hidden by rounding included.

selection. For classification, E1's nested selection with the Brier score in place of AUC:
the depth with the best mean of the two operators' Brier scores, then the operator with the
better Brier score at that depth, so that the operator is selected by the measure the stake is
measured with. The final model is refitted at the selected depth and predicts the held-out
records under both operators.

Results go to <results-dir>/raw/alternatives/; one file per unit of work, reused when its
configuration and code are unchanged.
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
import datasets
from conditioning_bias import as_sklearn_values, is_tie

FORMAT_VERSION = 2  # 2: ties by is_tie, as in every other rule
CODE_FILES = ["core.py", "datasets.py", "run_alternatives.py"]


# ------------------------------------------------------------------------------------------
# count-weighted routing
def predict_weighted(tree, X, is_classification):
    """
    Predictions of a fitted scikit-learn tree with count-weighted routing at ties: a record
    at a node's threshold (is_tie) continues into both children, weighted by the shares of the
    node's training records (sample weights) that went left and right.
    """
    t = tree.tree_
    X = as_sklearn_values(X)
    if is_classification:
        leaf_value = t.value[:, 0, :] / t.value[:, 0, :].sum(axis=1, keepdims=True)
        leaf_value = leaf_value[:, 1]
    else:
        leaf_value = t.value[:, 0, 0]
    out = np.zeros(X.shape[0])
    stack = [(0, np.arange(X.shape[0]), np.ones(X.shape[0]))]
    while stack:
        node, rows, weight = stack.pop()
        if len(rows) == 0:
            continue
        left, right = t.children_left[node], t.children_right[node]
        if left < 0:
            out[rows] += weight * leaf_value[node]
            continue
        values, threshold = X[rows, t.feature[node]], t.threshold[node]
        tie = is_tie(values, threshold)
        to_left, to_right = (values <= threshold) & ~tie, (values > threshold) & ~tie
        share_left = t.weighted_n_node_samples[left] / t.weighted_n_node_samples[node]
        stack.append((left, np.concatenate([rows[to_left], rows[tie]]),
                      np.concatenate([weight[to_left], weight[tie] * share_left])))
        stack.append((right, np.concatenate([rows[to_right], rows[tie]]),
                      np.concatenate([weight[to_right], weight[tie] * (1.0 - share_left)])))
    return out


def weighted_fold(estimator, X, y, train_idx, test_idx, depth):
    """The final model of one E1 split, predicted with count-weighted routing."""
    is_classification = config.IS_CLASSIFICATION[estimator]
    trees = core.fit(estimator, X[train_idx], y[train_idx], None if depth < 0 else int(depth))
    return np.mean([predict_weighted(tree, X[test_idx], is_classification) for tree in trees],
                   axis=0)


def run_weighted(args, manifest_log):
    """Count-weighted routing on the final models of E1."""
    for pool in ["main", "large"]:
        out_dir = os.path.join(args.results_dir, "raw", "alternatives", "weighted", pool)
        raw_dir = os.path.join(args.results_dir, "raw", "real", pool)
        manifest = datasets.pool(pool)
        if args.smoke:
            manifest = manifest.groupby("task", sort=False).head(
                config.SMOKE["datasets_per_task"])
        for _, row in manifest.iterrows():
            X = y = None
            for estimator in config.TASK_ESTIMATORS[row["task"]]:
                raw_path = os.path.join(raw_dir, f"{estimator}__{row['name']}.npz")
                if not os.path.exists(raw_path):
                    continue
                with np.load(raw_path) as raw:
                    e1_hash = str(raw["config_hash"])
                    depths = raw["s_depth"]
                    i_split, i_index = raw["i_split"], raw["i_index"]
                path = os.path.join(out_dir, f"{estimator}__{row['name']}.npz")
                chash = common.config_hash({"format": FORMAT_VERSION,
                                            "code": common.code_hash(CODE_FILES),
                                            "e1": e1_hash})
                item = f"alternatives/weighted/{pool}/{estimator}/{row['name']}"
                if os.path.exists(path):
                    with np.load(path) as old:
                        if str(old["config_hash"]) == chash:
                            print(f"{item}: up to date", flush=True)
                            manifest_log.record(item, reused=True)
                            continue
                if X is None:
                    X, y = datasets.load_dataset(row)
                start = time.time()
                splits = core.outer_splits(estimator, X, y, len(depths))
                preds = Parallel(n_jobs=args.jobs, backend="loky")(
                    delayed(weighted_fold)(estimator, X, y, train, test, depths[k])
                    for k, (train, test) in enumerate(splits))
                for k, (_, test) in enumerate(splits):
                    assert np.array_equal(i_index[i_split == k], test), item
                os.makedirs(out_dir, exist_ok=True)
                tmp = common.atomic_path(path)
                with open(tmp, "wb") as file:
                    np.savez_compressed(file, config_hash=np.array(chash),
                                        i_p_weighted=np.concatenate(preds))
                os.replace(tmp, path)
                manifest_log.record(item, reused=False)
                print(f"{item}: {len(depths)} splits, {time.time() - start:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------
# operator selection by the Brier score
def _brier(y, p):
    return -float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def brier_fold(estimator, X, y, train_idx, test_idx):
    """E1's nested selection with the (negated) Brier score as the selection measure."""
    X_train, y_train = X[train_idx], y[train_idx]
    scores = {(d, op): [] for d in config.MAX_DEPTH_GRID for op in (0, 1)}
    for inner_train, inner_val in core._inner_splits(X_train, y_train, True):  # pylint: disable=protected-access
        for depth in config.MAX_DEPTH_GRID:
            trees = core.fit(estimator, X_train[inner_train], y_train[inner_train], depth)
            preds = core.tree_predictions(trees, X_train[inner_val], True).mean(axis=1)
            for op in (0, 1):
                scores[(depth, op)].append(_brier(y_train[inner_val], preds[op]))
    neutral = {d: (np.mean(scores[(d, 0)]) + np.mean(scores[(d, 1)])) / 2
               for d in config.MAX_DEPTH_GRID}
    best = max(config.MAX_DEPTH_GRID, key=neutral.get)
    inner_leq, inner_lt = np.mean(scores[(best, 0)]), np.mean(scores[(best, 1)])
    trees = core.fit(estimator, X_train, y_train, best)
    per_tree = core.tree_predictions(trees, X[test_idx], True)
    p_leq, p_lt = per_tree[0].mean(axis=0), per_tree[1].mean(axis=0)
    y_test = y[test_idx]
    return {"depth": -1 if best is None else int(best),
            "selected_lt": int(inner_lt > inner_leq), "inner_tie": int(inner_lt == inner_leq),
            "s_leq": 1.0 + _brier(y_test, p_leq), "s_lt": 1.0 + _brier(y_test, p_lt),
            "s_avg": 1.0 + _brier(y_test, (p_leq + p_lt) / 2)}


def run_selection(args, manifest_log):
    """E1's selection for classification, by the Brier score."""
    out_dir = os.path.join(args.results_dir, "raw", "alternatives", "selection")
    n_repeats = config.SMOKE["n_repeats"] if args.smoke else config.N_REPEATS
    manifest = datasets.pool("main", task="classification")
    if args.smoke:
        manifest = manifest.head(config.SMOKE["datasets_per_task"])
    for _, row in manifest.iterrows():
        X = y = None
        for estimator in config.TASK_ESTIMATORS["classification"]:
            path = os.path.join(out_dir, f"{estimator}__{row['name']}.csv")
            chash = common.config_hash({
                "format": FORMAT_VERSION, "code": common.code_hash(CODE_FILES),
                "estimator": estimator, "n_repeats": n_repeats, "grid": config.MAX_DEPTH_GRID,
                "seed": config.RANDOM_SEED, "X": row["sha256_X"], "y": row["sha256_y"]})
            item = f"alternatives/selection/{estimator}/{row['name']}"
            if os.path.exists(path) and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash:
                print(f"{item}: up to date", flush=True)
                manifest_log.record(item, reused=True)
                continue
            if X is None:
                X, y = datasets.load_dataset(row)
            start = time.time()
            splits = core.outer_splits(estimator, X, y, n_repeats)
            rows = Parallel(n_jobs=args.jobs, backend="loky")(
                delayed(brier_fold)(estimator, X, y, train, test) for train, test in splits)
            frame = pd.DataFrame(rows)
            frame.insert(0, "split", range(len(frame)))
            frame.insert(0, "name", row["name"])
            frame.insert(0, "estimator", estimator)
            frame.insert(0, "config_hash", chash)
            os.makedirs(out_dir, exist_ok=True)
            tmp = common.atomic_path(path)
            frame.to_csv(tmp, index=False)
            os.replace(tmp, path)
            manifest_log.record(item, reused=False)
            print(f"{item}: {n_repeats} splits, {time.time() - start:.0f}s", flush=True)


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["weighted", "selection"])
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    parser.add_argument("--jobs", type=int, default=common.default_jobs())
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    manifest_log = common.RunManifest(args.results_dir, f"alternatives_{args.stage}",
                                      vars(args), CODE_FILES)
    print(f"alternatives {args.stage}: {args.jobs} worker processes -> {args.results_dir}",
          flush=True)
    {"weighted": run_weighted, "selection": run_selection}[args.stage](args, manifest_log)
    manifest_log.finish()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
