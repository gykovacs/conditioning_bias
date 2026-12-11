"""
Experiment E6: robustness of the risk, and a yardstick for it.

  python run_robustness.py synthetic     data-generating process variants, with seed stakes
  python run_robustness.py seed          seed stakes of the final models of E1 (main pool)

synthetic. Final models trained on 100 records at unconstrained depth, 1,000 independent
replicates each, scored on 50,000 fresh records, as in E2. The configurations vary the share
of the signal variance carried by the lattice feature, the number of lattice features and the
form of the signal; the default configuration is E2's own (same generator, same random
streams), so its operator results reproduce E2's. Every replicate also fits the same model with
another random seed on the same training set and scores it under '<=', which gives the seed
stake |s(seed) - s(other seed)| of the same final model; and, for classification, the accuracy
of the hard decisions of each rule, with the share of exact ties of the averaged probability.

seed. For every final model of E1 (main pool, 100 splits), the same model refitted with
another random seed at the depth selected in E1, scored under '<=' on the same held-out
records.

Results go to <results-dir>/raw/robustness/; one file per unit of work, reused when its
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
import synthetic
from run_synthetic import CLASSES, config_key, seeds

FORMAT_VERSION = 1
CODE_FILES = ["core.py", "synthetic.py", "datasets.py", "run_synthetic.py",
              "run_robustness.py"]
OTHER_SEED = config.RANDOM_SEED + 1
N_TRAIN, DOMAIN = 100, 11
VARIANTS = [
    # (lattice share of the signal variance, number of lattice features, form); None: E2's
    (None, 1, "additive"),
    (0.10, 1, "additive"), (0.25, 1, "additive"), (0.50, 1, "additive"),
    (0.75, 1, "additive"),
    (0.50, 3, "additive"),
    (0.50, 1, "interaction"),
    # asymmetric: a skewed count feature entering through a monotone, non-linear link
    (0.50, 1, "skewed"),
    # E2's process, but with the depth selected by nested cross-validation, as on real data
    (None, 1, "cvdepth"),
]
SKEW = 0.7  # P(lattice value k) proportional to SKEW ** k


# ------------------------------------------------------------------------------------------
# data-generating process variants
def generate(n_samples, task, share, n_lattice, form, random_state):
    """
    Three standard-normal features and n_lattice features on {0, ..., DOMAIN - 1}. The
    lattice term is the sum of the centred lattice features ('additive'), or that sum times
    (1 + x_0) ('interaction', non-additive); it is scaled so that it carries the given share of
    the variance of the signal. Gaussian noise as in E2; classification thresholds the centred
    noisy signal at 0. share None is E2's own process.
    """
    is_classification = task == "classification"
    if share is None:
        make = synthetic.make_classification if is_classification else synthetic.make_regression
        return make(n_samples, domain_size=DOMAIN, random_state=random_state)
    rng = np.random.RandomState(random_state)
    X_cont = rng.normal(size=(n_samples, synthetic.N_CONTINUOUS))
    levels = np.arange(DOMAIN) * 1.0
    if form == "skewed":
        probs = SKEW ** levels / np.sum(SKEW ** levels)
        X_lat = rng.choice(levels, size=(n_samples, n_lattice), p=probs)
        link = np.sqrt(levels)
        mean, var = np.sum(probs * link), np.sum(probs * (link - np.sum(probs * link)) ** 2)
        lattice = (np.sqrt(X_lat) - mean).sum(axis=1)
        var_lattice = n_lattice * var
    else:
        X_lat = rng.choice(levels, size=(n_samples, n_lattice))
        lattice = (X_lat - levels.mean()).sum(axis=1)
        var_lattice = n_lattice * (DOMAIN ** 2 - 1) / 12.0
    if form == "interaction":
        lattice = lattice * (1.0 + X_cont[:, 0])
        var_lattice *= 2.0  # E[(1 + x_0)^2] = 2
    var_cont = float(synthetic.N_CONTINUOUS)
    scale = np.sqrt(share / (1.0 - share) * var_cont / var_lattice)
    signal = X_cont.sum(axis=1) + scale * lattice
    signal += rng.normal(scale=synthetic.NOISE_STD, size=n_samples)
    X = np.column_stack([X_cont, X_lat])
    if is_classification:
        return X, (signal > 0).astype(int)
    return X, signal


def variant_key(estimator, share, n_lattice, form):
    """E2's configuration name for the default, so that the random streams are E2's."""
    base = config_key({"estimator": estimator, "domain_size": DOMAIN, "depth": None,
                       "n_train": N_TRAIN})
    if share is None:
        return base if form == "additive" else f"{base}_{form}"
    return f"{base}_share{int(round(share * 100))}_k{n_lattice}_{form}"


def _score(y, pred, is_classification):
    if is_classification:
        return -float(np.mean((pred - y) ** 2))  # the negated Brier score, as in E2
    return core.score(y, pred, False)


def _decisions(pred):
    """scikit-learn's decision: the first class with the largest probability (0 on a tie)."""
    return (pred > 0.5).astype(int)


def _cv_depth(estimator, X_train, y_train, is_classification):
    """The depth E1's nested selection picks: best mean score of the two operators."""
    scores = {d: [] for d in config.MAX_DEPTH_GRID}
    for inner_train, inner_val in core._inner_splits(X_train, y_train, is_classification):  # pylint: disable=protected-access
        for depth in config.MAX_DEPTH_GRID:
            trees = core.fit(estimator, X_train[inner_train], y_train[inner_train], depth)
            preds = core.tree_predictions(trees, X_train[inner_val], is_classification).mean(
                axis=1)
            scores[depth].append(np.mean([core.score(y_train[inner_val], preds[op],
                                                     is_classification) for op in (0, 1)]))
    return max(config.MAX_DEPTH_GRID, key=lambda d: np.mean(scores[d]))


def synthetic_replicate(estimator, share, n_lattice, form, rep, n_test, n_estimators):
    """One final model of a variant: both operators, the averages, and the other seed."""
    is_classification = config.IS_CLASSIFICATION[estimator]
    task = "classification" if is_classification else "regression"
    cfg = {"estimator": estimator, "domain_size": DOMAIN, "depth": None, "n_train": N_TRAIN}
    if share is None:
        train_seed, test_seed = seeds(cfg, rep)  # E2's data, also for the cvdepth variant
    else:
        train_seed, test_seed = seeds({**cfg, "estimator": variant_key(estimator, share,
                                                                       n_lattice, form)}, rep)
    X_train, y_train = generate(N_TRAIN, task, share, n_lattice, form, train_seed)
    X_test, y_test = generate(n_test, task, share, n_lattice, form, test_seed)

    kwargs = {"n_estimators": n_estimators} if config.IS_FOREST[estimator] else {}
    row = {"rep": rep}
    depth = None
    if form == "cvdepth":
        depth = _cv_depth(estimator, X_train, y_train, is_classification)
        row["depth"] = -1 if depth is None else depth
    preds = {}
    for name, seed in [("", config.RANDOM_SEED), ("seed2_", OTHER_SEED)]:
        model = CLASSES[estimator](max_depth=depth, random_state=seed, **kwargs).fit(
            X_train, y_train)
        trees = model.estimators_ if config.IS_FOREST[estimator] else [model]
        per_tree = core.tree_predictions(trees, X_test, is_classification)
        preds[name + "leq"] = per_tree[0].mean(axis=0)
        if not name:
            preds["lt"] = per_tree[1].mean(axis=0)
            preds["avg_full"] = (preds["leq"] + preds["lt"]) / 2
    row["share_changed"] = float(np.mean(preds["leq"] != preds["lt"]))
    for key, pred in preds.items():
        row[f"s_{key}"] = _score(y_test, pred, is_classification)
        if is_classification:
            row[f"acc_{key}"] = float(np.mean(_decisions(pred) == y_test))
    if is_classification:
        row["n_flipped"] = int(np.sum(_decisions(preds["leq"]) != _decisions(preds["lt"])))
        row["n_avg_tie"] = int(np.sum(preds["avg_full"] == 0.5))
        row["n_avg_tie_flipped"] = int(np.sum(
            (preds["avg_full"] == 0.5)
            & (_decisions(preds["leq"]) != _decisions(preds["lt"]))))
    return row


def run_synthetic(args, manifest_log):
    """The variants of the data-generating process, with seed stakes."""
    smoke = config.SMOKE if args.smoke else {}
    n_test = smoke.get("synth_n_test", config.SYNTH_N_TEST)
    n_rep = smoke.get("synth_n_replicates_tail", config.SYNTH_N_REPLICATES_TAIL)
    n_estimators = smoke.get("synth_n_estimators", config.SYNTH_N_ESTIMATORS)
    out_dir = os.path.join(args.results_dir, "raw", "robustness", "synthetic")
    estimators = args.estimators.split(",") if args.estimators else config.ESTIMATORS
    for estimator in estimators:
        for share, n_lattice, form in VARIANTS:
            key = variant_key(estimator, share, n_lattice, form)
            path = os.path.join(out_dir, f"{key}.csv")
            chash = common.config_hash({
                "format": FORMAT_VERSION, "code": common.code_hash(CODE_FILES),
                "variant": [estimator, share, n_lattice, form], "n_test": n_test,
                "n_rep": n_rep, "seed": config.RANDOM_SEED, "other_seed": OTHER_SEED,
                "n_estimators": n_estimators if config.IS_FOREST[estimator] else None})
            item = f"robustness/synthetic/{key}"
            if (os.path.exists(path)
                    and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash):
                print(f"{item}: up to date", flush=True)
                manifest_log.record(item, reused=True)
                continue
            start = time.time()
            rows = Parallel(n_jobs=args.jobs, backend="loky")(
                delayed(synthetic_replicate)(estimator, share, n_lattice, form, rep, n_test,
                                             n_estimators)
                for rep in range(n_rep))
            frame = pd.DataFrame(rows)
            for column, value in [("form", form), ("n_lattice", n_lattice),
                                  ("share", "" if share is None else share),
                                  ("estimator", estimator), ("config", key),
                                  ("config_hash", chash)]:
                frame.insert(0, column, value)
            os.makedirs(out_dir, exist_ok=True)
            tmp = common.atomic_path(path)
            frame.to_csv(tmp, index=False)
            os.replace(tmp, path)
            manifest_log.record(item, reused=False)
            print(f"{item}: {n_rep} replicates, {time.time() - start:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------
# seed stakes of the real-data final models
def seed_fold(estimator, X, y, train_idx, test_idx, depth):
    """The final model of one E1 split, refitted with the other seed, predicted under '<='."""
    is_classification = config.IS_CLASSIFICATION[estimator]
    model = core.SKLEARN_CLASSES[estimator](
        max_depth=None if depth < 0 else int(depth), min_samples_leaf=1,
        random_state=OTHER_SEED).fit(X[train_idx], y[train_idx])
    trees = model.estimators_ if config.IS_FOREST[estimator] else [model]
    return core.tree_predictions(trees, X[test_idx], is_classification)[0].mean(axis=0)


def run_seed(args, manifest_log):
    """Seed stakes of the final models of E1, main pool."""
    out_dir = os.path.join(args.results_dir, "raw", "robustness", "seed")
    raw_dir = os.path.join(args.results_dir, "raw", "real", "main")
    manifest = datasets.pool("main")
    if args.smoke:
        manifest = manifest.groupby("task", sort=False).head(config.SMOKE["datasets_per_task"])
    for _, row in manifest.iterrows():
        X = y = None
        for estimator in config.TASK_ESTIMATORS[row["task"]]:
            if args.estimators and estimator not in args.estimators.split(","):
                continue
            raw_path = os.path.join(raw_dir, f"{estimator}__{row['name']}.npz")
            with np.load(raw_path) as raw:
                e1_hash = str(raw["config_hash"])
                depths = raw["s_depth"]
                i_split, i_index = raw["i_split"], raw["i_index"]
                i_y, p_leq, p_lt = raw["i_y"], raw["i_p_leq"], raw["i_p_lt"]
            path = os.path.join(out_dir, f"{estimator}__{row['name']}.csv")
            chash = common.config_hash({"format": FORMAT_VERSION,
                                        "code": common.code_hash(CODE_FILES),
                                        "e1": e1_hash, "other_seed": OTHER_SEED})
            item = f"robustness/seed/{estimator}/{row['name']}"
            if os.path.exists(path) and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash:
                print(f"{item}: up to date", flush=True)
                manifest_log.record(item, reused=True)
                continue
            if X is None:
                X, y = datasets.load_dataset(row)
            start = time.time()
            splits = core.outer_splits(estimator, X, y, len(depths))
            other = Parallel(n_jobs=args.jobs, backend="loky")(
                delayed(seed_fold)(estimator, X, y, train, test, depths[k])
                for k, (train, test) in enumerate(splits))
            is_classification = config.IS_CLASSIFICATION[estimator]
            rows = []
            for k, (_, test) in enumerate(splits):
                mask = i_split == k
                assert np.array_equal(i_index[mask], test), item  # the same held-out records
                yk = i_y[mask]
                score = (lambda p, yk=yk: 1.0 - float(np.mean((p - yk) ** 2))) \
                    if is_classification else (lambda p, yk=yk: core.score(yk, p, False))
                rows.append({"split": k, "depth": int(depths[k]),
                             "s_leq": score(p_leq[mask]), "s_lt": score(p_lt[mask]),
                             "s_seed2_leq": score(other[k])})
            frame = pd.DataFrame(rows)
            frame.insert(0, "name", row["name"])
            frame.insert(0, "estimator", estimator)
            frame.insert(0, "config_hash", chash)
            os.makedirs(out_dir, exist_ok=True)
            tmp = common.atomic_path(path)
            frame.to_csv(tmp, index=False)
            os.replace(tmp, path)
            manifest_log.record(item, reused=False)
            print(f"{item}: {len(depths)} splits, {time.time() - start:.0f}s", flush=True)


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["synthetic", "seed"])
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    parser.add_argument("--jobs", type=int, default=common.default_jobs())
    parser.add_argument("--estimators", default=None, help="comma-separated, default all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    manifest_log = common.RunManifest(args.results_dir, f"robustness_{args.stage}", vars(args),
                                      CODE_FILES)
    print(f"robustness {args.stage}: {args.jobs} worker processes -> {args.results_dir}",
          flush=True)
    {"synthetic": run_synthetic, "seed": run_seed}[args.stage](args, manifest_log)
    manifest_log.finish()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
