"""
The synthetic experiment: independent replicates, each a final model fitted once to a fresh
training set and scored on a fresh test set of 50,000 records, so the score is the model's
population-level score and the replicates are independent.

  python run_synthetic.py

Configurations (config.synthetic_configs): domain size, depth and training-set size sweeps,
and a negative control in which the equidistant feature is continuous. Classification is scored by
the Brier score (primary) and AUC (secondary). Small training sets get
more replicates, since the tail of the risk is what they are for. One file per estimator and
configuration is written to <results-dir>/raw/synthetic/; existing files of the same
configuration and code are not recomputed.
"""

import common  # sets the thread limits, must come first

# pylint: disable=wrong-import-position
import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import config
import core
import synthetic

FORMAT_VERSION = 3
CODE_FILES = ["core.py", "synthetic.py", "run_synthetic.py"]
CLASSES = {
    "dtc": DecisionTreeClassifier, "rfc": RandomForestClassifier,
    "dtr": DecisionTreeRegressor, "rfr": RandomForestRegressor,
}


def config_key(cfg):
    """A stable name of a configuration, also used to derive its random streams."""
    depth = "inf" if cfg["depth"] is None else cfg["depth"]
    domain = "cont" if cfg["domain_size"] is None else cfg["domain_size"]
    return f"{cfg['estimator']}_m{domain}_d{depth}_n{cfg['n_train']}"


def seeds(cfg, rep):
    """
    Independent seeds for the training and the test set of a replicate. Derived from the
    configuration's name, the replicate index and the role, so no two configurations,
    replicates or roles share a stream.
    """
    entropy = int(common.config_hash(config_key(cfg)), 16)
    sequence = np.random.SeedSequence(entropy=[config.RANDOM_SEED, entropy, rep])
    train_seq, test_seq = sequence.spawn(2)
    return int(train_seq.generate_state(1)[0]), int(test_seq.generate_state(1)[0])


def replicate(cfg, rep, n_test, n_estimators):
    """One final model: fit once, score both operators and the averages on fresh data."""
    estimator = cfg["estimator"]
    is_classification = config.IS_CLASSIFICATION[estimator]
    generate = synthetic.make_classification if is_classification else synthetic.make_regression
    train_seed, test_seed = seeds(cfg, rep)
    X_train, y_train = generate(cfg["n_train"], domain_size=cfg["domain_size"],
                                random_state=train_seed)
    X_test, y_test = generate(n_test, domain_size=cfg["domain_size"], random_state=test_seed)

    kwargs = {"n_estimators": n_estimators} if config.IS_FOREST[estimator] else {}
    model = CLASSES[estimator](max_depth=cfg["depth"], random_state=config.RANDOM_SEED,
                               **kwargs).fit(X_train, y_train)
    trees = model.estimators_ if config.IS_FOREST[estimator] else [model]
    per_tree = core.tree_predictions(trees, X_test, is_classification)
    preds = {"leq": per_tree[0].mean(axis=0), "lt": per_tree[1].mean(axis=0)}
    preds["avg_full"] = (preds["leq"] + preds["lt"]) / 2
    if config.IS_FOREST[estimator]:
        n_half = len(trees) // 2
        preds["avg_half"] = (per_tree[0, :n_half].mean(axis=0)
                             + per_tree[1, n_half:].mean(axis=0)) / 2
    row = {"rep": rep, "share_changed": float(np.mean(preds["leq"] != preds["lt"]))}
    for key in ["leq", "lt", "avg_full", "avg_half"]:
        pred = preds.get(key)
        if is_classification:
            # primary: the negated Brier score; secondary: AUC
            row[f"s_{key}"] = np.nan if pred is None else -float(np.mean((pred - y_test) ** 2))
            row[f"a_{key}"] = np.nan if pred is None else core.score(y_test, pred, True)
        else:
            row[f"s_{key}"] = np.nan if pred is None else core.score(y_test, pred, False)
    if is_classification:
        row["n_flipped"] = int(np.sum((preds["leq"] > 0.5) != (preds["lt"] > 0.5)))
    return row


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    parser.add_argument("--jobs", type=int, default=common.default_jobs(),
                        help="worker processes; the results do not depend on it")
    parser.add_argument("--estimators", default=None, help="comma-separated, default all")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny configuration to exercise the code")
    args = parser.parse_args()

    smoke = config.SMOKE if args.smoke else {}
    n_test = smoke.get("synth_n_test", config.SYNTH_N_TEST)
    n_estimators = smoke.get("synth_n_estimators", config.SYNTH_N_ESTIMATORS)
    out_dir = os.path.join(args.results_dir, "raw", "synthetic")
    manifest_log = common.RunManifest(args.results_dir, "synthetic", vars(args), CODE_FILES)
    print(f"synthetic: {args.jobs} worker processes -> {args.results_dir}", flush=True)

    for cfg in config.synthetic_configs(args.smoke):
        if args.estimators and cfg["estimator"] not in args.estimators.split(","):
            continue
        tail = cfg["n_train"] <= config.SYNTH_TAIL_MAX_N_TRAIN and not cfg["control"]
        n_rep = (smoke.get("synth_n_replicates_tail", config.SYNTH_N_REPLICATES_TAIL) if tail
                 else smoke.get("synth_n_replicates", config.SYNTH_N_REPLICATES))
        key = config_key(cfg)
        path = os.path.join(out_dir, f"{key}.csv")
        chash = common.config_hash({
            "format": FORMAT_VERSION, "code": common.code_hash(CODE_FILES), "cfg": cfg,
            "n_test": n_test, "n_rep": n_rep, "seed": config.RANDOM_SEED,
            "n_estimators": n_estimators if config.IS_FOREST[cfg["estimator"]] else None})
        item = f"synthetic/{key}"
        if os.path.exists(path) and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash:
            print(f"{item}: up to date", flush=True)
            manifest_log.record(item, reused=True)
            continue

        start = time.time()
        rows = Parallel(n_jobs=args.jobs, backend="loky")(
            delayed(replicate)(cfg, rep, n_test, n_estimators) for rep in range(n_rep))
        frame = pd.DataFrame(rows)
        for column in ["control", "n_train", "depth", "domain_size", "estimator"]:
            frame.insert(0, column, "" if cfg[column] is None else cfg[column])
        frame.insert(0, "config", key)
        frame.insert(0, "config_hash", chash)

        tmp = common.atomic_path(path)
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
        manifest_log.record(item, reused=False)
        print(f"{item}: {n_rep} replicates, {time.time() - start:.0f}s", flush=True)

    manifest_log.finish()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
