"""
Experiment E8: what makes one operator systematically better?

  python run_curvature.py

The skewed process of E6 changes two things at once: the distribution of the lattice feature
(skewed) and the form of its effect (a concave link). Here they vary independently: uniform,
skewed towards small and skewed towards large values; concave, linear and convex links. Models
trained on 100 records at unconstrained depth, 1,000 replicates, scored on 50,000 fresh records,
as in E6. The lattice feature carries half of the signal variance. The convex link is the
reflection of the concave one, -sqrt(m - 1 - k), so reflecting the lattice and negating the
target maps (low, concave) to (high, convex), (low, linear) to (high, linear), (low, convex) to
(high, concave) and (uniform, concave) to (uniform, convex): the operator differences of such
pairs must be opposite, up to sampling error, which checks the code.

Results go to <results-dir>/raw/curvature/; reused when configuration and code are unchanged.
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

FORMAT_VERSION = 1
CODE_FILES = ["core.py", "synthetic.py", "run_synthetic.py", "run_curvature.py"]
N_TRAIN, DOMAIN, SHARE, SKEW = 100, 11, 0.5, 0.7
DISTRIBUTIONS = ["uniform", "low", "high"]
LINKS = ["concave", "linear", "convex"]


def probabilities(distribution):
    """P(k) on {0, ..., DOMAIN - 1}."""
    k = np.arange(DOMAIN)
    weights = {"uniform": np.ones(DOMAIN), "low": SKEW ** k,
               "high": SKEW ** (DOMAIN - 1 - k)}[distribution]
    return weights / weights.sum()


def link_values(link):
    """The effect of each lattice value, before centring and scaling."""
    k = np.arange(DOMAIN, dtype=float)
    return {"concave": np.sqrt(k), "linear": k, "convex": -np.sqrt(DOMAIN - 1 - k)}[link]


def generate(n_samples, is_classification, distribution, link, random_state):
    """Three standard-normal features and one lattice feature, as in E6."""
    rng = np.random.RandomState(random_state)
    X_cont = rng.normal(size=(n_samples, synthetic.N_CONTINUOUS))
    probs, effect = probabilities(distribution), link_values(link)
    k = rng.choice(DOMAIN, size=n_samples, p=probs)
    mean = np.sum(probs * effect)
    var = np.sum(probs * (effect - mean) ** 2)
    scale = np.sqrt(SHARE / (1.0 - SHARE) * synthetic.N_CONTINUOUS / var)
    signal = X_cont.sum(axis=1) + scale * (effect[k] - mean)
    signal += rng.normal(scale=synthetic.NOISE_STD, size=n_samples)
    X = np.column_stack([X_cont, k.astype(float)])
    return X, ((signal > 0).astype(int) if is_classification else signal)


def replicate(estimator, distribution, link, rep, n_test, n_estimators):
    """One final model under both operators and their average."""
    is_classification = config.IS_CLASSIFICATION[estimator]
    train_seed, test_seed = seeds(
        {"estimator": f"curvature_{estimator}_{distribution}_{link}", "domain_size": DOMAIN,
         "depth": None, "n_train": N_TRAIN}, rep)
    X_train, y_train = generate(N_TRAIN, is_classification, distribution, link, train_seed)
    X_test, y_test = generate(n_test, is_classification, distribution, link, test_seed)
    kwargs = {"n_estimators": n_estimators} if config.IS_FOREST[estimator] else {}
    model = CLASSES[estimator](random_state=config.RANDOM_SEED, **kwargs).fit(X_train, y_train)
    trees = model.estimators_ if config.IS_FOREST[estimator] else [model]
    leq, lt = core.tree_predictions(trees, X_test, is_classification).mean(axis=1)

    def score(pred):
        return (-float(np.mean((pred - y_test) ** 2)) if is_classification
                else core.score(y_test, pred, False))
    return {"rep": rep, "share_changed": float(np.mean(leq != lt)), "s_leq": score(leq),
            "s_lt": score(lt), "s_avg": score((leq + lt) / 2)}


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
    out_dir = os.path.join(args.results_dir, "raw", "curvature")
    os.makedirs(out_dir, exist_ok=True)
    manifest_log = common.RunManifest(args.results_dir, "curvature", vars(args), CODE_FILES)
    for estimator in config.ESTIMATORS:
        for distribution in DISTRIBUTIONS:
            for link in LINKS:
                item = f"{estimator}_{distribution}_{link}"
                path = os.path.join(out_dir, f"{item}.csv")
                chash = common.config_hash({
                    "format": FORMAT_VERSION, "code": common.code_hash(CODE_FILES),
                    "cell": item, "n_test": n_test, "n_rep": n_rep,
                    "seed": config.RANDOM_SEED, "n_estimators": n_estimators})
                if (os.path.exists(path)
                        and pd.read_csv(path, nrows=1)["config_hash"].iloc[0] == chash):
                    manifest_log.record(f"curvature/{item}", reused=True)
                    continue
                start = time.time()
                frame = pd.DataFrame(Parallel(n_jobs=args.jobs, backend="loky")(
                    delayed(replicate)(estimator, distribution, link, rep, n_test, n_estimators)
                    for rep in range(n_rep)))
                for column, value in [("link", link), ("distribution", distribution),
                                      ("estimator", estimator), ("config_hash", chash)]:
                    frame.insert(0, column, value)
                tmp = common.atomic_path(path)
                frame.to_csv(tmp, index=False)
                os.replace(tmp, path)
                manifest_log.record(f"curvature/{item}", reused=False)
                print(f"curvature/{item}: {n_rep} replicates, {time.time() - start:.0f}s",
                      flush=True)
    manifest_log.finish()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
