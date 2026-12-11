"""
Every constant of the study. Importing this module has no side effects.
"""

import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS_DIR = os.path.join(REPO_DIR, "experiments")
MANIFEST_PATH = os.path.join(EXPERIMENTS_DIR, "dataset_manifest.csv")

# default output locations, each can be overridden on the command line
RESULTS_DIR = os.path.join(REPO_DIR, "results")
PAPER_DIR = os.path.join(REPO_DIR, "results", "paper")

# --- real-data experiment (E1) ---------------------------------------------------------------
RANDOM_SEED = 5                      # splits, inner folds and every model fit
MAX_DEPTH_GRID = [None] + list(range(2, 16))
TRAIN_SIZE = 0.9                     # repeated random holdout
TEST_TRAIN_RATIO = 1.0 / 9.0         # n_test / n_train, the variance correction of the t-test
N_REPEATS = 100                      # outer splits, main pool
N_REPEATS_LARGE = 20                 # outer splits, large pool (E4)
INNER_FOLDS = 5
MIN_HIT_FOR_SCORE = 5                # hit instances a split needs for a hit-restricted score
MIN_SPLITS_FOR_HIT_TEST = 5          # qualifying splits a dataset needs for a hit-restricted test

# scikit-learn compares features in single precision; the datasets are rounded to single
# precision on loading, so every comparison in the study is the one scikit-learn makes.

ESTIMATORS = ["dtc", "rfc", "dtr", "rfr"]
IS_FOREST = {"dtc": False, "rfc": True, "dtr": False, "rfr": True}
IS_CLASSIFICATION = {"dtc": True, "rfc": True, "dtr": False, "rfr": False}
TASK_ESTIMATORS = {"classification": ["dtc", "rfc"], "regression": ["dtr", "rfr"]}
ESTIMATOR_LABELS = {
    "dtc": "DT classif.", "rfc": "RF classif.", "dtr": "DT regr.", "rfr": "RF regr.",
}

# --- boosting (E5) -------------------------------------------------------------------------
BOOSTING_SPLITS = 20                 # the first 20 outer splits of E1
BOOSTING_DEPTHS = [2, 3, 4, 5, 6, 8, 10]   # exact gradient boosting; 3: scikit-learn's default, 6: XGBoost's

# --- synthetic experiment (E2) ---------------------------------------------------------------
SYNTH_N_TEST = 50_000
SYNTH_N_REPLICATES = 100
SYNTH_N_REPLICATES_TAIL = 1000       # small training sets: the tail of the risk is the question
SYNTH_TAIL_MAX_N_TRAIN = 200
SYNTH_N_ESTIMATORS = 100             # scikit-learn default, as in the real-data experiment
SYNTH_DEFAULT_N_TRAIN = 500
SYNTH_DEFAULT_DEPTH = 8
SYNTH_DEFAULT_DOMAIN = 11
SYNTH_DOMAIN_SWEEP = [5, 11, 21, 51]
SYNTH_DEPTH_SWEEP = [3, 5, 8, 12, None]
SYNTH_NTRAIN_SWEEP = [100, 200, 500, 2000, 10000]
SYNTH_NTRAIN_DEPTHS = [8, None]

# --- analysis --------------------------------------------------------------------------------
ALPHA = 0.05

# --- smoke configuration: minutes, exercises every code path ---------------------------------
SMOKE = {
    "n_repeats": 3,
    "datasets_per_task": 2,
    "boosting_splits": 2,
    "synth_n_test": 2000,
    "synth_n_replicates": 4,
    "synth_n_replicates_tail": 6,
    "synth_n_estimators": 10,
}


def synthetic_configs(smoke=False):
    """
    The distinct configurations of the synthetic experiment.

    The three sweeps (domain size, depth, training-set size) share their default point; each
    distinct (estimator, domain size, depth, training-set size) is run once. A negative
    control replaces the equidistant feature with a continuous one (domain_size None).

    Returns:
        list(dict): estimator, domain_size, depth, n_train, control
    """
    points = set()
    for domain in SYNTH_DOMAIN_SWEEP:
        points.add((domain, SYNTH_DEFAULT_DEPTH, SYNTH_DEFAULT_N_TRAIN))
    for depth in SYNTH_DEPTH_SWEEP:
        points.add((SYNTH_DEFAULT_DOMAIN, depth, SYNTH_DEFAULT_N_TRAIN))
    for depth in SYNTH_NTRAIN_DEPTHS:
        for n_train in SYNTH_NTRAIN_SWEEP:
            points.add((SYNTH_DEFAULT_DOMAIN, depth, n_train))
    points = sorted(points, key=lambda p: (p[0], -1 if p[1] is None else p[1], p[2]))
    if smoke:
        points = [(11, 8, 500), (11, None, 100)]
    configs = []
    for estimator in ESTIMATORS:
        for domain, depth, n_train in points:
            configs.append({"estimator": estimator, "domain_size": domain, "depth": depth,
                            "n_train": n_train, "control": False})
        configs.append({"estimator": estimator, "domain_size": None,
                        "depth": SYNTH_DEFAULT_DEPTH, "n_train": SYNTH_DEFAULT_N_TRAIN,
                        "control": True})
    return configs
