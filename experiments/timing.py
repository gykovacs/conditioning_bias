"""
Wall-clock cost of the prediction rules (not part of the deterministic pipeline: timings depend
on the machine, so make smoke does not compare them).

  python timing.py

For each estimator, a model is fitted to 500 records of E2's process (lattice size 11,
unconstrained depth) and predicts 50,000 fresh records with: scikit-learn's own prediction
('<='); the exact average from two calls of the unmodified engine, on the model and on its
mirror; the exact average of the package (NumPy), which traverses a second time only below
the first tie; and the same algorithm compiled (fast_average.c), timed against a plain compiled
prediction on the same tree arrays, for three models with few to many ties (SETTINGS). Best of
five runs (25 for the compiled rules), single thread. Writes <results-dir>/derived/timing.csv.
"""

import common  # noqa: F401  (sets the thread limits, must come first)

# pylint: disable=wrong-import-position
import argparse
import os
import platform
import time

import numpy as np
import pandas as pd

import config
import synthetic
from conditioning_bias import mirror, predict_averaged
from fast_average import FlatModel
from run_synthetic import CLASSES


SETTINGS = {"dense": (500, 11), "risk": (100, 11), "sparse": (100, 51)}


def _best(fn, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    args = parser.parse_args()
    rows = []
    for estimator, cls in CLASSES.items():
        is_classification = config.IS_CLASSIFICATION[estimator]
        make = synthetic.make_classification if is_classification else synthetic.make_regression
        X_train, y_train = make(500, domain_size=11, random_state=1)
        X_test, _ = make(50_000, domain_size=11, random_state=2)
        kwargs = {"n_estimators": 100} if config.IS_FOREST[estimator] else {}
        model = cls(max_depth=None, random_state=config.RANDOM_SEED, **kwargs).fit(X_train, y_train)
        mirrored = mirror(model)
        own = model.predict_proba if is_classification else model.predict
        other = mirrored.predict_proba if is_classification else mirrored.predict
        X_float = X_test.astype(np.float32)
        t_own = _best(lambda: own(X_float))
        t_two = _best(lambda: (own(X_float) + other(-X_float)) / 2)
        t_package = _best(lambda: predict_averaged(model, X_test))
        row = {"estimator": estimator, "seconds_sklearn": t_own,
               "ratio_two_calls": t_two / t_own, "ratio_package": t_package / t_own}
        # the compiled rules on three models: the one above; the risk setting of the paper (100
        # training records); and a sparse lattice (100 records, 51 values), with many ties
        for tag, (n_train, domain) in SETTINGS.items():
            X_fit, y_fit = make(n_train, domain_size=domain, random_state=1)
            X_new = make(50_000, domain_size=domain, random_state=2)[0].astype(np.float32)
            fitted = cls(max_depth=None, random_state=config.RANDOM_SEED, **kwargs).fit(X_fit,
                                                                                        y_fit)
            flat = FlatModel(fitted)
            expected = predict_averaged(fitted, X_new)
            expected = expected[:, 1] if is_classification else expected
            average, n_second = flat.predict_avg(X_new, return_second=True)
            if not np.allclose(average, expected, rtol=0, atol=1e-12):
                raise AssertionError(f"{estimator}: the compiled exact average differs")
            t_leq = _best(lambda: flat.predict_leq(X_new), 25)
            t_avg = _best(lambda: flat.predict_avg(X_new), 25)
            row[f"ratio_compiled_{tag}"] = t_avg / t_leq
            row[f"share_second_{tag}"] = n_second / (X_new.shape[0] * len(flat.roots))
        rows.append(row)
        print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    frame["machine"] = platform.processor() or platform.machine()
    path = os.path.join(args.results_dir, "derived", "timing.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
