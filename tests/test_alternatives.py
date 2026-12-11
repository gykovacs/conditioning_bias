"""Count-weighted routing of the E7 experiment uses the study's tie rule."""
import os
import sys

import numpy as np
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from run_alternatives import predict_weighted  # noqa: E402  pylint: disable=wrong-import-position


def test_hidden_ties_are_split_by_counts():
    """At a tie hidden by rounding (0.2 between 0.1 and 0.3) the record goes both ways."""
    X = np.array([[0.1], [0.1], [0.1], [0.3]])
    tree = DecisionTreeRegressor().fit(X, np.array([0.0, 0.0, 0.0, 1.0]))
    assert tree.tree_.threshold[0] != np.float32(0.2)
    prediction = predict_weighted(tree, np.array([[0.2]]), is_classification=False)
    np.testing.assert_allclose(prediction, [0.25])  # 3 of 4 training records went left


def test_records_off_the_threshold_follow_scikit_learn():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(200, 3))
    tree = DecisionTreeRegressor(random_state=0).fit(X, X.sum(axis=1))
    X_new = rng.normal(size=(500, 3))
    np.testing.assert_allclose(predict_weighted(tree, X_new, False), tree.predict(X_new))
