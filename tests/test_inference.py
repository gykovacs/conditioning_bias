"""
Tests of the traversal under either operator
"""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from conditioning_bias import (
    apply,
    apply_both,
    decision_paths,
    threshold_hits,
    tree_inference,
    truncate_paths,
)


def _data(seed):
    random_state = np.random.RandomState(seed)
    X = random_state.randint(0, 10, size=(200, 3)).astype(float)
    X_test = random_state.randint(0, 10, size=(100, 3)).astype(float)
    y = random_state.random_sample(size=200)
    return X, y, X_test


def test_mock_tree():
    """
    A single node with threshold 1: the record with value 1 goes left under '<=' only
    """

    class TreeData:  # pylint: disable=too-few-public-methods
        feature = np.array([0, -2, -2])
        threshold = np.array([1.0, -2.0, -2.0])
        value = np.array([[[5.0]], [[6.0]], [[3.0]]])
        children_left = np.array([1, -1, -1])
        children_right = np.array([2, -1, -1])

    class Tree:  # pylint: disable=too-few-public-methods
        tree_ = TreeData()

    assert tree_inference(X=np.array([[1.0]]), tree=Tree(), operator="<=")[0][0] == 6.0
    assert tree_inference(X=np.array([[1.0]]), tree=Tree(), operator="<")[0][0] == 3.0
    with pytest.raises(ValueError):
        apply(np.array([[1.0]]), Tree(), operator="<<")


@pytest.mark.parametrize("seed", [2, 3, 4, 5])
def test_apply_matches_sklearn(seed):
    """
    The '<=' traversal reaches the leaves of scikit-learn's own apply
    """
    X, y, X_test = _data(seed)
    tree = DecisionTreeRegressor(random_state=5).fit(X, y)
    np.testing.assert_array_equal(apply(X_test, tree, "<="), tree.apply(X_test))


@pytest.mark.parametrize("seed", [2, 3, 4, 5])
def test_apply_both(seed):
    """
    The lazy traversal gives exactly the leaves of two full traversals, and the operators
    differ only on flagged records
    """
    X, y, X_test = _data(seed)
    tree = DecisionTreeRegressor(random_state=5).fit(X, y)
    leaves_leq, leaves_lt, hit = apply_both(X_test, tree)
    np.testing.assert_array_equal(leaves_leq, apply(X_test, tree, "<="))
    np.testing.assert_array_equal(leaves_lt, apply(X_test, tree, "<"))
    np.testing.assert_array_equal(hit, threshold_hits(X_test, tree))
    assert hit.any() and not hit.all()
    np.testing.assert_array_equal(leaves_leq[~hit], leaves_lt[~hit])
    assert np.all(leaves_leq[hit] != leaves_lt[hit])


@pytest.mark.parametrize("operator", ["<=", "<"])
def test_decision_paths_match_apply(operator):
    """
    One traversal reproduces apply at every depth limit
    """
    X, y, X_test = _data(2)
    tree = DecisionTreeRegressor(random_state=5).fit(X, y)
    paths = decision_paths(X_test, tree, operator)
    for max_depth in [None, 0, 1, 2, 5, 9, 50]:
        np.testing.assert_array_equal(truncate_paths(paths, max_depth),
                                      apply(X_test, tree, operator, max_depth=max_depth))


def test_single_precision_like_sklearn():
    """
    Values that differ from a threshold only below single precision are ties, as in sklearn
    """
    X = np.array([[3.0], [4.0], [5.0], [7.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    tree = DecisionTreeRegressor(random_state=5).fit(X, y)
    X_test = np.array([[4.5 + 1e-12], [4.5 - 1e-12], [4.5]])
    np.testing.assert_array_equal(apply(X_test, tree, "<="), tree.apply(X_test))
    assert threshold_hits(X_test, tree).all()


def test_apply_both_resumes_at_the_tie():
    """The second traversal starts below the first tie and ends where a full '<' one does."""
    from sklearn.ensemble import RandomForestRegressor
    from conditioning_bias._inference import _traverse, apply_both, as_sklearn_values
    rng = np.random.RandomState(0)
    X = rng.randint(0, 7, (400, 4)).astype(float)
    y = X.sum(axis=1) + rng.normal(size=400)
    forest = RandomForestRegressor(n_estimators=10, random_state=0).fit(X[:300], y[:300])
    X_test = as_sklearn_values(X[300:])
    for tree in forest.estimators_:
        leq, lt, hit = apply_both(X_test, tree)
        assert np.array_equal(leq, _traverse(X_test, tree, "<=")[0])
        assert np.array_equal(lt, _traverse(X_test, tree, "<")[0])
        assert hit.any()


@pytest.mark.parametrize("step", [1.0, 0.5, 0.1, 0.3, 0.01])
def test_decimal_ties_are_ties(step):
    """A mid-point that is a lattice value is a tie even where single precision rounds it."""
    from conditioning_bias import predict_operator, threshold_hits
    X = np.array([[1 * step], [3 * step]])
    tree = DecisionTreeRegressor().fit(X, np.array([0.0, 1.0]))
    record = np.array([[2 * step]])
    assert threshold_hits(record, tree)[0]
    assert predict_operator(tree, record, "<=")[0] == 0.0
    assert predict_operator(tree, record, "<")[0] == 1.0


def test_shifted_thresholds_match_the_traversal():
    """scikit-learn on the shifted model predicts what the package's traversal predicts."""
    from sklearn.ensemble import RandomForestClassifier
    from conditioning_bias import predict_operator, shift_thresholds
    rng = np.random.RandomState(0)
    X = np.round(rng.uniform(0, 3, (500, 4)), 1)
    y = (X.sum(axis=1) + rng.normal(size=500) > 6).astype(int)
    forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(X[:400], y[:400])
    for operator in ["<=", "<"]:
        expected = predict_operator(forest, X[400:], operator)
        assert np.allclose(shift_thresholds(forest, operator).predict_proba(X[400:]), expected)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_boosting_with_hidden_ties(task):
    """
    Gradient boosting on a decimal lattice whose test records sit at mid-points: the package's
    predictions under both operators equal scikit-learn's predictions of the shifted model
    (the initial prediction must not absorb the ties that rounding hides from scikit-learn).
    """
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from conditioning_bias import predict_operator, shift_thresholds, threshold_hits
    rng = np.random.RandomState(0)
    X = rng.randint(0, 30, (600, 3)).astype(float)
    X[:400] = 2 * np.floor(X[:400] / 2)  # training values on even steps, test values on all
    X *= 0.1
    y = X[:, 0] + rng.normal(0, 0.3, 600)
    if task == "classification":
        model = GradientBoostingClassifier(n_estimators=30, random_state=0)
        model.fit(X[:400], (y[:400] > 1.5).astype(int))
    else:
        model = GradientBoostingRegressor(n_estimators=30, random_state=0).fit(X[:400], y[:400])
    assert threshold_hits(X[400:], model.estimators_[0, 0]).any()
    for operator in ["<=", "<"]:
        shifted = shift_thresholds(model, operator)
        expected = (shifted.predict_proba(X[400:]) if task == "classification"
                    else shifted.predict(X[400:]))
        np.testing.assert_allclose(predict_operator(model, X[400:], operator), expected,
                                   rtol=0, atol=1e-12)
