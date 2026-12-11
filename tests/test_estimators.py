"""
Tests of the estimators with a configurable operator
"""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from conditioning_bias import (
    OperatorDecisionTreeClassifier,
    OperatorDecisionTreeRegressor,
    OperatorRandomForestClassifier,
    OperatorRandomForestRegressor,
    predict_averaged,
)

PAIRS = [
    (DecisionTreeClassifier, OperatorDecisionTreeClassifier, True),
    (DecisionTreeRegressor, OperatorDecisionTreeRegressor, False),
    (RandomForestClassifier, OperatorRandomForestClassifier, True),
    (RandomForestRegressor, OperatorRandomForestRegressor, False),
]


def _data(seed, classification):
    random_state = np.random.RandomState(seed)
    X = random_state.randint(0, 10, size=(100, 3))
    X_test = random_state.randint(0, 10, size=(40, 3))
    y = random_state.randint(0, 2, size=100) if classification else random_state.random_sample(100)
    return X, y, X_test


@pytest.mark.parametrize("plain, operator_class, classification", PAIRS)
@pytest.mark.parametrize("seed", [2, 3])
def test_default_mode_is_sklearn(plain, operator_class, classification, seed):
    """
    With '<=' the estimators predict exactly as scikit-learn
    """
    X, y, X_test = _data(seed, classification)
    reference = plain(random_state=5).fit(X, y)
    model = operator_class(random_state=5).fit(X, y)
    np.testing.assert_array_equal(model.predict(X_test), reference.predict(X_test))
    if classification:
        np.testing.assert_array_equal(model.predict_proba(X_test),
                                      reference.predict_proba(X_test))


@pytest.mark.parametrize("plain, operator_class, classification", PAIRS)
def test_modes(plain, operator_class, classification):  # pylint: disable=unused-argument
    """
    Every mode predicts, 'avg' is the exact average, aliases and wrong modes are handled
    """
    X, y, X_test = _data(4, classification)
    model = operator_class(random_state=5).fit(X, y)
    for mode in model.get_modes():
        assert model.set_mode(mode).predict(X_test).shape == (40,)
    output = model.predict_proba if classification else model.predict
    model.set_mode("avg")
    np.testing.assert_allclose(output(X_test), predict_averaged(model, X_test))
    model.set_mode("avg_full" if "Tree" in operator_class.__name__ else "avg_all")
    np.testing.assert_allclose(output(X_test), predict_averaged(model, X_test))
    with pytest.raises(ValueError):
        model.set_mode("avg_rand").predict(X_test)


@pytest.mark.parametrize("plain, operator_class, classification", PAIRS)
def test_sklearn_compatibility(plain, operator_class, classification):  # pylint: disable=unused-argument
    """
    The estimators can be cloned and expose their parameters
    """
    model = operator_class(mode="<", max_depth=3, random_state=5)
    cloned = clone(model)
    assert cloned.get_params() == model.get_params()
    assert cloned.get_params()["mode"] == "<"
    assert cloned.set_params(mode="avg").mode == "avg"
