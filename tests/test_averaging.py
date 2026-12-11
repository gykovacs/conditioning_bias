"""
Tests of mirroring and of prediction with either operator and with their average
"""

import numpy as np
import pytest
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from conditioning_bias import mirror, predict_averaged, predict_operator


def _data(seed, n_classes=None):
    random_state = np.random.RandomState(seed)
    X = random_state.randint(0, 10, size=(200, 3)).astype(float)
    X_test = random_state.randint(0, 10, size=(150, 3)).astype(float)
    y = (random_state.randint(0, n_classes, size=200) if n_classes
         else random_state.random_sample(size=200))
    return X, y, X_test


def _output(model, X):
    return model.predict_proba(X) if hasattr(model, "predict_proba") else model.predict(X)


MODELS = [
    (DecisionTreeRegressor, {}, None),
    (DecisionTreeClassifier, {}, 2),
    (RandomForestRegressor, {"n_estimators": 20}, None),
    (RandomForestClassifier, {"n_estimators": 20}, 3),
    (ExtraTreesRegressor, {"n_estimators": 20}, None),
    (GradientBoostingRegressor, {"n_estimators": 30, "max_depth": 4}, None),
    (GradientBoostingClassifier, {"n_estimators": 30, "max_depth": 4}, 2),
    (GradientBoostingClassifier, {"n_estimators": 10, "max_depth": 4}, 3),
]


@pytest.mark.parametrize("cls, kwargs, n_classes", MODELS)
def test_operators_against_sklearn(cls, kwargs, n_classes):
    """
    '<=' reproduces scikit-learn; '<' equals the mirrored model applied to -X; the operators
    differ somewhere; the original model is left unchanged
    """
    X, y, X_test = _data(3, n_classes)
    model = cls(random_state=5, **kwargs).fit(X, y)
    before = _output(model, X_test)
    leq = predict_operator(model, X_test, "<=")
    lt = predict_operator(model, X_test, "<")
    np.testing.assert_allclose(leq, before, rtol=0, atol=1e-12)
    np.testing.assert_allclose(lt, _output(mirror(model), -X_test), rtol=0, atol=1e-12)
    if cls is ExtraTreesRegressor:
        # random, not mid-point, thresholds: they never coincide with integer feature values
        np.testing.assert_array_equal(leq, lt)
    else:
        assert not np.allclose(leq, lt)
    np.testing.assert_array_equal(_output(model, X_test), before)


@pytest.mark.parametrize("cls, kwargs, n_classes", MODELS)
def test_exact_average(cls, kwargs, n_classes):
    """
    The exact average is the mean of the two operators' predictions
    """
    X, y, X_test = _data(4, n_classes)
    model = cls(random_state=5, **kwargs).fit(X, y)
    expected = (predict_operator(model, X_test, "<=") + predict_operator(model, X_test, "<")) / 2
    np.testing.assert_allclose(predict_averaged(model, X_test), expected, rtol=0, atol=1e-12)


def test_half_and_half():
    """
    The half-and-half forest equals half the trees under each operator, via mirroring
    """
    X, y, X_test = _data(5)
    forest = RandomForestRegressor(n_estimators=10, random_state=5).fit(X, y)
    mirrored = mirror(forest)
    expected = (np.mean([t.predict(X_test) for t in forest.estimators_[:5]], axis=0)
                + np.mean([t.predict(-X_test) for t in mirrored.estimators_[5:]], axis=0)) / 2
    np.testing.assert_allclose(predict_averaged(forest, X_test, "half"), expected, atol=1e-12)
    with pytest.raises(ValueError):
        predict_averaged(GradientBoostingRegressor().fit(X, y), X_test, "half")


@pytest.mark.parametrize("seed", [2, 3, 4, 5])
def test_squared_error_identity(seed):
    """
    MSE of the average = mean MSE of the operators - mean squared disagreement / 4
    """
    X, y, X_test = _data(seed)
    y_test = np.random.RandomState(seed + 100).random_sample(size=X_test.shape[0])
    model = DecisionTreeRegressor(random_state=5).fit(X, y)
    leq, lt = predict_operator(model, X_test, "<="), predict_operator(model, X_test, "<")
    avg = predict_averaged(model, X_test)

    def mse(p):
        return np.mean((p - y_test) ** 2)

    assert mse(avg) == pytest.approx((mse(leq) + mse(lt)) / 2 - np.mean((leq - lt) ** 2) / 4,
                                     abs=1e-14)
