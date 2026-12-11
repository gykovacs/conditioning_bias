"""
Prediction with either operator, and with their average, for any fitted scikit-learn decision
tree, random forest, extra-trees or gradient boosting model.

The average of the two operators is computed exactly: every tree is traversed once with '<=',
and only the records that meet a threshold equal to their value are traversed again with '<'
(``apply_both``), so its cost is close to that of a single prediction.
"""

import numpy as np
from scipy.special import expit, softmax
from sklearn.base import is_classifier
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

from ._inference import apply, apply_both, as_sklearn_values

__all__ = ["predict_operator", "predict_averaged"]

METHODS = ("exact", "half")


def _is_boosting(model):
    return isinstance(model, (GradientBoostingClassifier, GradientBoostingRegressor))


def _trees(model):
    if hasattr(model, "tree_"):
        return [model]
    if hasattr(model, "estimators_") and not _is_boosting(model):
        return list(model.estimators_)
    raise TypeError(f"unsupported model: {type(model).__name__}")


def _leaf_prediction(tree, leaves, classifier):
    values = tree.tree_.value[leaves][:, 0, :]
    if classifier:
        return (values.T / np.sum(values, axis=1)).T
    return values[:, 0]


def _tree_both(tree, X, classifier):
    """A tree's predictions under '<=' and '<', with the lazy second traversal."""
    leaves_leq, leaves_lt, _ = apply_both(X, tree)
    return (_leaf_prediction(tree, leaves_leq, classifier),
            _leaf_prediction(tree, leaves_lt, classifier))


def _boosting_raw(model, X):
    """
    Raw (link-scale) predictions of a gradient boosting model under '<=' and '<'.

    The initial raw prediction is the model's public output minus the stages as scikit-learn
    itself evaluates them, so it is exact also where rounding hides a tie from scikit-learn's
    comparison and the stages under '<=' differ from scikit-learn's own.
    """
    stages = model.estimators_  # shape (n_stages, n_columns)
    n_columns = stages.shape[1]
    stage_values = {op: np.zeros((stages.shape[0], X.shape[0], n_columns))
                    for op in ("<=", "<", "own")}
    for i in range(stages.shape[0]):
        for k in range(n_columns):
            tree = stages[i, k]
            leaves_leq, leaves_lt, _ = apply_both(X, tree)
            stage_values["<="][i, :, k] = tree.tree_.value[leaves_leq][:, 0, 0]
            stage_values["<"][i, :, k] = tree.tree_.value[leaves_lt][:, 0, 0]
            stage_values["own"][i, :, k] = tree.predict(X)
    public = (model.decision_function(X) if is_classifier(model) else model.predict(X))
    public = public.reshape(X.shape[0], n_columns)
    init = public - model.learning_rate * stage_values["own"].sum(axis=0)
    return {op: init + model.learning_rate * stage_values[op].sum(axis=0) for op in ("<=", "<")}


def _boosting_output(model, raw):
    if not is_classifier(model):
        return raw[:, 0]
    if raw.shape[1] == 1:
        positive = expit(raw[:, 0])
        return np.column_stack([1 - positive, positive])
    return softmax(raw, axis=1)


def predict_operator(model, X, operator: str = "<="):
    """
    Predictions of a fitted model with every tree evaluated under one operator.

    Args:
        model: a fitted DecisionTree*, RandomForest*, ExtraTrees* or GradientBoosting* model
        X (array-like): the feature vectors
        operator (str): '<=' or '<'; a record at a threshold, up to the rounding of a mid-point
            computed from single precision values (see ``is_tie``), goes left under '<=' and
            right under '<'. Away from such hidden ties, '<=' is scikit-learn's own prediction.

    Returns:
        np.ndarray: class probabilities (n_samples, n_classes) for classifiers, predicted
            values (n_samples,) for regressors
    """
    X = as_sklearn_values(X)
    if _is_boosting(model):
        return _boosting_output(model, _boosting_raw(model, X)[operator])
    classifier = is_classifier(model)
    return np.mean([_leaf_prediction(tree, apply(X, tree, operator), classifier)
                    for tree in _trees(model)], axis=0)


def predict_averaged(model, X, method: str = "exact"):
    """
    The average of the predictions of the two operators.

    Args:
        model: a fitted DecisionTree*, RandomForest*, ExtraTrees* or GradientBoosting* model
        X (array-like): the feature vectors
        method (str): 'exact' averages the predictions of the whole model under the two
            operators (for squared error, and any loss convex in the prediction, never worse
            than the mean of the two operators' losses); 'half', for forests, evaluates the
            first half of the trees with '<=' and the second half with '<', the variant
            available at the cost of one prediction in an unmodified inference engine (via
            ``shift_thresholds`` or ``mirror`` on the trees)

    Returns:
        np.ndarray: class probabilities (n_samples, n_classes) for classifiers, predicted
            values (n_samples,) for regressors
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    X = as_sklearn_values(X)
    if _is_boosting(model):
        if method != "exact":
            raise ValueError("only the exact average is defined for gradient boosting")
        raw = _boosting_raw(model, X)
        return (_boosting_output(model, raw["<="]) + _boosting_output(model, raw["<"])) / 2
    classifier = is_classifier(model)
    trees = _trees(model)
    if method == "exact":
        return np.mean([np.mean(_tree_both(tree, X, classifier), axis=0) for tree in trees],
                       axis=0)
    if len(trees) < 2:
        raise ValueError("the half-and-half average needs a forest of at least two trees")
    n_half = len(trees) // 2
    first = np.mean([_leaf_prediction(t, apply(X, t, "<="), classifier) for t in trees[:n_half]],
                    axis=0)
    second = np.mean([_leaf_prediction(t, apply(X, t, "<"), classifier) for t in trees[n_half:]],
                     axis=0)
    return (first + second) / 2
