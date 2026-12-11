"""
Prediction with either splitting operator through an unmodified '<=' inference engine.

Mirroring: ``x < t`` holds exactly when ``-x <= -t`` does not. Swapping the children and
negating the threshold of every node of a tree therefore gives a tree that, applied to ``-X``
with scikit-learn's own '<=' inference, predicts what the original tree would predict for
``X`` under '<'.

Shifting: with access to the fitted thresholds, moving every threshold just above (for '<=')
or just below (for '<') the single precision value it may equal makes the engine's own '<='
implement either operator, ties hidden by rounding included (see ``is_tie``).
"""

import copy

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree._tree import Tree

from ._inference import _check_operator

__all__ = ["mirror_tree", "mirror", "shift_tree", "shift_thresholds"]


def _rebuild(tree, nodes, state):
    """A copy of a fitted tree with the node array replaced."""
    state["nodes"] = nodes
    state["values"] = state["values"].copy()
    n_classes = np.atleast_1d(tree.tree_.n_classes).astype(np.intp)
    new_tree = Tree(tree.tree_.n_features, n_classes, tree.tree_.n_outputs)
    new_tree.__setstate__(state)
    new = copy.copy(tree)
    new.tree_ = new_tree
    return new


def mirror_tree(tree):
    """
    Mirrors a fitted scikit-learn decision tree.

    Args:
        tree (DecisionTreeClassifier | DecisionTreeRegressor): the fitted tree

    Returns:
        a new fitted estimator of the same class; the original is unchanged. Predicting
        ``-X`` with it gives the predictions of the original tree for ``X`` under '<'.
    """
    state = tree.tree_.__getstate__()
    nodes = state["nodes"].copy()

    internal = nodes["left_child"] != nodes["right_child"]
    left = nodes["left_child"][internal].copy()
    nodes["left_child"][internal] = nodes["right_child"][internal]
    nodes["right_child"][internal] = left
    nodes["threshold"][internal] = -nodes["threshold"][internal]
    if "missing_go_to_left" in nodes.dtype.names:
        nodes["missing_go_to_left"][internal] = 1 - nodes["missing_go_to_left"][internal]
    return _rebuild(tree, nodes, state)


def mirror(model):
    """
    Mirrors a fitted scikit-learn tree, forest or gradient boosting model.

    Supported: DecisionTreeClassifier/Regressor, RandomForest*/ExtraTrees* and
    GradientBoostingClassifier/Regressor (with the default initial estimator, which does not
    depend on the features).

    Args:
        model: the fitted model

    Returns:
        the mirrored model; predict ``-X`` with it to get the predictions of the original
        model for ``X`` under '<'
    """
    if isinstance(model, (GradientBoostingClassifier, GradientBoostingRegressor)):
        if model.init not in (None, "zero"):
            raise ValueError("mirroring needs an initial estimator that ignores the features")
        mirrored = copy.copy(model)
        mirrored.estimators_ = np.vectorize(mirror_tree, otypes=[object])(model.estimators_)
        return mirrored
    if hasattr(model, "estimators_"):
        mirrored = copy.copy(model)
        mirrored.estimators_ = [mirror_tree(tree) for tree in model.estimators_]
        return mirrored
    if hasattr(model, "tree_"):
        return mirror_tree(model)
    raise TypeError(f"cannot mirror a {type(model).__name__}")


def shift_tree(tree, operator):
    """
    A copy of a fitted scikit-learn decision tree whose own '<=' implements an operator.

    Every threshold t is raised to its rounding to single precision for '<=' (a record at the
    threshold goes left) or lowered below t and its rounding for '<' (a record at the threshold
    goes right); see ``is_tie``.
    scikit-learn's own, unmodified prediction of the copy is then the prediction of the
    original tree under the operator, including at ties that rounding hides from exact
    comparison.

    Args:
        tree (DecisionTreeClassifier | DecisionTreeRegressor): the fitted tree
        operator (str): '<=' or '<'

    Returns:
        a new fitted estimator of the same class; the original is unchanged
    """
    _check_operator(operator)
    state = tree.tree_.__getstate__()
    nodes = state["nodes"].copy()
    internal = nodes["left_child"] != nodes["right_child"]
    threshold = nodes["threshold"][internal]
    rounded = threshold.astype(np.float32).astype(np.float64)
    if operator == "<=":
        # a record equal to the rounded threshold goes left
        nodes["threshold"][internal] = np.maximum(threshold, rounded)
    else:
        # ... and right: below both the threshold and its rounding
        nodes["threshold"][internal] = np.nextafter(np.minimum(threshold, rounded), -np.inf)
    return _rebuild(tree, nodes, state)


def shift_thresholds(model, operator):
    """
    A copy of a fitted tree, forest or gradient boosting model whose own prediction implements
    an operator: the model of ``shift_tree`` for every tree. With access to the fitted model,
    this gives both operators in any unmodified inference engine that compares with '<='.

    Args:
        model: the fitted model (DecisionTree*, RandomForest*/ExtraTrees*, GradientBoosting*)
        operator (str): '<=' or '<'

    Returns:
        the shifted model
    """
    if isinstance(model, (GradientBoostingClassifier, GradientBoostingRegressor)):
        shifted = copy.copy(model)
        shifted.estimators_ = np.vectorize(lambda t: shift_tree(t, operator), otypes=[object])(
            model.estimators_)
        return shifted
    if hasattr(model, "estimators_"):
        shifted = copy.copy(model)
        shifted.estimators_ = [shift_tree(tree, operator) for tree in model.estimators_]
        return shifted
    if hasattr(model, "tree_"):
        return shift_tree(model, operator)
    raise TypeError(f"cannot shift a {type(model).__name__}")
