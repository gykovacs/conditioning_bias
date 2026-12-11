"""
conditioning_bias: binary decision trees and tree ensembles with either splitting operator.

Binary trees route a record left by ``x <= t`` (scikit-learn) or ``x < t`` (other
implementations), with the threshold ``t`` at the mid-point of two observed values. When a
feature takes values from a small, equidistant domain, a threshold can equal a feature value
and the prediction then depends on the operator. This package predicts with either operator
and with their exact average, which removes the dependence.

Public API:

    predict_operator(model, X, operator)    predictions of a fitted scikit-learn tree, forest
                                            or gradient boosting model under '<=' or '<'
    predict_averaged(model, X, method)      the average of the two operators ('exact', or
                                            'half' for forests)
    mirror(model)                           a mirrored copy: predicting -X with it gives the
                                            original model's predictions under '<'
    shift_thresholds(model, operator)       a copy whose own prediction implements an operator,
                                            ties hidden by rounding included
    Operator{DecisionTree,RandomForest}{Classifier,Regressor}
                                            scikit-learn estimators with a ``mode`` parameter
    is_tie, apply, apply_both, threshold_hits, ...
                                            ties, and traversal under either operator
    lattice_feature, lattice_features, count_lattice_splits
                                            detection of features susceptible to the effect
"""

from ._averaging import predict_averaged, predict_operator
from ._estimators import (
    OperatorDecisionTreeClassifier,
    OperatorDecisionTreeRegressor,
    OperatorRandomForestClassifier,
    OperatorRandomForestRegressor,
)
from ._inference import (
    apply,
    apply_both,
    as_sklearn_values,
    is_tie,
    decision_paths,
    threshold_hits,
    tree_inference,
    truncate_paths,
)
from ._lattice_feature import count_lattice_splits, lattice_feature, lattice_features
from ._mirroring import mirror, mirror_tree, shift_thresholds, shift_tree
from ._version import __version__

__all__ = [
    "predict_operator",
    "predict_averaged",
    "mirror",
    "mirror_tree",
    "shift_thresholds",
    "shift_tree",
    "OperatorDecisionTreeClassifier",
    "OperatorDecisionTreeRegressor",
    "OperatorRandomForestClassifier",
    "OperatorRandomForestRegressor",
    "is_tie",
    "apply",
    "apply_both",
    "as_sklearn_values",
    "decision_paths",
    "threshold_hits",
    "tree_inference",
    "truncate_paths",
    "lattice_feature",
    "lattice_features",
    "count_lattice_splits",
    "__version__",
]
