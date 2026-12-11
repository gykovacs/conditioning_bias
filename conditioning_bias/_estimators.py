"""
Decision trees and random forests with a configurable splitting operator.

Each estimator is the scikit-learn estimator of the same name with one more parameter, ``mode``:

    '<='        scikit-learn's own operator
    '<'         the other operator
    'avg'       the exact average of the two operators' predictions
    'avg_half'  forests only: half of the trees with each operator

Fitting is unchanged (the operator does not affect tree induction), so the estimators work
with ``clone``, pipelines and grid search, and ``mode`` can be changed after fitting.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ._averaging import predict_averaged, predict_operator

__all__ = [
    "OperatorDecisionTreeClassifier",
    "OperatorDecisionTreeRegressor",
    "OperatorRandomForestClassifier",
    "OperatorRandomForestRegressor",
]

TREE_MODES = ("<=", "<", "avg")
FOREST_MODES = ("<=", "<", "avg", "avg_half")
ALIASES = {"avg_full": "avg", "avg_all": "avg"}  # names used by earlier versions


def _predict(model, X, modes):
    mode = ALIASES.get(model.mode, model.mode)
    if mode not in modes:
        raise ValueError(f"mode must be one of {modes}, got {model.mode!r}")
    if mode in ("<=", "<"):
        return predict_operator(model, X, mode)
    return predict_averaged(model, X, "exact" if mode == "avg" else "half")


class _OperatorMixin:
    """set_mode / get_modes shared by the estimators."""

    _modes = TREE_MODES

    def set_mode(self, mode: str):
        """
        Sets the operating mode.

        Args:
            mode (str): one of ``get_modes()``

        Returns:
            self
        """
        self.mode = mode
        return self

    def get_modes(self):
        """
        Returns:
            list(str): the supported operating modes
        """
        return list(self._modes)


class OperatorDecisionTreeClassifier(_OperatorMixin, DecisionTreeClassifier):
    """
    A scikit-learn ``DecisionTreeClassifier`` with a configurable splitting operator.

    All parameters are those of ``DecisionTreeClassifier``, plus ``mode`` (see the module
    docstring): '<=', '<' or 'avg'.
    """

    _modes = TREE_MODES

    def __init__(
        self,
        *,
        mode="<=",
        criterion='gini',
        splitter='best',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features=None,
        random_state=None,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        class_weight=None,
        ccp_alpha=0.0,
        monotonic_cst=None,
    ):  # pylint: disable=too-many-arguments,too-many-locals
        super().__init__(
            criterion=criterion,
            splitter=splitter,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            random_state=random_state,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            class_weight=class_weight,
            ccp_alpha=ccp_alpha,
            monotonic_cst=monotonic_cst,
        )
        self.mode = mode

    def predict_proba(self, X, *args, **kwargs):  # pylint: disable=unused-argument
        """
        Class probabilities under the configured mode.

        Args:
            X (array-like): the feature vectors

        Returns:
            np.ndarray: the probabilities, shape (n_samples, n_classes)
        """
        return _predict(self, X, self._modes)

    def predict(self, X, *args, **kwargs):  # pylint: disable=unused-argument
        """
        Class labels under the configured mode.

        Args:
            X (array-like): the feature vectors

        Returns:
            np.ndarray: the labels
        """
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class OperatorDecisionTreeRegressor(_OperatorMixin, DecisionTreeRegressor):
    """
    A scikit-learn ``DecisionTreeRegressor`` with a configurable splitting operator.

    All parameters are those of ``DecisionTreeRegressor``, plus ``mode`` (see the module
    docstring): '<=', '<' or 'avg'.
    """

    _modes = TREE_MODES

    def __init__(
        self,
        *,
        mode="<=",
        criterion='squared_error',
        splitter='best',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features=None,
        random_state=None,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        ccp_alpha=0.0,
        monotonic_cst=None,
    ):  # pylint: disable=too-many-arguments,too-many-locals
        super().__init__(
            criterion=criterion,
            splitter=splitter,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            random_state=random_state,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            ccp_alpha=ccp_alpha,
            monotonic_cst=monotonic_cst,
        )
        self.mode = mode

    def predict(self, X, *args, **kwargs):  # pylint: disable=unused-argument
        """
        Predicted values under the configured mode.

        Args:
            X (array-like): the feature vectors

        Returns:
            np.ndarray: the predictions, shape (n_samples,)
        """
        return _predict(self, X, self._modes)


class OperatorRandomForestClassifier(_OperatorMixin, RandomForestClassifier):
    """
    A scikit-learn ``RandomForestClassifier`` with a configurable splitting operator.

    All parameters are those of ``RandomForestClassifier``, plus ``mode`` (see the module
    docstring): '<=', '<', 'avg' or 'avg_half'.
    """

    _modes = FOREST_MODES

    def __init__(
        self,
        n_estimators=100,
        *,
        mode="<=",
        criterion='gini',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features='sqrt',
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        bootstrap=True,
        oob_score=False,
        n_jobs=None,
        random_state=None,
        verbose=0,
        warm_start=False,
        class_weight=None,
        ccp_alpha=0.0,
        max_samples=None,
        monotonic_cst=None,
    ):  # pylint: disable=too-many-arguments,too-many-locals
        super().__init__(
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            bootstrap=bootstrap,
            oob_score=oob_score,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
            warm_start=warm_start,
            class_weight=class_weight,
            ccp_alpha=ccp_alpha,
            max_samples=max_samples,
            monotonic_cst=monotonic_cst,
        )
        self.mode = mode

    def predict_proba(self, X, *args, **kwargs):  # pylint: disable=unused-argument
        """
        Class probabilities under the configured mode.

        Args:
            X (array-like): the feature vectors

        Returns:
            np.ndarray: the probabilities, shape (n_samples, n_classes)
        """
        return _predict(self, X, self._modes)

    def predict(self, X, *args, **kwargs):  # pylint: disable=unused-argument
        """
        Class labels under the configured mode.

        Args:
            X (array-like): the feature vectors

        Returns:
            np.ndarray: the labels
        """
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class OperatorRandomForestRegressor(_OperatorMixin, RandomForestRegressor):
    """
    A scikit-learn ``RandomForestRegressor`` with a configurable splitting operator.

    All parameters are those of ``RandomForestRegressor``, plus ``mode`` (see the module
    docstring): '<=', '<', 'avg' or 'avg_half'.
    """

    _modes = FOREST_MODES

    def __init__(
        self,
        n_estimators=100,
        *,
        mode="<=",
        criterion='squared_error',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features=1.0,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        bootstrap=True,
        oob_score=False,
        n_jobs=None,
        random_state=None,
        verbose=0,
        warm_start=False,
        ccp_alpha=0.0,
        max_samples=None,
        monotonic_cst=None,
    ):  # pylint: disable=too-many-arguments,too-many-locals
        super().__init__(
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            bootstrap=bootstrap,
            oob_score=oob_score,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
            warm_start=warm_start,
            ccp_alpha=ccp_alpha,
            max_samples=max_samples,
            monotonic_cst=monotonic_cst,
        )
        self.mode = mode

    def predict(self, X, *args, **kwargs):  # pylint: disable=unused-argument
        """
        Predicted values under the configured mode.

        Args:
            X (array-like): the feature vectors

        Returns:
            np.ndarray: the predictions, shape (n_samples,)
        """
        return _predict(self, X, self._modes)
