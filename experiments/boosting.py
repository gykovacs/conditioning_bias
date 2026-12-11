"""
The gradient boosting pilot: one split with fixed (default) hyperparameters.

GradientBoosting grows exact CART trees with mid-point thresholds; HistGradientBoosting bins
the features and places thresholds between consecutive values of the whole training set. For
each model: scores under '<=' and '<', their exact average, and an alternating variant (stages
alternate the operators; the cost of one operator). Classification is scored by the Brier
score (primary) and AUC (secondary), regression by r2.
"""

import numpy as np
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)

from conditioning_bias import as_sklearn_values, is_tie

import config
import core


def _hgb_traverse(nodes, X, operator):
    """
    Leaf values of one HistGradientBoosting predictor under an operator (no missing values);
    operator 'own' is the predictor's own comparison, without the ties hidden by rounding.
    """
    idx = np.zeros(X.shape[0], dtype=np.intp)
    rows = np.arange(X.shape[0])
    hit = np.zeros(X.shape[0], dtype=bool)
    while True:
        active = ~nodes["is_leaf"][idx].astype(bool)
        if not np.any(active):
            break
        r = rows[active]
        current = idx[r]
        values = X[r, nodes["feature_idx"][current]]
        threshold = nodes["num_threshold"][current]
        tie = is_tie(values, threshold)
        hit[r[tie]] = True
        if operator == "own":
            left = values <= threshold
        elif operator == "<=":
            left = (values <= threshold) | tie
        else:
            left = (values < threshold) & ~tie
        idx[r] = np.where(left, nodes["left"][current], nodes["right"][current])
    return nodes["value"][idx], hit


def _check_constant(init, name):
    """The initial prediction does not depend on the features: a check of the decomposition."""
    if np.ptp(init) > 1e-9 * max(1.0, float(np.max(np.abs(init)))):
        raise AssertionError(f"{name}: the initial prediction varies across records")


def _row(name, y_test, link, raws, raw_alt, hits, is_classification):
    preds = {"leq": link(raws[0]), "lt": link(raws[1]), "alt": link(raw_alt)}
    preds["avg_full"] = (preds["leq"] + preds["lt"]) / 2
    row = {"model": name,
           "share_changed": float(np.mean(preds["leq"] != preds["lt"])),
           "share_hit": float(np.mean(hits.any(axis=0))) if len(hits) else 0.0,
           "share_stage_instance_hit": float(np.mean(hits)) if len(hits) else 0.0,
           "n_test": len(y_test)}
    for key, pred in preds.items():
        target = "s_avg_alt" if key == "alt" else f"s_{key}"
        if is_classification:
            row[target] = -float(np.mean((pred - y_test) ** 2))  # negated Brier score
            row["a" + target[1:]] = core.score(y_test, pred, True)  # AUC
        else:
            row[target] = core.score(y_test, pred, False)
    if is_classification:
        row["n_flipped"] = int(np.sum((preds["leq"] > 0.5) != (preds["lt"] > 0.5)))
    return row


def boosting_fold(task, X, y, train_idx, test_idx):
    """
    One split of the boosting pilot.

    Returns:
        list(dict): one row per model
    """
    is_classification = task == "classification"
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = as_sklearn_values(X[test_idx]), np.asarray(y[test_idx], dtype=float)
    link = (lambda raw: 1.0 / (1.0 + np.exp(-raw))) if is_classification else (lambda raw: raw)
    rows = []

    for depth in config.BOOSTING_DEPTHS:
        name = f"gb{depth}"
        cls = GradientBoostingClassifier if is_classification else GradientBoostingRegressor
        model = cls(max_depth=depth, random_state=config.RANDOM_SEED).fit(X_train, y_train)
        stages = [stage[0] for stage in model.estimators_]
        per_stage = core.tree_predictions(stages, X_test, False)  # stage trees are regressors
        raw_leq = (model.decision_function(X_test) if is_classification
                   else model.predict(X_test))
        # the initial prediction: the public output minus the stages as scikit-learn evaluates
        # them, which differ from '<=' where rounding hides a tie
        own = np.array([tree.predict(X_test) for tree in stages])
        init = raw_leq - model.learning_rate * own.sum(axis=0)
        _check_constant(init, name)
        raws = [init + model.learning_rate * per_stage[op].sum(axis=0) for op in (0, 1)]
        alternate = np.arange(len(stages)) % 2
        raw_alt = init + model.learning_rate * np.where(
            alternate[:, None] == 0, per_stage[0], per_stage[1]).sum(axis=0)
        hits = np.array([core.hits_and_visits(tree, X_test)[0] for tree in stages])
        rows.append(_row(name, y_test, link, raws, raw_alt, hits, is_classification))

    cls = HistGradientBoostingClassifier if is_classification else HistGradientBoostingRegressor
    model = cls(random_state=config.RANDOM_SEED, early_stopping=False).fit(X_train, y_train)
    raw_leq_model = (model.decision_function(X_test) if is_classification
                     else model.predict(X_test))
    stage_values = {op: [] for op in ("<=", "<", "own")}
    hits = []
    for predictors in model._predictors:  # pylint: disable=protected-access
        nodes = predictors[0].nodes
        for op in ("<=", "<", "own"):
            values, hit = _hgb_traverse(nodes, X_test, op)
            stage_values[op].append(values)
        hits.append(hit)
    stage_values = {op: np.array(v) for op, v in stage_values.items()}
    init = raw_leq_model - stage_values["own"].sum(axis=0)
    _check_constant(init, "hgb")
    raws = [init + stage_values[op].sum(axis=0) for op in ("<=", "<")]
    alternate = np.arange(len(hits)) % 2
    raw_alt = init + np.where(alternate[:, None] == 0, stage_values["<="],
                              stage_values["<"]).sum(axis=0)
    rows.append(_row("hgb", y_test, link, raws, raw_alt, np.array(hits), is_classification))
    return rows
