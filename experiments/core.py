"""
The computations of the real-data experiments: one nested outer split and lattice-node counts.

Predictions under both operators come from scikit-learn's own inference engine, applied to the
model with its thresholds shifted so that its '<=' implements the operator
(conditioning_bias.shift_tree), ties hidden by rounding included. The package's traversal is
used only to flag the records that reach a threshold equal to their value, and to count the
node visits of exact averaging.
"""

import numpy as np

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold, ShuffleSplit, StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score, r2_score

from conditioning_bias import apply, as_sklearn_values, is_tie, shift_tree

import config

SKLEARN_CLASSES = {
    "dtc": DecisionTreeClassifier, "rfc": RandomForestClassifier,
    "dtr": DecisionTreeRegressor, "rfr": RandomForestRegressor,
}


def score(y_true, y_pred, is_classification):
    """ROC AUC for classification, r2 for regression."""
    return roc_auc_score(y_true, y_pred) if is_classification else r2_score(y_true, y_pred)


def outer_splits(estimator, X, y, n_repeats):
    """
    The outer evaluation splits: repeated random holdout, stratified for classification.
    The first k splits are the same for every n_repeats >= k.
    """
    if config.IS_CLASSIFICATION[estimator]:
        validator = StratifiedShuffleSplit(n_splits=n_repeats, train_size=config.TRAIN_SIZE,
                                           random_state=config.RANDOM_SEED)
        return list(validator.split(X, y))
    validator = ShuffleSplit(n_splits=n_repeats, train_size=config.TRAIN_SIZE,
                             random_state=config.RANDOM_SEED)
    return list(validator.split(X))


def fit(estimator, X, y, max_depth):
    """Fits the tree or forest; returns the list of its trees (a tree is a forest of one)."""
    model = SKLEARN_CLASSES[estimator](
        max_depth=max_depth, min_samples_leaf=1, random_state=config.RANDOM_SEED).fit(X, y)
    return model.estimators_ if config.IS_FOREST[estimator] else [model]


def tree_predictions(trees, X, is_classification):
    """
    Per-tree predictions under both operators, from scikit-learn: shape (2, n_trees, n).
    Index 0 is '<=', index 1 is '<'. Each comes from scikit-learn's own prediction of the tree
    with its thresholds shifted (``shift_tree``), so that a record at a threshold, up to the
    rounding of a mid-point computed from single precision values, goes left under '<=' and
    right under '<'.
    """
    X = as_sklearn_values(X)
    out = np.empty((2, len(trees), X.shape[0]))
    for idx, tree in enumerate(trees):
        for op, operator in enumerate(("<=", "<")):
            shifted = shift_tree(tree, operator)
            out[op, idx] = (shifted.predict_proba(X)[:, 1] if is_classification
                            else shifted.predict(X))
    return out


def node_depths(tree):
    """The depth of every node of a fitted tree (root = 0)."""
    tree_ = tree.tree_
    depth = np.zeros(tree_.node_count, dtype=np.int64)
    for node in range(tree_.node_count):
        for child in (tree_.children_left[node], tree_.children_right[node]):
            if child != -1:
                depth[child] = depth[node] + 1
    return depth


def hits_and_visits(tree, X):
    """
    For one tree: the records reaching a node whose threshold equals their value, and the node
    visits of a single '<=' traversal and of exact averaging with the lazy second traversal.

    Exact averaging follows the '<=' path; a record that reaches a tie is traversed again with
    '<' from the first tie on (the paths coincide before it). Visits count internal nodes.

    Returns:
        np.array(bool), int, int: hit flags, visits of one traversal, visits of exact averaging
    """
    X = as_sklearn_values(X)
    tree_ = tree.tree_
    leaf = tree_.children_left == tree_.children_right
    depth = node_depths(tree)
    nodes = np.zeros(X.shape[0], dtype=np.intp)
    first_tie_depth = np.full(X.shape[0], -1)
    rows = np.arange(X.shape[0])
    while True:
        active = ~leaf[nodes]
        if not np.any(active):
            break
        idx = rows[active]
        current = nodes[idx]
        values = X[idx, tree_.feature[current]]
        threshold = tree_.threshold[current]
        tie = is_tie(values, threshold)
        new_tie = idx[tie & (first_tie_depth[idx] < 0)]
        first_tie_depth[new_tie] = depth[nodes[new_tie]]
        nodes[idx] = np.where((values <= threshold) | tie, tree_.children_left[current],
                              tree_.children_right[current])
    hit = first_tie_depth >= 0
    visits_single = int(depth[nodes].sum())
    extra = 0
    if np.any(hit):
        leaves_lt = apply(X[hit], tree, operator="<")
        extra = int((depth[leaves_lt] - first_tie_depth[hit]).sum())
    return hit, visits_single, visits_single + extra


def lattice_counts(trees, X_train):
    """
    Counts the internal nodes whose threshold equals an observed training value of its feature.

    Returns:
        int, int: internal nodes, nodes with an equal value
    """
    X_train = as_sklearn_values(X_train)
    uniques = [np.unique(X_train[:, f]) for f in range(X_train.shape[1])]
    n_internal = n_exact = 0
    for tree in trees:
        tree_ = tree.tree_
        internal = tree_.children_left != tree_.children_right
        n_internal += int(internal.sum())
        features, thresholds = tree_.feature[internal], tree_.threshold[internal]
        for f in np.unique(features):
            t = thresholds[features == f]
            u = uniques[f]
            pos = np.clip(np.searchsorted(u, t), 0, len(u) - 1)
            n_exact += int(np.sum(u[pos] == t))
    return n_internal, n_exact


def _inner_splits(X_train, y_train, is_classification):
    if is_classification:
        n_minority = int(min(np.sum(y_train == c) for c in np.unique(y_train)))
        inner_k = min(config.INNER_FOLDS, n_minority) if n_minority >= 2 else 2
        inner_cv = StratifiedKFold(n_splits=inner_k, shuffle=True,
                                   random_state=config.RANDOM_SEED)
        return list(inner_cv.split(X_train, y_train))
    inner_cv = KFold(n_splits=config.INNER_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    return list(inner_cv.split(X_train))


def nested_fold(estimator, X, y, train_idx, test_idx):
    """
    One outer split of the real-data experiment.

    Inside the training portion, a cross-validation refits the model at every candidate depth
    and scores it with both operators; the depth with the best mean of the two scores is
    selected (so the depth does not favor either operator), then the operator with the better
    score at that depth. The model is refit at the selected depth on the whole training portion,
    as a final model would be, and predicts the test portion with '<=', '<', their exact
    average, and, for forests, the half-and-half average.

    Returns:
        dict: per-instance arrays (keys starting with 'i_') and per-split scalars ('s_')
    """
    is_forest = config.IS_FOREST[estimator]
    is_classification = config.IS_CLASSIFICATION[estimator]
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # --- nested selection, with a real refit for every candidate depth
    scores = {(d, op): [] for d in config.MAX_DEPTH_GRID for op in (0, 1)}
    for inner_train, inner_val in _inner_splits(X_train, y_train, is_classification):
        for depth in config.MAX_DEPTH_GRID:
            trees = fit(estimator, X_train[inner_train], y_train[inner_train], depth)
            preds = tree_predictions(trees, X_train[inner_val], is_classification).mean(axis=1)
            for op in (0, 1):
                scores[(depth, op)].append(score(y_train[inner_val], preds[op],
                                                 is_classification))
    neutral = {d: (np.mean(scores[(d, 0)]) + np.mean(scores[(d, 1)])) / 2
               for d in config.MAX_DEPTH_GRID}
    best_depth = max(config.MAX_DEPTH_GRID, key=neutral.get)
    inner_leq, inner_lt = np.mean(scores[(best_depth, 0)]), np.mean(scores[(best_depth, 1)])

    # --- final model and its predictions on the held-out portion
    trees = fit(estimator, X_train, y_train, best_depth)
    per_tree = tree_predictions(trees, X_test, is_classification)
    p_leq, p_lt = per_tree[0].mean(axis=0), per_tree[1].mean(axis=0)
    if is_forest:
        n_half = len(trees) // 2
        p_avg_half = (per_tree[0, :n_half].mean(axis=0) + per_tree[1, n_half:].mean(axis=0)) / 2
    else:
        p_avg_half = np.full(len(test_idx), np.nan)

    hits, visits_single, visits_exact = [], 0, 0
    for tree in trees:
        hit, single, exact = hits_and_visits(tree, X_test)
        hits.append(hit)
        visits_single += single
        visits_exact += exact
    hits = np.array(hits)

    n_internal, n_exact = lattice_counts(trees, X_train)
    unc = (n_internal, n_exact) if best_depth is None else lattice_counts(
        fit(estimator, X_train, y_train, None), X_train)

    return {
        "i_index": test_idx.astype(np.int32),
        "i_y": np.asarray(y_test, dtype=float),
        "i_p_leq": p_leq, "i_p_lt": p_lt,
        "i_p_avg_full": (p_leq + p_lt) / 2, "i_p_avg_half": p_avg_half,
        "i_hit": hits.any(axis=0),
        "i_frac_trees_hit": hits.mean(axis=0),
        "s_depth": -1 if best_depth is None else int(best_depth),
        "s_inner_leq": inner_leq, "s_inner_lt": inner_lt,
        "s_inner_tie": int(inner_leq == inner_lt),
        "s_selected_lt": int(inner_lt > inner_leq),
        "s_n_internal": n_internal, "s_n_lattice": n_exact,
        "s_unc_n_internal": unc[0], "s_unc_n_lattice": unc[1],
        "s_visits_single": visits_single, "s_visits_exact": visits_exact,
    }


def modal_depth(depths):
    """The most frequently selected depth (-1: unconstrained); ties go to the grid order."""
    values, counts = np.unique(np.asarray(depths, dtype=int), return_counts=True)
    count = dict(zip(values.tolist(), counts.tolist()))
    grid = [-1 if d is None else d for d in config.MAX_DEPTH_GRID]
    return max(grid, key=lambda d: count.get(d, 0))


def full_data_counts(estimator, X, y, depth):
    """Lattice-node counts of a model fitted to all data at a depth (-1: unconstrained)."""
    return lattice_counts(fit(estimator, X, y, None if depth == -1 else depth), X)
