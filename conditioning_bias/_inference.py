"""
Traversal of fitted scikit-learn trees under either splitting operator.

scikit-learn routes a record to the left child when ``x[feature] <= threshold``; other
implementations use ``x[feature] < threshold``. The two operators route a record differently
only at a node whose threshold equals the record's value, so they agree up to the first such
node. The functions here traverse a tree under either operator, find those nodes, and obtain
the leaves of both operators with a second traversal of only the records that need one.
"""

import numpy as np

__all__ = [
    "is_tie",
    "as_sklearn_values",
    "apply",
    "apply_both",
    "threshold_hits",
    "decision_paths",
    "truncate_paths",
    "tree_inference",
]

OPERATORS = ("<=", "<")

# A record is at a threshold when its value equals the threshold rounded to single precision.
# scikit-learn compares single precision values with double precision thresholds, mid-points of
# two single precision values; a mid-point that is a lattice value, such as 0.2 between 0.1 and
# 0.3, can then differ from the record's single precision value by a rounding error (0.2000000067
# against 0.2000000030), and exact comparison would leave the side of the record to rounding.
# The error is less than one unit in the last place of single precision, so rounding the
# threshold to single precision recovers the tie, without a tolerance that continuous values
# could fall into by chance.


def is_tie(values, threshold) -> np.ndarray:
    """
    Whether the values, single precision values held as doubles, are at the threshold: equal to
    it rounded to single precision.

    Args:
        values (np.ndarray): feature values, rounded to single precision
        threshold (float | np.ndarray): the threshold(s), broadcast against the values

    Returns:
        np.ndarray(bool): the flags
    """
    return values == np.asarray(threshold, dtype=np.float32).astype(np.float64)


def _goes_left(values, threshold, operator):
    """'<=' sends a record at the threshold to the left child, '<' to the right one."""
    tie = is_tie(values, threshold)
    if operator == "<=":
        return (values <= threshold) | tie
    return (values < threshold) & ~tie


def as_sklearn_values(X) -> np.ndarray:
    """
    The feature values as scikit-learn's trees compare them.

    scikit-learn stores features in single precision and compares the single precision value,
    promoted to double, with the double precision threshold. Rounding here makes every
    traversal of this package make exactly the comparisons scikit-learn makes.

    Args:
        X (array-like): the feature vectors, shape (n_samples, n_features)

    Returns:
        np.ndarray: X rounded to single precision, as float64
    """
    return np.asarray(X, dtype=np.float32).astype(np.float64)


def _check_operator(operator):
    if operator not in OPERATORS:
        raise ValueError(f"operator must be one of {OPERATORS}, got {operator!r}")


def _traverse(X, tree, operator, max_depth=None, start=None, tie_nodes=False):
    """
    Traverses the tree under an operator.

    Args:
        start (np.ndarray(int) | None): the node each record starts from (default: the root)
        tie_nodes (bool): whether to return the first tie node of each path as well

    Returns:
        np.ndarray(int), np.ndarray(int)[, np.ndarray(int)]: the nodes reached, the depth of
            the first node on each path whose threshold equals the record's value (-1 if there
            is none), and, if tie_nodes, that node (-1 if there is none)
    """
    tree_ = tree.tree_
    leaf = tree_.children_left == tree_.children_right
    nodes = (np.zeros(X.shape[0], dtype=np.intp) if start is None
             else np.asarray(start, dtype=np.intp).copy())
    depth = np.zeros(X.shape[0], dtype=np.int64)
    first_tie = np.full(X.shape[0], -1, dtype=np.int64)
    first_tie_node = np.full(X.shape[0], -1, dtype=np.intp)
    rows = np.arange(X.shape[0])

    while True:
        active = ~leaf[nodes]
        if max_depth is not None:
            active &= depth < max_depth
        if not np.any(active):
            break
        idx = rows[active]
        current = nodes[idx]
        values = X[idx, tree_.feature[current]]
        threshold = tree_.threshold[current]
        new_tie = idx[is_tie(values, threshold) & (first_tie[idx] < 0)]
        first_tie[new_tie] = depth[new_tie]
        first_tie_node[new_tie] = nodes[new_tie]
        left = _goes_left(values, threshold, operator)
        nodes[idx] = np.where(left, tree_.children_left[current], tree_.children_right[current])
        depth[idx] += 1

    if tie_nodes:
        return nodes, first_tie, first_tie_node
    return nodes, first_tie


def apply(X, tree, operator: str = "<=", max_depth=None) -> np.ndarray:
    """
    The nodes a fitted tree routes the records to under an operator.

    Args:
        X (array-like): the feature vectors
        tree (DecisionTreeClassifier | DecisionTreeRegressor): a fitted tree
        operator (str): '<=' (scikit-learn's) or '<'
        max_depth (int | None): if set, the traversal stops at this depth (root = 0), and the
            node reached is returned in place of a leaf

    Returns:
        np.ndarray(int): node indices; with ``operator='<='`` and no depth limit these are the
            leaves of ``tree.apply(X)``
    """
    _check_operator(operator)
    return _traverse(as_sklearn_values(X), tree, operator, max_depth)[0]


def apply_both(X, tree):
    """
    The leaves reached under both operators, with a second traversal only where needed.

    One '<=' traversal finds the leaves and, for every record, the first node whose threshold
    equals its value. Up to that node the two routes coincide; only the records that met such a
    node continue with '<' from its right child, where '<' sends a record equal to the
    threshold. Exact averaging of the operators therefore costs one traversal plus the rest of
    the route below the tie for a typically small share of the records.

    Args:
        X (array-like): the feature vectors
        tree (DecisionTreeClassifier | DecisionTreeRegressor): a fitted tree

    Returns:
        np.ndarray(int), np.ndarray(int), np.ndarray(bool): the '<=' leaves, the '<' leaves,
            and the flags of the records traversed twice
    """
    X = as_sklearn_values(X)
    leaves_leq, first_tie, tie_node = _traverse(X, tree, "<=", tie_nodes=True)
    hit = first_tie >= 0
    leaves_lt = leaves_leq.copy()
    if np.any(hit):
        resume = tree.tree_.children_right[tie_node[hit]]
        leaves_lt[hit] = _traverse(X[hit], tree, "<", start=resume)[0]
    return leaves_leq, leaves_lt, hit


def threshold_hits(X, tree) -> np.ndarray:
    """
    Flags the records whose prediction can depend on the operator.

    A record is flagged if its path reaches a node whose threshold equals the record's value
    of the split feature. The paths of the two operators coincide up to the first such node,
    so the operators can predict differently only for flagged records.

    Args:
        X (array-like): the feature vectors
        tree (DecisionTreeClassifier | DecisionTreeRegressor): a fitted tree

    Returns:
        np.ndarray(bool): the flags
    """
    return _traverse(as_sklearn_values(X), tree, "<=")[1] >= 0


def decision_paths(X, tree, operator: str = "<=") -> np.ndarray:
    """
    The node visited by each record at every depth level of the tree.

    One traversal gives the prediction at any depth limit: the node a traversal truncated at
    depth ``d`` stops in is ``paths[min(d, len(paths) - 1)]``; see ``truncate_paths``.

    Args:
        X (array-like): the feature vectors
        tree (DecisionTreeClassifier | DecisionTreeRegressor): a fitted tree
        operator (str): '<=' or '<'

    Returns:
        np.ndarray(int): node indices of shape (n_levels, n_samples); records that reached a
            leaf keep it at the deeper levels
    """
    _check_operator(operator)
    X = as_sklearn_values(X)
    tree_ = tree.tree_
    leaf = tree_.children_left == tree_.children_right
    nodes = np.zeros(X.shape[0], dtype=np.intp)
    rows = np.arange(X.shape[0])
    levels = [nodes.copy()]
    while True:
        active = ~leaf[nodes]
        if not np.any(active):
            break
        idx = rows[active]
        current = nodes[idx]
        values = X[idx, tree_.feature[current]]
        threshold = tree_.threshold[current]
        left = _goes_left(values, threshold, operator)
        nodes[idx] = np.where(left, tree_.children_left[current], tree_.children_right[current])
        levels.append(nodes.copy())
    return np.array(levels)


def truncate_paths(paths, max_depth=None) -> np.ndarray:
    """
    The nodes a traversal limited to ``max_depth`` stops in.

    Args:
        paths (np.ndarray): the output of ``decision_paths``
        max_depth (int | None): the depth limit (root = 0), None for no limit

    Returns:
        np.ndarray(int): the node indices
    """
    if max_depth is None:
        return paths[-1]
    return paths[min(max_depth, paths.shape[0] - 1)]


def tree_inference(*, X, tree, operator: str = "<=", max_depth=None) -> np.ndarray:
    """
    The statistics stored in the nodes the records reach under an operator.

    Args:
        X (array-like): the feature vectors
        tree (DecisionTreeClassifier | DecisionTreeRegressor): a fitted tree
        operator (str): '<=' or '<'
        max_depth (int | None): optional traversal depth limit, see ``apply``

    Returns:
        np.ndarray: ``tree.tree_.value`` of the nodes reached, shape (n_samples, n_classes)
            for classifiers and (n_samples, 1) for regressors
    """
    return tree.tree_.value[apply(X, tree, operator, max_depth), 0, :]
