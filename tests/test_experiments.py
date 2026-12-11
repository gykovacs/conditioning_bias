"""
Tests of the statistics and the core computations of the experiment pipeline
"""

import numpy as np
import pytest
from scipy.stats import t as t_dist
from sklearn.tree import DecisionTreeRegressor

import config
import core
import stats
import synthetic


def test_corrected_ttest_hand_computed():
    """
    The corrected resampled t-test against a case worked out by hand
    """
    diffs = [1.0, 2.0, 3.0, 4.0]
    tstat = 2.5 / np.sqrt((5.0 / 3.0) * (1.0 / 4.0 + 1.0 / 9.0))
    expected = 2 * t_dist.sf(tstat, 3)
    p_value, mean = stats.corrected_resampled_ttest(diffs, 1.0 / 9.0)
    assert mean == 2.5
    assert p_value == pytest.approx(expected, abs=1e-15)
    assert p_value > stats.corrected_resampled_ttest(diffs, 0.0)[0]


def test_corrected_ttest_degenerate():
    """
    Zero variance: identical methods give p = 1, a constant nonzero difference p = 0
    """
    assert stats.corrected_resampled_ttest([0.0, 0.0, 0.0], 1 / 9) == (1.0, 0.0)
    assert stats.corrected_resampled_ttest([0.5, 0.5, 0.5], 1 / 9) == (0.0, 0.5)


def test_sign_test_fisher_holm_gini():
    """
    Ties are left out of the sign test; Fisher drops missing p-values; Holm and Gini on
    textbook cases
    """
    n_pos, n_neg, p_value = stats.sign_test([1.0, 2.0, 0.0, -1.0, np.nan, 3.0])
    assert (n_pos, n_neg) == (3, 1)
    assert p_value == pytest.approx(0.625)
    assert np.isnan(stats.sign_test([0.0, 0.0])[2])
    assert stats.fisher_combination([1.0, 1.0, np.nan]) == pytest.approx(1.0)
    np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03, np.nan])[:3], [0.03, 0.06, 0.06])
    assert stats.gini([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert stats.gini([0.0, 0.0, 0.0, 1.0]) == pytest.approx(0.75)


def test_lattice_counts_against_brute_force():
    """
    The vectorised node count equals the node-by-node definition
    """
    rng = np.random.RandomState(5)
    X = np.column_stack([rng.randint(0, 12, size=300).astype(float),
                         np.round(rng.random_sample(300), 1), rng.normal(size=300)])
    X = X.astype(np.float32).astype(np.float64)
    tree = DecisionTreeRegressor(random_state=5).fit(X, rng.random_sample(300))
    n_internal = n_exact = 0
    for node in np.where(tree.tree_.children_left != tree.tree_.children_right)[0]:
        n_internal += 1
        n_exact += bool(np.any(X[:, tree.tree_.feature[node]] == tree.tree_.threshold[node]))
    assert core.lattice_counts([tree], X) == (n_internal, n_exact)
    assert 0 < n_exact < n_internal


def test_hits_and_visits():
    """
    Hit flags match the package; exact averaging costs at least one traversal and is
    counted from the first tie on
    """
    from conditioning_bias import threshold_hits  # pylint: disable=import-outside-toplevel
    X, y = synthetic.make_regression(300, domain_size=11, random_state=2)
    X_test, _ = synthetic.make_regression(500, domain_size=11, random_state=3)
    tree = DecisionTreeRegressor(random_state=5).fit(X, y)
    hit, single, exact = core.hits_and_visits(tree, X_test)
    np.testing.assert_array_equal(hit, threshold_hits(X_test, tree))
    assert hit.any() and single < exact < 2 * single


@pytest.mark.parametrize("estimator", ["dtc", "dtr", "rfc", "rfr"])
def test_nested_fold(estimator):
    """
    One outer split: shapes, and the properties the analysis relies on
    """
    make = (synthetic.make_classification if config.IS_CLASSIFICATION[estimator]
            else synthetic.make_regression)
    X, y = make(120, domain_size=11, random_state=3)
    X = X.astype(np.float32).astype(np.float64)
    train, test = core.outer_splits(estimator, X, y, 2)[0]
    fold = core.nested_fold(estimator, X, y, train, test)
    assert len(fold["i_y"]) == len(test) == 12
    np.testing.assert_array_equal(fold["i_p_leq"][~fold["i_hit"]], fold["i_p_lt"][~fold["i_hit"]])
    np.testing.assert_allclose(fold["i_p_avg_full"], (fold["i_p_leq"] + fold["i_p_lt"]) / 2)
    assert np.all(np.isnan(fold["i_p_avg_half"])) != config.IS_FOREST[estimator]
    assert fold["s_depth"] in [-1] + list(range(2, 16))
    assert fold["s_n_lattice"] <= fold["s_n_internal"]
    assert fold["s_visits_single"] <= fold["s_visits_exact"]


def test_outer_splits_are_nested():
    """
    The first splits do not depend on how many are requested
    """
    X, y = synthetic.make_regression(50, random_state=1)
    few, many = core.outer_splits("dtr", X, y, 3), core.outer_splits("dtr", X, y, 10)
    for (train_a, test_a), (train_b, test_b) in zip(few, many):
        assert np.array_equal(train_a, train_b) and np.array_equal(test_a, test_b)


def test_negative_control():
    """
    With a continuous feature in place of the equidistant one the operators agree
    """
    X, y = synthetic.make_regression(300, domain_size=None, random_state=2)
    X_test, _ = synthetic.make_regression(2000, domain_size=None, random_state=3)
    tree = DecisionTreeRegressor(random_state=5).fit(X, y)
    preds = core.tree_predictions([tree], X_test, False)
    np.testing.assert_array_equal(preds[0], preds[1])


def test_synthetic_configs_and_seeds():
    """
    Configurations are distinct, and no two replicates or roles share a random stream
    """
    import run_synthetic  # pylint: disable=import-outside-toplevel
    configs = config.synthetic_configs()
    keys = [run_synthetic.config_key(c) for c in configs]
    assert len(set(keys)) == len(keys)
    all_seeds = [s for c in configs[:5] for rep in range(50) for s in run_synthetic.seeds(c, rep)]
    assert len(set(all_seeds)) == len(all_seeds)
