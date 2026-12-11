"""
The statistical tools of the study.
"""

import numpy as np
from scipy.stats import t as t_dist
from scipy.stats import binomtest, combine_pvalues, wilcoxon

__all__ = ["corrected_resampled_ttest", "sign_test", "fisher_combination", "holm",
           "gini", "top_share", "wilcoxon_p", "wilson_interval"]


def corrected_resampled_ttest(diffs, test_train_ratio):
    """
    The corrected resampled t-test of Nadeau and Bengio (2003), two-sided.

    Args:
        diffs (array): the score differences of two methods on R resampled splits
        test_train_ratio (float): n_test / n_train of each split

    Returns:
        float, float: the p-value and the mean difference. With zero variance the p-value
                        is 1 if the mean is zero and 0 otherwise.
    """
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    mean_d = np.mean(diffs)
    var_d = np.var(diffs, ddof=1)
    if var_d == 0:
        return (1.0 if mean_d == 0 else 0.0), mean_d
    tstat = mean_d / np.sqrt(var_d * (1.0 / n + test_train_ratio))
    return 2 * t_dist.sf(np.abs(tstat), n - 1), mean_d


def sign_test(values):
    """
    Two-sided sign test of the values against a 50/50 split; exact zeros are ties.

    Returns:
        int, int, float: positives, negatives, p-value (nan without any non-tie)
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n_pos, n_neg = int(np.sum(values > 0)), int(np.sum(values < 0))
    if n_pos + n_neg == 0:
        return n_pos, n_neg, np.nan
    return n_pos, n_neg, binomtest(n_pos, n_pos + n_neg, 0.5).pvalue


def fisher_combination(p_values):
    """
    Fisher's combined p-value; nan entries are dropped, p-values are clipped at 1e-300.
    """
    p_values = np.asarray(p_values, dtype=float)
    p_values = p_values[~np.isnan(p_values)]
    if len(p_values) == 0:
        return np.nan
    return combine_pvalues(np.clip(p_values, 1e-300, 1.0), method="fisher")[1]


def holm(p_values):
    """
    Holm-adjusted p-values, in the order of the input; nan entries stay nan.
    """
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)
    valid = np.where(~np.isnan(p_values))[0]
    order = valid[np.argsort(p_values[valid])]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(order) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def gini(values):
    """
    The Gini coefficient of the absolute values (0: equal, towards 1: concentrated).
    """
    x = np.sort(np.abs(np.asarray(values, dtype=float)))
    if x.sum() == 0:
        return np.nan
    n = len(x)
    cum = np.cumsum(x)
    return (n + 1 - 2 * np.sum(cum) / cum[-1]) / n


def top_share(values, k):
    """
    The share of the total absolute value carried by the k largest entries.
    """
    x = np.sort(np.abs(np.asarray(values, dtype=float)))[::-1]
    return np.nan if x.sum() == 0 else x[:k].sum() / x.sum()


def wilcoxon_p(diffs):
    """
    Two-sided Wilcoxon signed-rank p-value for independent paired differences
    (zero differences split between the signs); 1 if every difference is zero.
    """
    diffs = np.asarray(diffs, dtype=float)
    if np.all(diffs == 0):
        return 1.0
    return float(wilcoxon(diffs, zero_method="zsplit").pvalue)


def wilson_interval(successes, n, level=0.95):
    """
    Wilson score interval of a proportion.

    Returns:
        float, float: the lower and upper bound (nan, nan for n = 0)
    """
    if n == 0:
        return np.nan, np.nan
    z = float(np.sqrt(2) * __import__("scipy.special", fromlist=["erfinv"]).erfinv(level))
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)
