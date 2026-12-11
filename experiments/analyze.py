"""
Derives every statistic of the paper from the raw results.

  python analyze.py

Reads <results-dir>/raw/, writes <results-dir>/derived/*.csv.

A "final model" is one outer split of the real-data experiment (a model refit on the training
portion, scored on the held-out portion) or one replicate of the synthetic experiment (a model
fitted once, scored on 50,000 fresh records, i.e. at the population level). For a final model:

  s_leq, s_lt   scores under the two operators: 1 - Brier score for classification (AUC is
                computed as the secondary metric, a_*), r2 for regression
  s_mid         (s_leq + s_lt) / 2: the expected score of an operator chosen without knowing
                which one is better, the common reference of every comparison
  stake         |s_leq - s_lt|: what is at stake in the choice of operator
  s_avg         the exact average of the two operators' predictions (the proposed method)
  s_half        forests only: half of the trees with each operator

Comparisons (fixed before the experiments; none takes a minimum or maximum over operators):

  A1  s_leq - s_lt             is either operator better? (test, and a confidence interval)
  A2  stake                     how much is at stake (descriptive, including its tail)
  A3  s_avg - s_mid             does averaging change the expected score?
  A4  s_avg - s_leq, s_avg - s_lt   averaging against each operator
  A5  s_sel - s_avg             nested operator selection against averaging
  A6  downside of each method relative to s_mid: mean of max(0, s_mid - s), its tail, and
      how much of the operators' downside averaging removes
  A7  A1 and A3 restricted to the records that reach a threshold equal to their value
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

import config
import core
import stats

COMPARISONS = {
    "A1": ("s_leq", "s_lt"),
    "A3": ("s_avg", "s_mid"),
    "A4leq": ("s_avg", "s_leq"),
    "A4lt": ("s_avg", "s_lt"),
    "A5": ("s_sel", "s_avg"),
    "half_vs_mid": ("s_half", "s_mid"),
}
HIT_COMPARISONS = {"A1hit": ("h_leq", "h_lt"), "A3hit": ("h_avg", "h_mid")}
THRESHOLDS = {"milli": 1e-3, "centi": 1e-2}


def _write(frame, results_dir, name):
    path = os.path.join(results_dir, "derived", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {path} ({len(frame)} rows)")


def pool_names(pool):
    """Dataset names of a pool in manifest order."""
    manifest = pd.read_csv(config.MANIFEST_PATH)
    return manifest[manifest["pool"] == pool]["name"].tolist()


# ---------------------------------------------------------------------------------------------
# risk of a set of final models (shared by real and synthetic data)
# ---------------------------------------------------------------------------------------------
def risk(frame, methods):
    """
    The stake and the downside of each method, relative to s_mid, over a set of final models.

    Args:
        frame (pd.DataFrame): one row per final model with s_leq, s_lt, s_mid and the methods
        methods (dict): name -> score column; the operators are summarized jointly as 'op'

    Returns:
        dict: stake statistics, and per method the downside (mean shortfall below s_mid), the
              shares of models falling short by more than 1e-3 and 1e-2, and the 1% quantile
    """
    stake = (frame["s_leq"] - frame["s_lt"]).abs()
    out = {"n_models": len(frame), "stake_mean": stake.mean(), "stake_q90": stake.quantile(0.9),
           "stake_q99": stake.quantile(0.99), "stake_max": stake.max()}
    for tag, threshold in THRESHOLDS.items():
        out[f"stake_share_{tag}"] = float((stake > threshold).mean())
        low, high = stats.wilson_interval(int((stake > threshold).sum()), len(stake))
        out[f"stake_share_{tag}_low"], out[f"stake_share_{tag}_high"] = low, high
    shortfalls = {"op": pd.concat([(frame["s_mid"] - frame["s_leq"]).clip(lower=0),
                                   (frame["s_mid"] - frame["s_lt"]).clip(lower=0)])}
    for name, column in methods.items():
        if column in frame and frame[column].notna().any():
            shortfalls[name] = (frame["s_mid"] - frame[column]).clip(lower=0)
    for name, shortfall in shortfalls.items():
        out[f"down_{name}"] = shortfall.mean()
        out[f"down_{name}_q99"] = shortfall.quantile(0.99)
        out[f"down_{name}_max"] = shortfall.max()
        out[f"down_{name}_share_any"] = float((shortfall > 0).mean())
        for tag, threshold in THRESHOLDS.items():
            out[f"down_{name}_share_{tag}"] = float((shortfall > threshold).mean())
    for name in shortfalls:
        if name != "op":
            out[f"removed_{name}"] = (1 - out[f"down_{name}"] / out["down_op"]
                                      if out["down_op"] > 0 else np.nan)
    # where the average lands relative to the two operators (descriptive)
    if "s_avg" in frame:
        differ = frame["s_leq"] != frame["s_lt"]
        low = np.minimum(frame["s_leq"], frame["s_lt"])
        high = np.maximum(frame["s_leq"], frame["s_lt"])
        out["share_differ"] = float(differ.mean())
        out["avg_above_both"] = float((frame["s_avg"] > high).mean())
        out["avg_below_both"] = float((frame["s_avg"] < low).mean())
    return out


# ---------------------------------------------------------------------------------------------
# real data
# ---------------------------------------------------------------------------------------------
def per_split_scores(data):
    """The scores of every outer split of one estimator and dataset."""
    estimator = str(data["estimator"])
    is_classification = config.IS_CLASSIFICATION[estimator]
    is_forest = config.IS_FOREST[estimator]
    split_of = data["i_split"]
    hit_all = data["i_hit"]
    # the operators can route a record differently only where it meets a threshold equal to
    # its value; anything else is a bug
    if not np.array_equal(data["i_p_leq"][~hit_all], data["i_p_lt"][~hit_all]):
        raise AssertionError(f"{estimator}/{data['name']}: the operators differ on a record "
                             "that reaches no threshold equal to its value")
    rows = []
    for split in range(int(data["n_repeats"])):
        mask = split_of == split
        y = data["i_y"][mask]
        preds = {"leq": data["i_p_leq"][mask], "lt": data["i_p_lt"][mask],
                 "avg": data["i_p_avg_full"][mask], "half": data["i_p_avg_half"][mask]}
        hit = hit_all[mask]
        row = {"split": split, "n_test": int(mask.sum()), "n_hit": int(hit.sum()),
               "n_changed": int(np.sum(preds["leq"] != preds["lt"]))}
        for key, pred in preds.items():
            usable = key != "half" or is_forest
            row[f"s_{key}"] = primary_score(y, pred, is_classification) if usable else np.nan
            row[f"a_{key}"] = (core.score(y, pred, True) if usable and is_classification
                               else np.nan)
        row["s_mid"] = (row["s_leq"] + row["s_lt"]) / 2
        row["a_mid"] = (row["a_leq"] + row["a_lt"]) / 2
        row["s_sel"] = row["s_lt"] if data["s_selected_lt"][split] else row["s_leq"]
        row["n_flipped"] = (int(np.sum((preds["leq"] > 0.5) != (preds["lt"] > 0.5)))
                            if is_classification else 0)

        scorable = hit.sum() >= config.MIN_HIT_FOR_SCORE
        for key in ["leq", "lt", "avg"]:
            row[f"h_{key}"] = (primary_score(y[hit], preds[key][hit], is_classification)
                               if scorable else np.nan)
        row["h_mid"] = (row["h_leq"] + row["h_lt"]) / 2
        for key in ["depth", "selected_lt", "inner_tie", "inner_leq", "inner_lt", "n_internal",
                    "n_lattice", "unc_n_internal", "unc_n_lattice", "visits_single",
                    "visits_exact"]:
            row[key] = data[f"s_{key}"][split]
        rows.append(row)
    return pd.DataFrame(rows)


def primary_score(y, pred, is_classification):
    """
    The primary score: 1 - Brier score for classification (the Brier score is a proper scoring
    rule of the predicted probabilities; 1 - BS is higher-is-better, like r2) and r2 for
    regression.
    """
    if is_classification:
        return 1.0 - float(np.mean((np.asarray(pred) - np.asarray(y)) ** 2))
    return core.score(y, pred, False)


def as_auc(frame):
    """The same final models, scored by AUC (the secondary classification metric)."""
    renamed = frame.copy()
    for key in ["leq", "lt", "avg", "half", "mid"]:
        renamed[f"s_{key}"] = frame[f"a_{key}"]
    return renamed


def _ratio(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else 0.0


def corrected_ci(diffs, level=0.95):
    """Confidence interval of the mean difference with the Nadeau-Bengio variance correction."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    half = t_dist.ppf(0.5 + level / 2, n - 1) * np.sqrt(
        np.var(diffs, ddof=1) * (1.0 / n + config.TEST_TRAIN_RATIO))
    return diffs.mean() - half, diffs.mean() + half


def dataset_summary(splits, data):
    """One row of statistics for an estimator and dataset."""
    row = {"n_splits": len(splits), "n_test": float(splits["n_test"].mean())}
    for key in ["s_leq", "s_lt", "s_avg", "s_half", "s_sel", "s_mid"]:
        row[f"mean_{key[2:]}"] = splits[key].mean()
    for name, (a, b) in COMPARISONS.items():
        diffs = splits[a] - splits[b]
        if diffs.isna().all():
            row[f"{name}_mean"], row[f"{name}_p"] = np.nan, np.nan
            continue
        p, mean = stats.corrected_resampled_ttest(diffs, config.TEST_TRAIN_RATIO)
        row[f"{name}_mean"], row[f"{name}_p"] = mean, p
    row["A1_ci_low"], row["A1_ci_high"] = corrected_ci(splits["s_leq"] - splits["s_lt"])

    row.update(risk(splits, {"avg": "s_avg", "half": "s_half"}))
    if splits["a_leq"].notna().any():
        auc = as_auc(splits)
        row.update({f"auc_{key}": value for key, value in
                    risk(auc, {"avg": "s_avg", "half": "s_half"}).items()})
        for name in ["A1", "A3"]:
            a, b = COMPARISONS[name]
            p, mean = stats.corrected_resampled_ttest(auc[a] - auc[b], config.TEST_TRAIN_RATIO)
            row[f"auc_{name}_mean"], row[f"auc_{name}_p"] = mean, p
    row["share_decisions_flipped"] = _ratio(splits["n_flipped"].sum(), splits["n_test"].sum())
    row["share_instances_changed"] = _ratio(splits["n_changed"].sum(), splits["n_test"].sum())
    row["hit_rate"] = _ratio(splits["n_hit"].sum(), splits["n_test"].sum())

    # nested selection, on the splits where the inner cross-validation distinguished the
    # operators and the operators score differently on the test portion
    # judged by the metric the selection optimized (AUC for classification, r2 for regression)
    judged = as_auc(splits) if splits["a_leq"].notna().any() else splits
    informative = judged[(judged["inner_tie"] == 0) & (judged["s_leq"] != judged["s_lt"])]
    row["select_n_informative"] = len(informative)
    row["select_n_correct"] = int(((informative["s_lt"] > informative["s_leq"])
                                   == (informative["selected_lt"] == 1)).sum())
    row["select_hit_rate"] = (row["select_n_correct"] / len(informative)
                              if len(informative) else np.nan)
    row["share_inner_tie"] = float(splits["inner_tie"].mean())

    valid = splits.dropna(subset=["h_leq"])
    row["hit_n_valid_splits"] = len(valid)
    for name, (a, b) in HIT_COMPARISONS.items():
        if len(valid) >= config.MIN_SPLITS_FOR_HIT_TEST:
            p, mean = stats.corrected_resampled_ttest(valid[a] - valid[b],
                                                      config.TEST_TRAIN_RATIO)
        else:
            p, mean = np.nan, np.nan
        row[f"{name}_mean"], row[f"{name}_p"] = mean, p

    row["modal_depth"] = int(data["d_modal_depth"])
    row["share_modal_depth"] = float((splits["depth"] == row["modal_depth"]).mean())
    row["rho_selected"] = _ratio(splits["n_lattice"].sum(), splits["n_internal"].sum())
    row["rho_unconstrained"] = _ratio(splits["unc_n_lattice"].sum(),
                                      splits["unc_n_internal"].sum())
    row["exact_cost"] = _ratio(splits["visits_exact"].sum(), splits["visits_single"].sum())
    row["exact_cost_max_split"] = float((splits["visits_exact"]
                                         / splits["visits_single"].where(
                                             splits["visits_single"] > 0)).max())
    return row


def tost(values, margin):
    """Two one-sided t-tests of |mean| < margin; the larger p-value (small: equivalent)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2 or values.std(ddof=1) == 0:
        return np.nan
    se = values.std(ddof=1) / np.sqrt(n)
    lower = t_dist.sf((values.mean() + margin) / se, n - 1)
    upper = t_dist.cdf((values.mean() - margin) / se, n - 1)
    return float(max(lower, upper))


def clustered_share_interval(frame, column, threshold, n_boot=2000, level=0.95):
    """
    Bootstrap interval of the pooled share of final models with column > threshold, resampling
    datasets (the splits of a dataset overlap, so they are not independent).
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    groups = [g[column].values for _, g in frame.groupby("name")]
    shares = []
    for _ in range(n_boot):
        pick = rng.integers(len(groups), size=len(groups))
        values = np.concatenate([groups[i] for i in pick])
        shares.append(float((values > threshold).mean()))
    low, high = np.quantile(shares, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def meta_analysis(per_dataset):
    """Cross-dataset aggregation of every comparison, for each pool and estimator."""
    rows = []
    for (pool, estimator), group in per_dataset.groupby(["pool", "estimator"], sort=False):
        for name in list(COMPARISONS) + list(HIT_COMPARISONS) + ["auc_A1", "auc_A3"]:
            if f"{name}_mean" not in group:
                continue
            means = group[f"{name}_mean"].dropna()
            if means.empty:
                continue
            n_pos, n_neg, sign_p = stats.sign_test(means)
            n = len(means)
            ci = (means.mean() - t_dist.ppf(0.975, n - 1) * means.std(ddof=1) / np.sqrt(n),
                  means.mean() + t_dist.ppf(0.975, n - 1) * means.std(ddof=1) / np.sqrt(n)) \
                if n > 1 else (np.nan, np.nan)
            rows.append({
                "pool": pool, "estimator": estimator, "comparison": name,
                "n_datasets": n, "wins": n_pos, "losses": n_neg, "sign_p": sign_p,
                "n_significant": int((group[f"{name}_p"] < config.ALPHA).sum()),
                "n_significant_pos": int(((group[f"{name}_p"] < config.ALPHA)
                                          & (group[f"{name}_mean"] > 0)).sum()),
                "n_significant_neg": int(((group[f"{name}_p"] < config.ALPHA)
                                          & (group[f"{name}_mean"] < 0)).sum()),
                "mean_of_means": means.mean(), "ci_low": ci[0], "ci_high": ci[1],
                "median_mean": means.median(), "max_mean": means.max(), "min_mean": means.min(),
                # equivalence (two one-sided t-tests) of the mean of the per-dataset means
                # with zero, at margins on the scale of the stake
                "tost_p_milli": tost(means.values, 1e-3),
                "tost_p_half_milli": tost(means.values, 5e-4),
            })
    meta = pd.DataFrame(rows)
    # Holm across the four estimators of a pool, for the comparisons whose outcome is not
    # fixed by construction (A3 of regression trees is: Proposition 1)
    for column in ["sign_p", "tost_p_milli", "tost_p_half_milli"]:
        meta[f"{column}_holm"] = np.nan
        for (pool, comparison), idx in meta.groupby(["pool", "comparison"]).groups.items():
            meta.loc[idx, f"{column}_holm"] = stats.holm(meta.loc[idx, column].values)
    return meta


def risk_summary(per_split):
    """
    Risk over all final models (splits) of all datasets, per pool, estimator and metric: the
    primary metric (AUC or r2) and, for classification, the Brier score.
    """
    rows = []
    for (pool, estimator), group in per_split.groupby(["pool", "estimator"], sort=False):
        metrics = [("primary", group)]
        if config.IS_CLASSIFICATION[estimator]:
            metrics.append(("auc", as_auc(group)))
        for metric, frame in metrics:
            row = {"pool": pool, "estimator": estimator, "metric": metric,
                   "n_datasets": group["name"].nunique()}
            row.update(risk(frame, {"avg": "s_avg", "half": "s_half"}))
            stake = frame.assign(stake=(frame["s_leq"] - frame["s_lt"]).abs())
            for tag, threshold in THRESHOLDS.items():
                low, high = clustered_share_interval(stake, "stake", threshold)
                row[f"stake_share_{tag}_cl_low"], row[f"stake_share_{tag}_cl_high"] = low, high
                row[f"n_datasets_stake_{tag}"] = int(stake[stake["stake"] > threshold]["name"]
                                                     .nunique())
            rows.append(row)
    return pd.DataFrame(rows)


def analyze_selectability(results_dir):
    """
    E9: per estimator and process, the operator difference, how often each choice picks the
    operator that scores better on the population, and the mean score of each rule relative to
    the exact average, with standard errors (independent replicates).
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "raw", "selectability", "*.csv"))):
        frame = pd.read_csv(path)
        n = len(frame)
        diff = frame["s_leq"] - frame["s_lt"]
        better_lt = frame["s_lt"] > frame["s_leq"]
        differ = frame["s_lt"] != frame["s_leq"]
        fixed = "lt" if diff.mean() < 0 else "leq"
        row = {"estimator": frame["estimator"].iloc[0], "process": frame["process"].iloc[0],
               "n_rep": n, "op_diff_mean": diff.mean(), "op_diff_se": diff.std(ddof=1) / np.sqrt(n),
               "better_fixed": fixed,
               "cv_right": float(((frame["cv_choice"] == 1) == better_lt)[differ].mean()),
               "skew_right": float(((frame["skew_choice"] == 1) == better_lt)[differ].mean())}
        for rule in ["cv", "skew", fixed]:
            gain = frame[f"s_{rule}"] - frame["s_avg"]
            key = "fixed" if rule == fixed else rule
            row[f"{key}_minus_avg_mean"] = gain.mean()
            row[f"{key}_minus_avg_se"] = gain.std(ddof=1) / np.sqrt(n)
        rows.append(row)
    if rows:
        _write(pd.DataFrame(rows), results_dir, "selectability.csv")


def analyze_retrain(results_dir):
    """
    E10: per estimator and depth, how far the model retrained on the negated features is from
    the original model under '<' (Proposition 1 for an idealized learner says: nowhere), next to
    how far '<=' is from '<' (the operator).
    """
    rows = []
    seed_rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "raw", "retrain", "*.csv"))):
        frame = pd.read_csv(path)
        if os.path.basename(path).startswith("seeds_"):
            row = {"estimator": frame["estimator"].iloc[0], "n_rep": len(frame)}
            for column in frame.columns:
                if column.startswith(("feat_", "dir_")):
                    row[f"{column}_mean"] = frame[column].mean()
            seed_rows.append(row)
            continue
        retrain = (frame["s_retrain"] - frame["s_lt"]).abs()
        stake = (frame["s_leq"] - frame["s_lt"]).abs()
        rows.append({"estimator": frame["estimator"].iloc[0], "depth": frame["depth"].iloc[0],
                     "n_rep": len(frame),
                     "share_models_identical": float((frame["share_retrain_differ"] == 0).mean()),
                     "share_retrain_differ_mean": frame["share_retrain_differ"].mean(),
                     "share_op_differ_mean": frame["share_op_differ"].mean(),
                     "retrain_diff_mean": retrain.mean(), "stake_mean": stake.mean(),
                     "retrain_over_stake": _ratio(retrain.mean(), stake.mean()),
                     **_coding_average(frame, stake)})
    if rows:
        _write(pd.DataFrame(rows), results_dir, "retrain.csv")
    if seed_rows:
        _write(pd.DataFrame(seed_rows), results_dir, "retrain_seeds.csv")


def _coding_average(frame, stake):
    """
    The average over the two codings (original and retrained model, same operator) against the
    exact average of the operators, which it equals for a learner meeting Proposition 1: the
    mean difference with a Wilcoxon test, how much it still depends on the operator, its gain
    over the operators' mean next to that of the exact average, and how often it scores below
    the operators' mean, which the exact average never does under a convex loss.
    """
    if "s_coding_lt" not in frame:
        return {}
    op_mean = (frame["s_leq"] + frame["s_lt"]) / 2
    diff = frame["s_coding_lt"] - frame["s_avg"]
    op_dep = (frame["s_coding_lt"] - frame["s_coding_leq"]).abs()
    return {"coding_minus_avg_mean": diff.mean(),
            "coding_minus_avg_ci": 1.96 * diff.std(ddof=1) / np.sqrt(len(diff)),
            "coding_minus_avg_p": stats.wilcoxon_p(diff.values),
            "coding_minus_avg_abs_mean": diff.abs().mean(),
            "coding_opdep_mean": op_dep.mean(),
            "coding_opdep_over_stake": _ratio(op_dep.mean(), stake.mean()),
            "gain_avg_mean": (frame["s_avg"] - op_mean).mean(),
            "gain_coding_mean": (frame["s_coding_lt"] - op_mean).mean(),
            "share_coding_below_opmean": float((frame["s_coding_lt"] < op_mean - 1e-12).mean()),
            "four_minus_avg_mean": (frame["s_four"] - frame["s_avg"]).mean()}


def _arithmetic_triple(values):
    """Whether some observed value has observed values at equal distances on both sides."""
    i, k = np.triu_indices(len(values), 2)
    return bool(np.isin((values[i] + values[k]) / 2, values).any())


def feature_skew(row):
    """
    The median sample skewness of the susceptible features of a dataset (as encoded for the
    experiments); positive when small values are common.
    """
    import datasets  # pylint: disable=import-outside-toplevel
    from scipy.stats import skew  # pylint: disable=import-outside-toplevel
    X, _ = datasets.load_dataset(row)
    skews = []
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        if len(values) >= 3 and _arithmetic_triple(values):
            skews.append(float(skew(X[:, j])))
    return (float(np.median(skews)) if skews else np.nan), len(skews)


def skew_rule_real(results_dir):
    """
    The skew rule of E9 tested out of sample on the real datasets: per dataset, '<' when the
    median skewness of its susceptible features is positive, '<=' otherwise. Per estimator:
    the rank correlation of the skew with the mean s_leq - s_lt (negative if the rule holds), how
    often the rule picks the operator with the better mean, and the rule's mean score against
    the exact average and against '<=', across datasets (sign test, t-interval).
    """
    path = os.path.join(results_dir, "derived", "real_per_split.csv")
    if not os.path.exists(path):
        return
    from scipy.stats import spearmanr  # pylint: disable=import-outside-toplevel
    per_split = pd.read_csv(path)
    per_split = per_split[per_split["pool"] == "main"]
    manifest = pool_names("main")
    skews = {}
    for _, row in pd.read_csv(config.MANIFEST_PATH).iterrows():
        if row["name"] in manifest and row["pool"] == "main":
            skews[row["name"]] = feature_skew(row)
    rows = []
    for estimator, group in per_split.groupby("estimator", sort=False):
        group = group.assign(skew=group["name"].map(lambda n: skews[n][0]))
        group = group.assign(s_skew=np.where(group["skew"] > 0, group["s_lt"], group["s_leq"]))
        per_dataset = group.groupby("name").agg(
            skew=("skew", "first"), s_leq=("s_leq", "mean"), s_lt=("s_lt", "mean"),
            s_avg=("s_avg", "mean"), s_skew=("s_skew", "mean"))
        diff = per_dataset["s_leq"] - per_dataset["s_lt"]
        rho, rho_p = spearmanr(per_dataset["skew"], diff)
        decided = diff != 0
        right = ((per_dataset["skew"] > 0) == (diff < 0))[decided]
        row = {"estimator": estimator, "n_datasets": len(per_dataset),
               "n_positive_skew": int((per_dataset["skew"] > 0).sum()),
               "spearman_rho": float(rho), "spearman_p": float(rho_p),
               "n_decided": int(decided.sum()), "n_rule_right": int(right.sum()),
               "share_rule_right": float(right.mean())}
        for ref in ["avg", "leq"]:
            gain = per_dataset["s_skew"] - per_dataset[f"s_{ref}"]
            n_pos, n_neg, sign_p = stats.sign_test(gain)
            half = t_dist.ppf(0.975, len(gain) - 1) * gain.std(ddof=1) / np.sqrt(len(gain))
            row.update({f"skew_minus_{ref}_mean": gain.mean(),
                        f"skew_minus_{ref}_ci_low": gain.mean() - half,
                        f"skew_minus_{ref}_ci_high": gain.mean() + half,
                        f"skew_minus_{ref}_wins": n_pos, f"skew_minus_{ref}_losses": n_neg,
                        f"skew_minus_{ref}_sign_p": sign_p})
        rows.append(row)
    frame = pd.DataFrame(rows)
    for column in ["spearman_p", "skew_minus_avg_sign_p"]:
        frame[f"{column}_holm"] = stats.holm(frame[column].values)
    _write(frame, results_dir, "real_skew.csv")


def sensitivity_summary(results_dir):
    """
    The real-data tail of the stake under exclusions: all datasets; without the two datasets
    named by hand in the revision (concrete, boom-bikes); without plastic, the largest
    contributor to the tail of regression trees; with held-out portions of at least 30 records.
    """
    path = os.path.join(results_dir, "derived", "real_per_split.csv")
    if not os.path.exists(path):
        return
    frame = pd.read_csv(path)
    frame = frame[frame["pool"] == "main"].copy()
    frame["stake"] = (frame["s_leq"] - frame["s_lt"]).abs()
    filters = {"all": lambda f: f,
               "without_added": lambda f: f[~f["name"].isin(["concrete", "boom_bikes"])],
               "without_plastic": lambda f: f[f["name"] != "plastic"],
               "test_thirty": lambda f: f[f["n_test"] >= 30]}
    rows = []
    for tag, keep in filters.items():
        for estimator, group in keep(frame).groupby("estimator", sort=False):
            row = {"filter": tag, "estimator": estimator, "n_models": len(group),
                   "n_datasets": group["name"].nunique()}
            row.update(risk(group, {"avg": "s_avg", "half": "s_half"}))
            for name, threshold in THRESHOLDS.items():
                row[f"stake_share_{name}"] = float((group["stake"] > threshold).mean())
            row["changed_median"] = float(
                (group["n_changed"] / group["n_test"]).groupby(group["name"]).mean().median())
            rows.append(row)
    _write(pd.DataFrame(rows), results_dir, "real_sensitivity.csv")


def descriptive_summary(per_dataset):
    """Per pool and estimator: exposure, stake, cost and selection, across datasets."""
    rows = []
    for (pool, estimator), group in per_dataset.groupby(["pool", "estimator"], sort=False):
        stake = group["stake_mean"]
        row = {
            "pool": pool, "estimator": estimator, "n_datasets": len(group),
            "stake_median": stake.median(), "stake_max": stake.max(),
            "stake_n_zero": int((stake == 0).sum()),
            "stake_gini": stats.gini(stake.values),
            "stake_n_milli": int((stake > 1e-3).sum()),
            "stake_n_centi": int((stake > 1e-2).sum()),
            "stake_max_name": group.loc[stake.idxmax(), "name"],
            "stake_q99_max": group["stake_q99"].max(),
            "hit_rate_median": group["hit_rate"].median(), "hit_rate_max": group["hit_rate"].max(),
            "flipped_median": group["share_decisions_flipped"].median(),
            "flipped_mean": group["share_decisions_flipped"].mean(),
            "flipped_max": group["share_decisions_flipped"].max(),
            "changed_median": group["share_instances_changed"].median(),
            "changed_max": group["share_instances_changed"].max(),
            "rho_selected_mean": group["rho_selected"].mean(),
            "rho_unconstrained_mean": group["rho_unconstrained"].mean(),
            "A1_abs_median": group["A1_mean"].abs().median(),
            "exact_cost_median": group["exact_cost"].median(),
            "exact_cost_max": group["exact_cost"].max(),
            "exact_cost_max_split": group["exact_cost_max_split"].max(),
            "select_rate_pooled": _ratio(group["select_n_correct"].sum(),
                                         group["select_n_informative"].sum()),
            "select_n_informative": int(group["select_n_informative"].sum()),
            "select_rate_mean": group["select_hit_rate"].mean(),
            "share_inner_tie": group["share_inner_tie"].mean(),
            "A1_ci_within_milli": int(((group["A1_ci_low"] > -1e-3)
                                       & (group["A1_ci_high"] < 1e-3)).sum()),
            "A1_ci_within_centi": int(((group["A1_ci_low"] > -1e-2)
                                       & (group["A1_ci_high"] < 1e-2)).sum()),
            "n_test_median": group["n_test"].median(),
        }
        for a, b in [("stake_mean", "hit_rate"), ("stake_mean", "rho_selected"),
                     ("stake_mean", "n_test")]:
            varies = group[a].nunique() > 1 and group[b].nunique() > 1
            row[f"spearman_{a}__{b}"] = (group[a].corr(group[b], method="spearman")
                                         if varies else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_real(results_dir):
    """Per-split, per-dataset and cross-dataset results of the nested holdout runs."""
    all_splits, all_datasets = [], []
    for pool in ["main", "large", "excluded"]:
        order = {name: idx for idx, name in enumerate(pool_names(pool))}
        loaded = []
        for path in glob.glob(os.path.join(results_dir, "raw", "real", pool, "*.npz")):
            with np.load(path) as data:
                loaded.append({key: data[key] for key in data.files})
        loaded.sort(key=lambda d: (config.ESTIMATORS.index(str(d["estimator"])),
                                   order.get(str(d["name"]), len(order))))
        for data in loaded:
            ident = {"pool": pool, "estimator": str(data["estimator"]), "name": str(data["name"])}
            splits = per_split_scores(data)
            all_datasets.append({**ident, **dataset_summary(splits, data)})
            for position, (key, value) in enumerate(ident.items()):
                splits.insert(position, key, value)
            all_splits.append(splits)
    if not all_datasets:
        print("no real-data results found")
        return
    per_split = pd.concat(all_splits, ignore_index=True)
    per_dataset = pd.DataFrame(all_datasets)
    _write(per_split, results_dir, "real_per_split.csv")
    _write(per_dataset, results_dir, "real_per_dataset.csv")
    _write(meta_analysis(per_dataset), results_dir, "real_meta.csv")
    _write(descriptive_summary(per_dataset), results_dir, "real_descriptive.csv")
    _write(risk_summary(per_split), results_dir, "real_risk.csv")


# ---------------------------------------------------------------------------------------------
# synthetic
# ---------------------------------------------------------------------------------------------
def analyze_synthetic(results_dir):
    """One row per configuration; replicates are independent, so Wilcoxon needs no correction."""
    paths = sorted(glob.glob(os.path.join(results_dir, "raw", "synthetic", "*.csv")))
    if not paths:
        print("no synthetic results found")
        return
    rows = []
    for path in paths:
        frame = pd.read_csv(path)
        if config.IS_CLASSIFICATION[frame["estimator"].iloc[0]]:
            # stored as the negated Brier score; reported as 1 - Brier score
            for key in ["s_leq", "s_lt", "s_avg_full", "s_avg_half"]:
                frame[key] = 1.0 + frame[key]
        frame["s_mid"] = (frame["s_leq"] + frame["s_lt"]) / 2
        frame["s_avg"] = frame["s_avg_full"]
        frame["s_half"] = frame["s_avg_half"]
        auc = None
        if "a_leq" in frame and frame["a_leq"].notna().any():
            auc = frame.assign(s_leq=frame["a_leq"], s_lt=frame["a_lt"],
                               s_avg=frame["a_avg_full"], s_half=frame["a_avg_half"],
                               s_mid=(frame["a_leq"] + frame["a_lt"]) / 2)
        first = frame.iloc[0]
        row = {key: first[key] for key in ["config", "estimator", "domain_size", "depth",
                                           "n_train", "control"]}
        row["n_replicates"] = len(frame)
        for key in ["s_leq", "s_lt", "s_avg", "s_half"]:
            row[f"mean_{key[2:]}"] = frame[key].mean()
        for name, (a, b) in COMPARISONS.items():
            if name == "A5" or frame[a].isna().all():
                continue
            diffs = frame[a] - frame[b]
            row[f"{name}_mean"], row[f"{name}_p"] = diffs.mean(), stats.wilcoxon_p(diffs)
        row.update(risk(frame, {"avg": "s_avg", "half": "s_half"}))
        if auc is not None:
            row.update({f"auc_{key}": value for key, value in
                        risk(auc, {"avg": "s_avg", "half": "s_half"}).items()})
            row["flipped_mean"] = float(frame["n_flipped"].mean()) / config.SYNTH_N_TEST
        row["share_changed_mean"] = frame["share_changed"].mean()
        row["max_abs_operator_difference"] = (frame["s_leq"] - frame["s_lt"]).abs().max()
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["estimator_order"] = summary["estimator"].map(config.ESTIMATORS.index)
    summary["depth_order"] = summary["depth"].fillna(1e9)
    summary = summary.sort_values(["estimator_order", "control", "domain_size", "depth_order",
                                   "n_train"]).drop(columns=["estimator_order", "depth_order"])
    _write(summary, results_dir, "synthetic_summary.csv")

    # Negative control. scikit-learn compares features in single precision, so even a
    # continuous feature lies on a (very fine) lattice and rare exact ties remain possible.
    # Without a coarse lattice the effect must nevertheless vanish: fewer than 0.1% of the
    # predictions may change, and the stake must be at least 100 times smaller than in the
    # same setting with the lattice feature.
    control = summary[summary["control"].astype(bool)]
    for _, row in control.iterrows():
        lattice = summary[(summary["estimator"] == row["estimator"])
                          & (summary["domain_size"] == config.SYNTH_DEFAULT_DOMAIN)
                          & (summary["depth"] == row["depth"])
                          & (summary["n_train"] == row["n_train"])]
        if (row["share_changed_mean"] > 1e-3 or lattice.empty
                or row["stake_mean"] * 100 > lattice.iloc[0]["stake_mean"]):
            raise AssertionError(f"negative control failed for {row['estimator']}: the effect "
                                 "does not vanish without a lattice, which indicates a bug")


# ---------------------------------------------------------------------------------------------
# boosting
# ---------------------------------------------------------------------------------------------
def analyze_boosting(results_dir):
    """The gradient boosting pilot: exposure, stake, operator difference and averaging."""
    paths = sorted(glob.glob(os.path.join(results_dir, "raw", "boosting", "*.csv")))
    if not paths:
        print("no boosting results found")
        return
    frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    classification = frame["task"] == "classification"
    for key in ["s_leq", "s_lt", "s_avg_full", "s_avg_alt"]:
        # stored as the negated Brier score; reported as 1 - Brier score
        frame.loc[classification, key] = 1.0 + frame.loc[classification, key]
    frame["s_mid"] = (frame["s_leq"] + frame["s_lt"]) / 2
    frame["s_avg"] = frame["s_avg_full"]
    rows, per_dataset = [], []
    for (task, model), group in frame.groupby(["task", "model"], sort=False):
        datasets_rows = []
        for name, sub in group.groupby("name", sort=False):
            entry = {"task": task, "model": model, "name": name,
                     "share_changed": sub["share_changed"].mean(),
                     "share_hit": sub["share_hit"].mean()}
            for comparison, (a, b) in {"A1": ("s_leq", "s_lt"), "A3": ("s_avg", "s_mid"),
                                       "alt": ("s_avg_alt", "s_mid")}.items():
                p, mean = stats.corrected_resampled_ttest(sub[a] - sub[b],
                                                          config.TEST_TRAIN_RATIO)
                entry[f"{comparison}_mean"], entry[f"{comparison}_p"] = mean, p
            entry["stake_mean"] = (sub["s_leq"] - sub["s_lt"]).abs().mean()
            datasets_rows.append(entry)
        per = pd.DataFrame(datasets_rows)
        per_dataset.append(per)
        row = {"task": task, "model": model, "n_datasets": len(per),
               "changed_median": per["share_changed"].median(),
               "changed_max": per["share_changed"].max(),
               "n_datasets_changed": int((per["share_changed"] > 0).sum()),
               "stake_median": per["stake_mean"].median(), "stake_max": per["stake_mean"].max()}
        for comparison in ["A1", "A3", "alt"]:
            n_pos, n_neg, sign_p = stats.sign_test(per[f"{comparison}_mean"].values)
            row.update({f"{comparison}_wins": n_pos, f"{comparison}_losses": n_neg,
                        f"{comparison}_sign_p": sign_p,
                        f"{comparison}_n_sig": int((per[f"{comparison}_p"] < config.ALPHA).sum())})
        row.update(risk(group.assign(s_alt=group["s_avg_alt"]),
                        {"avg": "s_avg", "alt": "s_alt"}))
        if "a_leq" in group and group["a_leq"].notna().any():
            auc = group.assign(s_leq=group["a_leq"], s_lt=group["a_lt"],
                               s_avg=group["a_avg_full"], s_alt=group["a_avg_alt"],
                               s_mid=(group["a_leq"] + group["a_lt"]) / 2)
            row.update({f"auc_{key}": value for key, value in
                        risk(auc, {"avg": "s_avg", "alt": "s_alt"}).items()})
        if "n_flipped" in group:
            row["flipped_mean"] = float((group["n_flipped"] / group["n_test"]).mean())
        rows.append(row)
    _write(pd.concat(per_dataset, ignore_index=True), results_dir, "boosting_per_dataset.csv")
    _write(pd.DataFrame(rows), results_dir, "boosting_summary.csv")


# ---------------------------------------------------------------------------------------------
# hard decisions (classification)
# ---------------------------------------------------------------------------------------------
def examples_summary(results_dir):
    """
    Two illustrative cases from the held-out predictions of the main pool, in the units of the
    problem: the house prices predicted for real-estate-valuation (10,000 New Taiwan Dollars
    per ping), and the malignancy decisions for the patients of mammographic. Per estimator:
    the share of held-out records changed or flipped, the size of a change, and the share of
    final models changing some price by more than 1 and 5 units, or flipping some decision.
    """
    rows = []
    for name, estimators in [("real_estate_valuation", ["dtr", "rfr"]),
                             ("mammographic", ["dtc", "rfc"])]:
        for estimator in estimators:
            path = os.path.join(results_dir, "raw", "real", "main", f"{estimator}__{name}.npz")
            if not os.path.exists(path):
                continue
            with np.load(path) as data:
                split, p_leq, p_lt = data["i_split"], data["i_p_leq"], data["i_p_lt"]
                target = data["i_y"]
            splits = np.unique(split)
            row = {"name": name, "estimator": estimator, "n_models": len(splits)}
            if config.IS_CLASSIFICATION[estimator]:
                flip = (p_leq > 0.5) != (p_lt > 0.5)  # as in decisions_summary
                row.update({"share_flipped": flip.mean(),
                            "share_models_flip": np.mean([flip[split == s].any()
                                                          for s in splits])})
            else:
                diff = np.abs(p_leq - p_lt)
                changed = diff > 0
                largest = np.array([diff[split == s].max() for s in splits])
                row.update({"share_changed": changed.mean(),
                            "size_median": np.median(diff[changed]) if changed.any() else 0.0,
                            "size_max": diff.max(), "target_median": np.median(target),
                            "share_models_one": np.mean(largest > 1),
                            "share_models_five": np.mean(largest > 5)})
            rows.append(row)
    if rows:
        _write(pd.DataFrame(rows), results_dir, "real_examples.csv")


def decisions_summary(results_dir):
    """
    The decisions of the classifiers: scikit-learn predicts the first class with the largest
    probability, so a probability of exactly 0.5 is a tie decided by the order of the classes.
    Per pool and estimator, over the held-out records of all splits: the decisions the operator
    flips, how many of them the exact average turns into exact ties, and the accuracy of each
    rule.
    """
    rows = []
    for pool in ["main", "large"]:
        for estimator in ["dtc", "rfc"]:
            paths = glob.glob(os.path.join(results_dir, "raw", "real", pool,
                                           f"{estimator}__*.npz"))
            if not paths:
                continue
            y, p = [], {k: [] for k in ["leq", "lt", "avg_full", "avg_half"]}
            for path in paths:
                with np.load(path) as data:
                    y.append(data["i_y"])
                    for key in p:
                        p[key].append(data[f"i_p_{key}"])
            y = np.concatenate(y)
            p = {k: np.concatenate(v) for k, v in p.items()}
            decide = {k: (v > 0.5).astype(int) for k, v in p.items()}
            flipped = decide["leq"] != decide["lt"]
            tie = p["avg_full"] == 0.5
            row = {"pool": pool, "estimator": estimator, "n_records": len(y),
                   "n_flipped": int(flipped.sum()), "share_flipped": float(flipped.mean()),
                   "n_avg_tie": int(tie.sum()),
                   "n_flipped_to_tie": int((flipped & tie).sum()),
                   "share_flips_to_tie": _ratio((flipped & tie).sum(), flipped.sum())}
            for key in ["leq", "lt", "avg_full"]:
                row[f"acc_{key}"] = float(np.mean(decide[key] == y))
            row["acc_diff_avg_leq"] = row["acc_avg_full"] - row["acc_leq"]
            row["acc_diff_avg_lt"] = row["acc_avg_full"] - row["acc_lt"]
            # on the flipped records, the share each rule gets right; a tie of the average
            # counts as half right, its expected accuracy under a fair coin
            if flipped.any():
                for key in ["leq", "lt"]:
                    row[f"acc_flipped_{key}"] = float(np.mean(decide[key][flipped]
                                                              == y[flipped]))
                avg_right = np.where(tie, 0.5, (decide["avg_full"] == y).astype(float))
                row["acc_flipped_avg_fair_ties"] = float(np.mean(avg_right[flipped]))
            rows.append(row)
    if rows:
        _write(pd.DataFrame(rows), results_dir, "real_decisions.csv")


# ---------------------------------------------------------------------------------------------
# robustness (E6): data-generating process variants, and the seed stake as a yardstick
# ---------------------------------------------------------------------------------------------
def _seed_columns(frame, prefix=""):
    """The operator stake next to the seed stake of the same final models."""
    op = (frame["s_leq"] - frame["s_lt"]).abs()
    seed = (frame["s_leq"] - frame["s_seed2_leq"]).abs()
    out = {f"{prefix}op_stake_mean": op.mean(), f"{prefix}seed_stake_mean": seed.mean(),
           f"{prefix}op_stake_q99": op.quantile(0.99),
           f"{prefix}seed_stake_q99": seed.quantile(0.99),
           f"{prefix}op_over_seed_mean": _ratio(op.mean(), seed.mean()),
           f"{prefix}share_op_gt_seed": float((op > seed).mean())}
    for tag, threshold in THRESHOLDS.items():
        out[f"{prefix}seed_share_{tag}"] = float((seed > threshold).mean())
    return out


def analyze_robustness(results_dir):
    """E6: one row per synthetic variant, and the seed stakes of the real final models."""
    paths = sorted(glob.glob(os.path.join(results_dir, "raw", "robustness", "synthetic",
                                          "*.csv")))
    rows = []
    for path in paths:
        frame = pd.read_csv(path)
        estimator = frame["estimator"].iloc[0]
        frame["s_mid"] = (frame["s_leq"] + frame["s_lt"]) / 2
        frame["s_avg"] = frame["s_avg_full"]
        share = frame["share"].iloc[0]
        row = {"config": frame["config"].iloc[0], "estimator": estimator,
               "share": "" if pd.isna(share) else share,
               "n_lattice": int(frame["n_lattice"].iloc[0]), "form": frame["form"].iloc[0],
               "n_rep": len(frame), "share_changed_mean": frame["share_changed"].mean(),
               "score_sd": frame["s_leq"].std(ddof=1)}
        row.update(risk(frame, {"avg": "s_avg"}))
        row.update(_seed_columns(frame))
        # is one operator systematically better? (zero in expectation for the processes that
        # are symmetric under reflection of the lattice, not for the skewed one); replicates
        # are independent, so a Wilcoxon signed-rank test
        diff = frame["s_leq"] - frame["s_lt"]
        better = np.maximum(frame["s_leq"], frame["s_lt"])
        row.update({"op_diff_mean": diff.mean(), "op_diff_p": stats.wilcoxon_p(diff.values),
                    "op_diff_se": diff.std(ddof=1) / np.sqrt(len(diff)),
                    "op_diff_pos": int((diff > 0).sum()), "op_diff_neg": int((diff < 0).sum()),
                    "avg_minus_leq_mean": (frame["s_avg"] - frame["s_leq"]).mean(),
                    "avg_minus_lt_mean": (frame["s_avg"] - frame["s_lt"]).mean(),
                    "avg_minus_better_mean": (frame["s_avg"] - better).mean()})
        if config.IS_CLASSIFICATION[estimator]:
            for key in ["leq", "lt", "avg_full", "seed2_leq"]:
                row[f"acc_{key}"] = frame[f"acc_{key}"].mean()
            row["share_flips_to_tie"] = _ratio(frame["n_avg_tie_flipped"].sum(),
                                               frame["n_flipped"].sum())
        rows.append(row)
    if rows:
        _write(pd.DataFrame(rows), results_dir, "robustness_synthetic.csv")

    paths = sorted(glob.glob(os.path.join(results_dir, "raw", "robustness", "seed", "*.csv")))
    if paths:
        frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        rows = []
        for estimator, group in frame.groupby("estimator", sort=False):
            row = {"estimator": estimator, "n_datasets": group["name"].nunique(),
                   "n_models": len(group)}
            row.update(_seed_columns(group))
            per_dataset = group.assign(
                op=(group["s_leq"] - group["s_lt"]).abs(),
                seed=(group["s_leq"] - group["s_seed2_leq"]).abs()).groupby("name")[
                    ["op", "seed"]].mean()
            row["n_datasets_op_gt_seed"] = int((per_dataset["op"] > per_dataset["seed"]).sum())
            rows.append(row)
        _write(pd.DataFrame(rows), results_dir, "robustness_seed.csv")


# ---------------------------------------------------------------------------------------------
# what switching to the average gives the user of each operator
# ---------------------------------------------------------------------------------------------
def analyze_curvature(results_dir):
    """E8: the operator difference by distribution and effect of the lattice feature."""
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "raw", "curvature", "*.csv"))):
        frame = pd.read_csv(path)
        diff = frame["s_leq"] - frame["s_lt"]
        rows.append({"estimator": frame["estimator"].iloc[0],
                     "distribution": frame["distribution"].iloc[0],
                     "link": frame["link"].iloc[0], "n_rep": len(frame),
                     "diff_mean": diff.mean(), "diff_se": diff.std(ddof=1) / np.sqrt(len(diff)),
                     "diff_p": stats.wilcoxon_p(diff.values),
                     "mean_gap_avg_better": frame["s_avg"].mean() - max(frame["s_leq"].mean(),
                                                                        frame["s_lt"].mean())})
    if rows:
        _write(pd.DataFrame(rows), results_dir, "curvature.csv")


def switch_summary(results_dir):
    """
    The distribution, over final models, of what a user of each operator gains by switching to
    the exact average: s_avg - s_leq and s_avg - s_lt, primary measure and AUC.
    """
    path = os.path.join(results_dir, "derived", "real_per_split.csv")
    if not os.path.exists(path):
        return
    per_split = pd.read_csv(path)
    rows = []
    for (pool, estimator), group in per_split.groupby(["pool", "estimator"], sort=False):
        frames = [("primary", group)]
        if config.IS_CLASSIFICATION[estimator]:
            frames.append(("auc", as_auc(group)))
        for metric, frame in frames:
            for operator in ["leq", "lt"]:
                gain = frame["s_avg"] - frame[f"s_{operator}"]
                rows.append({"pool": pool, "estimator": estimator, "metric": metric,
                             "operator": operator, "gain_mean": gain.mean(),
                             "gain_q01": gain.quantile(0.01), "gain_q05": gain.quantile(0.05),
                             "gain_q95": gain.quantile(0.95), "gain_q99": gain.quantile(0.99),
                             "share_loss": float((gain < 0).mean()),
                             "share_loss_milli": float((gain < -1e-3).mean()),
                             "share_gain_milli": float((gain > 1e-3).mean())})
    _write(pd.DataFrame(rows), results_dir, "real_switch.csv")


# ---------------------------------------------------------------------------------------------
# alternatives (E7): count-weighted routing, and operator selection by the Brier score
# ---------------------------------------------------------------------------------------------
def compare_rules(pool, estimator, metric, frame):
    """
    The prediction rules compared on neutral criteria, over the final models: the expected gain
    over scikit-learn's operator, how often a rule loses more than 1e-3 against it, the gap to
    the better operator, how often a rule falls below both operators, and the gain over the
    mid-score with its 1% quantile.
    """
    rows = []
    best = np.maximum(frame["s_leq"], frame["s_lt"])
    worst = np.minimum(frame["s_leq"], frame["s_lt"])
    for rule in ["leq", "lt", "avg", "half", "weighted"]:
        column = f"s_{rule}"
        if column not in frame or frame[column].isna().all():
            continue
        score = frame[column]
        rows.append({
            "pool": pool, "estimator": estimator, "metric": metric, "rule": rule,
            "gain_vs_leq_mean": float((score - frame["s_leq"]).mean()),
            "share_loss_vs_leq_milli": float((score < frame["s_leq"] - 1e-3).mean()),
            "share_gain_vs_leq_milli": float((score > frame["s_leq"] + 1e-3).mean()),
            "gap_to_best_mean": float((best - score).mean()),
            "share_below_both": float((score < worst - 1e-12).mean()),
            "gain_vs_mid_mean": float((score - frame["s_mid"]).mean()),
            "gain_vs_mid_q01": float((score - frame["s_mid"]).quantile(0.01))})
    return rows


def analyze_alternatives(results_dir):
    """E7: the shortfall of count-weighted routing; selection by the Brier score."""
    rows, rule_rows = [], []
    for pool in ["main", "large"]:
        for estimator in config.ESTIMATORS:
            is_classification = config.IS_CLASSIFICATION[estimator]
            splits = []
            for path in sorted(glob.glob(os.path.join(results_dir, "raw", "alternatives",
                                                      "weighted", pool, f"{estimator}__*.npz"))):
                name = os.path.basename(path)[len(estimator) + 2:-4]
                raw = os.path.join(results_dir, "raw", "real", pool, f"{estimator}__{name}.npz")
                with np.load(raw) as data, np.load(path) as alt:
                    y, split = data["i_y"], data["i_split"]
                    p = {"leq": data["i_p_leq"], "lt": data["i_p_lt"],
                         "avg": data["i_p_avg_full"], "weighted": alt["i_p_weighted"]}
                    if config.IS_FOREST[estimator]:
                        p["half"] = data["i_p_avg_half"]
                for k in range(int(split.max()) + 1):
                    mask = split == k
                    row = {f"s_{key}": primary_score(y[mask], v[mask], is_classification)
                           for key, v in p.items()}
                    if is_classification:
                        row.update({f"a_{key}": core.score(y[mask], v[mask], True)
                                    for key, v in p.items()})
                    splits.append(row)
            if not splits:
                continue
            frame = pd.DataFrame(splits)
            frame["s_mid"] = (frame["s_leq"] + frame["s_lt"]) / 2
            metrics = [("primary", frame)]
            if is_classification:
                auc = frame.copy()
                for key in ["leq", "lt", "avg", "weighted", "half"]:
                    if f"a_{key}" in frame:
                        auc[f"s_{key}"] = frame[f"a_{key}"]
                auc["s_mid"] = (auc["s_leq"] + auc["s_lt"]) / 2
                metrics.append(("auc", auc))
            for metric, data in metrics:
                rule_rows.extend(compare_rules(pool, estimator, metric, data))
                result = risk(data, {"avg": "s_avg", "weighted": "s_weighted"})
                rows.append({"pool": pool, "estimator": estimator, "metric": metric,
                             "n_models": len(data),
                             "removed_avg": result.get("removed_avg"),
                             "removed_weighted": result.get("removed_weighted"),
                             "down_weighted_share_any": result.get("down_weighted_share_any")})
    if rows:
        _write(pd.DataFrame(rows), results_dir, "alternatives_weighted.csv")
        _write(pd.DataFrame(rule_rows), results_dir, "alternatives_rules.csv")

    paths = sorted(glob.glob(os.path.join(results_dir, "raw", "alternatives", "selection",
                                          "*.csv")))
    if paths:
        frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        frame["s_sel"] = np.where(frame["selected_lt"] == 1, frame["s_lt"], frame["s_leq"])
        rows = []
        for estimator, group in frame.groupby("estimator", sort=False):
            informative = group[(group["inner_tie"] == 0) & (group["s_leq"] != group["s_lt"])]
            correct = ((informative["s_lt"] > informative["s_leq"])
                       == (informative["selected_lt"] == 1))
            per_dataset = []
            for _, sub in group.groupby("name"):
                diff = sub["s_sel"] - sub["s_avg"]
                p, mean = (stats.corrected_resampled_ttest(diff, config.TEST_TRAIN_RATIO)
                           if diff.std() > 0 else (1.0, diff.mean()))
                per_dataset.append((mean, p))
            per_dataset = np.array(per_dataset)
            rows.append({"estimator": estimator, "n_models": len(group),
                         "select_n_informative": len(informative),
                         "select_rate": float(correct.mean()) if len(informative) else np.nan,
                         "sel_minus_avg_mean": float((group["s_sel"] - group["s_avg"]).mean()),
                         "n_datasets_sel_better": int((per_dataset[:, 0] > 0).sum()),
                         "n_datasets_avg_better": int((per_dataset[:, 0] < 0).sum()),
                         "n_datasets_sel_sig_better": int(((per_dataset[:, 1] < config.ALPHA)
                                                           & (per_dataset[:, 0] > 0)).sum()),
                         "n_datasets_avg_sig_better": int(((per_dataset[:, 1] < config.ALPHA)
                                                           & (per_dataset[:, 0] < 0)).sum())})
        _write(pd.DataFrame(rows), results_dir, "alternatives_selection.csv")
        brier_depth(results_dir, frame)


def brier_depth(results_dir, selection):
    """
    E11 and E7: the tail of the stake with the depth selected by the Brier score instead of
    AUC, for the population (E11, 100 training records, E2's process) and the real data (E7's
    final models, refitted at the Brier-selected depth); the AUC-selected counterparts are E6's
    cvdepth variant and E1's main pool.
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "raw", "brier_depth", "*.csv"))):
        frame = pd.read_csv(path)
        frame["s_mid"] = (frame["s_leq"] + frame["s_lt"]) / 2
        rows.append({"source": "population", "estimator": frame["estimator"].iloc[0],
                     "depth_unconstrained": float((frame["depth"] == -1).mean()),
                     "changed_median": frame["share_changed"].median(),
                     **risk(frame, {"avg": "s_avg"})})
    if selection is not None:
        for estimator, group in selection.groupby("estimator", sort=False):
            group = group.assign(s_mid=(group["s_leq"] + group["s_lt"]) / 2)
            rows.append({"source": "real", "estimator": estimator,
                         "depth_unconstrained": float((group["depth"] == -1).mean()),
                         **risk(group, {"avg": "s_avg"})})
    if rows:
        _write(pd.DataFrame(rows), results_dir, "brier_depth.csv")


# ---------------------------------------------------------------------------------------------
# how common susceptible attributes are (the common-datasets catalogue)
# ---------------------------------------------------------------------------------------------
def _decimals(values):
    for k in range(7):
        scaled = values * 10 ** k
        if np.allclose(scaled, np.round(scaled), atol=1e-6 * 10 ** k):
            return k
    return 7


def analyze_catalogue(results_dir):
    """
    The attributes of every dataset of the common-datasets catalogue that the study draws its
    pools from, one dataset per phenotype (source): which numeric attributes are susceptible
    (some observed value has observed values at equal distances on both sides), whether they
    are integer-valued or rounded decimals, and how many distinct values they take.
    """
    try:
        import common_datasets.binary_classification as binclas  # pylint: disable=import-outside-toplevel
        import common_datasets.regression as regr  # pylint: disable=import-outside-toplevel
    except ImportError:
        print("common-datasets not installed: catalogue skipped")
        return
    features = []
    for task, module in [("classification", binclas), ("regression", regr)]:
        summary = module.get_summary_pdf().drop_duplicates("phenotype")
        for _, entry in summary.iterrows():
            data = entry["data_loader_function"]()
            X = np.asarray(data["data"], dtype=float)
            for j, name in enumerate(data["feature_names"]):
                column = X[:, j]
                values = np.unique(column[~np.isnan(column)])
                features.append({
                    "task": task, "dataset": entry["name"], "kind": name.split("__")[0],
                    "susceptible": bool(entry["grid"][j]), "n_unique": len(values),
                    "decimals": _decimals(values)})
    features = pd.DataFrame(features)
    rows = []
    for task, group in features.groupby("task"):
        numeric = group[group["kind"].isin(["numerical", "numerical_grid"])]
        susceptible = group[group["susceptible"]]
        per_dataset = group.groupby("dataset")
        rows.append({
            "task": task, "n_datasets": group["dataset"].nunique(),
            "share_datasets_susceptible": float(per_dataset["susceptible"].any().mean()),
            "n_numeric": len(numeric), "n_susceptible": len(susceptible),
            "share_numeric_susceptible": _ratio(len(susceptible), len(numeric)),
            "median_dataset_share_numeric_susceptible": float(np.median([
                _ratio(sub["susceptible"].sum(),
                       sub["kind"].isin(["numerical", "numerical_grid"]).sum())
                for _, sub in per_dataset if sub["kind"].isin(["numerical",
                                                                "numerical_grid"]).any()])),
            "share_integer": float((susceptible["decimals"] == 0).mean()),
            "share_one_two_decimals": float(susceptible["decimals"].isin([1, 2]).mean()),
            "share_three_plus_decimals": float((susceptible["decimals"] >= 3).mean()),
            "n_unique_median": float(susceptible["n_unique"].median()),
            "share_unique_le10": float((susceptible["n_unique"] <= 10).mean()),
            "share_unique_le100": float((susceptible["n_unique"] <= 100).mean()),
            "n_integer_coded_nominal": int((group["kind"] == "target_label").sum()),
            "n_datasets_integer_coded_nominal": int(
                group[group["kind"] == "target_label"]["dataset"].nunique()),
        })
    _write(pd.DataFrame(rows), results_dir, "catalogue_susceptibility.csv")


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    args = parser.parse_args()
    analyze_real(args.results_dir)
    analyze_synthetic(args.results_dir)
    analyze_boosting(args.results_dir)
    decisions_summary(args.results_dir)
    examples_summary(args.results_dir)
    switch_summary(args.results_dir)
    analyze_alternatives(args.results_dir)
    analyze_robustness(args.results_dir)
    analyze_curvature(args.results_dir)
    sensitivity_summary(args.results_dir)
    analyze_selectability(args.results_dir)
    analyze_retrain(args.results_dir)
    skew_rule_real(args.results_dir)
    analyze_catalogue(args.results_dir)


if __name__ == "__main__":
    main()
