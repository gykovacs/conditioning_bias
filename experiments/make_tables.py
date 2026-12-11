"""
Writes the LaTeX tables of the paper and ``numbers.tex`` from the derived results.

  python make_tables.py

``numbers.tex`` defines one macro per statistic, so that no number in the manuscript is typed
by hand. Macro names are built from the source, the grouping and the column, in CamelCase with
digits spelled out, for example

  \\cbRealMainRFRStakeShareCenti      real data, main pool, random forest regression,
                                     column stake_share_centi of real_risk.csv
  \\cbMetaMainAThreeRFRSignP          cross-dataset comparison A3, sign-test p-value
  \\cbSynthDTCMElevenDInfNOneHundredStakeQNinetyNine
                                     synthetic configuration dtc_m11_dinf_n100, column stake_q99

Shares (columns named share/rate/removed/above/below) are written in percent; other numbers in
plain or scientific notation for math mode. A table is written only if its input exists.
"""

import argparse
import os
import re

import numpy as np
import pandas as pd

import config

CODES = {"dtc": "DTC", "rfc": "RFC", "dtr": "DTR", "rfr": "RFR"}
TITLES_SHORT = {"dtc": "DT classif.", "rfc": "RF classif.", "dtr": "DT regr.", "rfr": "RF regr."}
FOOTER = "\\bottomrule\n\\end{tabular}\n"
DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
NUMBER_WORDS = {"10000": "TenThousand", "2000": "TwoThousand", "500": "FiveHundred",
                "200": "TwoHundred", "100": "OneHundred", "99": "NinetyNine", "90": "Ninety",
                "51": "FiftyOne", "21": "TwentyOne", "12": "Twelve", "11": "Eleven"}
PERCENT = re.compile(r"(share|rate|removed|above|below|changed_(median|max)|flipped|acc_|op_over_seed)")


# ---------------------------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------------------------
def camel(text):
    """'stake_q99' -> 'StakeQNinetyNine'; digits are spelled out, other characters dropped."""
    out = []
    for token in re.split(r"[^A-Za-z0-9]+", str(text)):
        if not token:
            continue
        for part in re.findall(r"[A-Za-z]+|\d+", token):
            if part.isdigit():
                out.append(NUMBER_WORDS.get(part, "".join(DIGITS[int(c)] for c in part)))
            else:
                out.append(part.upper() if part.lower() in CODES else part[0].upper() + part[1:])
    return "".join(out)


def fmt_sci(value):
    """Compact scientific notation for table cells."""
    if value is None or pd.isna(value):
        return "--"
    if abs(value) < 1e-12:  # rounding noise of averaged scores
        return "0"
    text = f"{value:.1e}"
    if text in ("0.0e+00", "-0.0e+00"):
        return "0"
    return "1" if text == "1.0e+00" else text


def fmt_math(value):
    """A number for the running text, in math mode: 7.2\\times10^{-8}, 0.021 or 12."""
    if value is None or pd.isna(value):
        return r"\text{n/a}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if abs(value) < 1e-12:  # rounding noise of averaged scores
        return "0"
    if float(value).is_integer() and abs(value) < 1e6:
        return str(int(value))
    if abs(value) >= 1e-3:
        return f"{value:.3g}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def fmt_percent(value):
    """A share as a percentage for the running text."""
    if value is None or pd.isna(value):
        return r"\text{n/a}"
    percent = 100 * value
    if percent == 0:
        return "0"
    if percent < 0.1:
        return f"{percent:.2g}"
    return f"{percent:.1f}" if percent < 10 else f"{percent:.0f}"


def fmt_rate(value):
    """A proportion with two decimals and no leading zero; exact zero as 0."""
    if value is None or pd.isna(value):
        return "--"
    if value == 0:
        return "0"
    if value < 0.005:
        return "$<$.01"
    return "1" if value >= 0.995 else f"{value:.2f}"[1:]


def _save(paper_dir, name, text):
    os.makedirs(paper_dir, exist_ok=True)
    path = os.path.join(paper_dir, name)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)
    print(f"wrote {path}")


def _read(results_dir, name):
    path = os.path.join(results_dir, "derived", name)
    return pd.read_csv(path) if os.path.exists(path) else None


def _display():
    manifest = pd.read_csv(config.MANIFEST_PATH)
    return dict(zip(manifest["name"], manifest["display_name"]))


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------
def dataset_tables(paper_dir):
    """The dataset summaries, from the manifest."""
    manifest = pd.read_csv(config.MANIFEST_PATH)
    manifest = manifest[manifest["pool"] == "main"]
    for task, title in [("classification", "Classification"), ("regression", "Regression")]:
        rows = manifest[manifest["task"] == task]
        minority = task == "classification"
        n_cols = 5 if minority else 4
        lines = ["\\begin{tabular}{l" + "@{\\hspace{12pt}}r" * (n_cols - 1) + "}", "\\toprule",
                 f"\\multicolumn{{{n_cols}}}{{c}}{{{title}}} \\\\",
                 "dataset & $N$ & $N_a$ & $N_b$" + (" & $N_m$" if minority else "") + " \\\\",
                 "\\midrule"]
        for _, row in rows.iterrows():
            cells = [row["display_name"], row["n"], row["n_features"], row["n_lattice"]]
            if minority:
                cells.append(int(row["n_minority"]))
            lines.append(" & ".join(str(c) for c in cells) + " \\\\")
        _save(paper_dir, f"tab_datasets_{task}.tex", "\n".join(lines) + "\n" + FOOTER)


def result_tables(per_dataset, paper_dir, pools=("main",), name="tab_results"):
    """
    Per-dataset results, one row per dataset, decision tree and random forest side by side:
    share of hit records, share of changed predictions, the 95% interval of s_leq - s_lt, the
    mean stake, and the mean gain s_avg - s_mid of the exact average.
    One table per task; with several pools, a block per pool.
    """
    display = _display()
    block = "@{\\hspace{6pt}}r@{\\hspace{3pt}}r@{\\hspace{3pt}}r@{\\hspace{3pt}}r@{\\hspace{3pt}}r@{\\hspace{3pt}}r@{\\hspace{1pt}}l"
    titles = {"main": None, "large": "Larger datasets", "excluded": "Excluded datasets"}
    for task, label in [("classification", "$1 - $Brier score"), ("regression", "$r^2$")]:
        tree, forest = config.TASK_ESTIMATORS[task]
        lines = ["\\begin{tabular}{l" + block * 2 + "}", "\\toprule",
                 " & \\multicolumn{7}{c}{decision tree} & \\multicolumn{7}{c}{random forest} \\\\",
                 "\\cmidrule(lr){2-8}\\cmidrule(lr){9-15}",
                 "dataset" + (" & hit & chg. & \\multicolumn{2}{c}{95\\% CI of $s^{\\leq} - s^{<}$}"
                              " & stake & gain &") * 2 + " \\\\"]
        written = False
        for pool in pools:
            rows = per_dataset[(per_dataset["pool"] == pool)]
            names = [n for n in rows[rows["estimator"] == tree]["name"]]
            if not names:
                continue
            written = True
            lines.append("\\midrule")
            if titles[pool] and len(pools) > 1:
                lines.append(f"\\multicolumn{{15}}{{l}}{{\\emph{{{titles[pool]}}}}} \\\\")
            for dataset in names:
                cells = [display.get(dataset, dataset)]
                for estimator in (tree, forest):
                    row = rows[(rows["estimator"] == estimator) & (rows["name"] == dataset)]
                    if row.empty:
                        cells += [""] * 7
                        continue
                    row = row.iloc[0]
                    cells += [fmt_rate(row["hit_rate"]), fmt_rate(row["share_instances_changed"]),
                              fmt_sci(row["A1_ci_low"]), fmt_sci(row["A1_ci_high"]),
                              fmt_sci(row["stake_mean"]), fmt_sci(row["A3_mean"]), ""]
                lines.append(" & ".join(cells) + " \\\\")
        if written:
            _save(paper_dir, f"{name}_{task}.tex", "\n".join(lines) + "\n" + FOOTER)


def meta_table(meta, descriptive, paper_dir):
    """Cross-dataset comparisons, main pool."""
    meta = meta[meta["pool"] == "main"]
    # s_avg - s_mid is nonnegative by construction (Brier score, r2) and not tested
    labels = [("A1", r"$s^{\leq} - s^{<}$"),
              ("A4leq", r"$s^{avg} - s^{\leq}$"), ("A4lt", r"$s^{avg} - s^{<}$"),
              ("A5", r"$s^{sel} - s^{avg}$")]
    lines = ["\\begin{tabular}{ll@{\\hspace{5pt}}r@{\\hspace{5pt}}r@{\\hspace{5pt}}r"
             "@{\\hspace{5pt}}r@{\\hspace{5pt}}r}", "\\toprule",
             "difference & estimator & +/$-$ & sign $p$ & mean & 95\\% CI & "
             "$n_{sig}$ (+/$-$) \\\\"]
    for comparison, label in labels:
        rows = meta[meta["comparison"] == comparison]
        if rows.empty:
            continue
        lines.append("\\midrule")
        for idx, (_, row) in enumerate(rows.iterrows()):
            lines.append(" & ".join([
                label if idx == 0 else "", config.ESTIMATOR_LABELS[row["estimator"]],
                f"{row['wins']}/{row['losses']}", fmt_sci(row["sign_p"]),
                fmt_sci(row["mean_of_means"]),
                f"[{fmt_sci(row['ci_low'])}, {fmt_sci(row['ci_high'])}]",
                f"{row['n_significant_pos']}/{row['n_significant_neg']}"]) + " \\\\")
    _save(paper_dir, "tab_meta.tex", "\n".join(lines) + "\n" + FOOTER)


def risk_table(real_risk, synthetic, descriptive, paper_dir, metric="primary", robust=None,
               seed=None, sensitivity=None):
    """
    The central table: for each setting and estimator, how many predictions the operator
    changes, how often a final model has more than 1e-3 or 1e-2 at stake, the worst stake, and
    the mean shortfall below the mean of the operators of a fixed operator, the half-and-half
    forest and the exact average, with the share of the operators' shortfall the exact average
    removes. metric='primary': 1 - Brier score (classification) and r2 (regression), written to
    tab_risk.tex; metric='auc': AUC for classification only, written to tab_risk_auc.tex.
    """
    estimators = config.ESTIMATORS if metric == "primary" else ["dtc", "rfc"]
    prefix = "" if metric == "primary" else "auc_"
    blocks = []
    if robust is not None and metric == "primary":
        cv = robust[robust["config"].str.endswith("_cvdepth")].set_index("estimator")
        if len(cv):
            blocks.append(("Population, 100 training records, depth by cross-validation",
                           cv.assign(changed=cv["share_changed_mean"], down_half=np.nan,
                                     seed_centi=cv["seed_share_centi"])))
    if synthetic is not None:
        for n_train in (100, 200):
            sub = synthetic[(~synthetic["control"].astype(bool)) & (synthetic["n_train"] == n_train)
                            & synthetic["depth"].isna()].set_index("estimator")
            if prefix:
                keep = [c for c in sub.columns if c.startswith(prefix)] + ["share_changed_mean"]
                sub = sub[keep].rename(
                    columns=lambda c: c[len(prefix):] if c.startswith(prefix) else c)
            if len(sub):
                sub = sub.assign(changed=sub["share_changed_mean"])
                if robust is not None and n_train == 100 and not prefix:
                    default = robust[robust["config"].str.match(r"^[a-z]+_m11_dinf_n100$")]
                    sub = sub.assign(seed_centi=default.set_index("estimator")["seed_share_centi"])
                blocks.append((f"Population, {n_train} training records, unconstrained depth", sub))
    if real_risk is not None and descriptive is not None:
        for pool, title in [("main", "Real data, 40 small datasets"),
                            ("large", "Real data, 9 larger datasets")]:
            frame = real_risk[(real_risk["pool"] == pool)
                              & (real_risk["metric"] == metric)].set_index("estimator")
            changed = descriptive[descriptive["pool"] == pool].set_index("estimator")
            if len(frame):
                if pool == "main" and seed is not None:
                    frame = frame.assign(seed_centi=seed.set_index("estimator")["seed_share_centi"])
                blocks.append((title, frame.assign(changed=changed["changed_median"])))
            if pool == "main" and sensitivity is not None and metric == "primary":
                sub = sensitivity[sensitivity["filter"] == "test_thirty"].set_index("estimator")
                if len(sub) and "changed_median" in sub:
                    blocks.append(("Real data, 40 small, held-out portions $\\geq 30$",
                                   sub.assign(changed=sub["changed_median"])))
    if not blocks:
        return
    auc = int(metric == "auc")  # the exact average has no shortfall by the Brier score or r2
    sd = int(metric == "primary")  # the seed stake as a yardstick, where it was measured
    lines = ["\\begin{tabular}{l" + "@{\\hspace{5pt}}r" * (6 + auc + sd) + "}", "\\toprule",
             " & & \\multicolumn{3}{c}{stake $|s^{\\leq} - s^{<}|$} & "
             + ("seed & " if sd else "")
             + f"\\multicolumn{{{2 + auc}}}{{c}}{{shortfall below $s^{{mid}}$}} \\\\",
             f"\\cmidrule(lr){{3-5}}\\cmidrule(lr){{{6 + sd}-{7 + auc + sd}}}",
             "estimator & changed & $>10^{-3}$ & $>10^{-2}$ & max & "
             + ("$>10^{-2}$ & " if sd else "") + "operator & half"
             + (" & average" if auc else "") + " \\\\"]
    for title, frame in blocks:
        lines += ["\\midrule", f"\\multicolumn{{{7 + auc + sd}}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for estimator in estimators:
            if estimator not in frame.index:
                continue
            row = frame.loc[estimator]
            forest = config.IS_FOREST[estimator]
            lines.append(" & ".join([
                config.ESTIMATOR_LABELS[estimator],
                f"{fmt_percent(row['changed'])}\\%",
                f"{fmt_percent(row['stake_share_milli'])}\\%",
                f"{fmt_percent(row['stake_share_centi'])}\\%",
                fmt_sci(row["stake_max"])]
                + ([f"{fmt_percent(row['seed_centi'])}\\%" if pd.notna(row.get("seed_centi"))
                    else ""] if sd else [])
                + [fmt_sci(row["down_op"]),
                fmt_sci(row["down_half"]) if forest and pd.notna(row.get("down_half")) else ""]
                + ([fmt_sci(row["down_avg"])] if auc else [])) + " \\\\")
            if title.startswith("Real data, 40 small datasets") and pd.notna(
                    row.get("stake_share_milli_cl_low")):  # bootstrap over the 20 datasets
                def interval(tag):
                    return (f"{{\\scriptsize [{fmt_percent(row[f'stake_share_{tag}_cl_low'])}, "
                            f"{fmt_percent(row[f'stake_share_{tag}_cl_high'])}]}}")
                lines.append(" & ".join(["", "", interval("milli"), interval("centi")]
                                        + [""] * (3 + auc + sd)) + " \\\\")
    _save(paper_dir, "tab_risk.tex" if metric == "primary" else "tab_risk_auc.tex",
          "\n".join(lines) + "\n" + FOOTER)


def rules_table(rules, paper_dir):
    """
    The prediction rules on neutral criteria (40 small datasets, 1 - Brier score and r2): the
    mean gain over scikit-learn's '<=', the share of final models that lose more than 1e-3
    against it, the mean gap to the better operator, the share below both operators, and the
    1% quantile of the gain over the mid-score.
    """
    rules = rules[(rules["pool"] == "main") & (rules["metric"] == "primary")]
    names = {"leq": "$\\leq$", "lt": "$<$", "avg": "exact average", "half": "half-and-half",
             "weighted": "count-weighted"}
    lines = ["\\begin{tabular}{ll@{\\hspace{6pt}}r@{\\hspace{6pt}}r@{\\hspace{6pt}}r@{\\hspace{6pt}}r"
             "@{\\hspace{6pt}}r@{\\hspace{6pt}}r}", "\\toprule",
             " & & \\multicolumn{3}{c}{against $\\leq$} & gap to the & below & "
             "1\\% quantile \\\\",
             "estimator & rule & mean gain & loss $>10^{-3}$ & gain $>10^{-3}$ & "
             "better operator & both & of $s - s^{mid}$ \\\\"]
    for estimator in config.ESTIMATORS:
        sub = rules[rules["estimator"] == estimator]
        if sub.empty:
            continue
        lines.append("\\midrule")
        for idx, (_, row) in enumerate(sub.iterrows()):
            lines.append(" & ".join([
                config.ESTIMATOR_LABELS[estimator] if idx == 0 else "", names[row["rule"]],
                fmt_sci(row["gain_vs_leq_mean"]),
                f"{fmt_percent(row['share_loss_vs_leq_milli'])}\\%",
                f"{fmt_percent(row['share_gain_vs_leq_milli'])}\\%",
                fmt_sci(row["gap_to_best_mean"]),
                f"{fmt_percent(row['share_below_both'])}\\%",
                fmt_sci(row["gain_vs_mid_q01"])]) + " \\\\")
    _save(paper_dir, "tab_rules.tex", "\n".join(lines) + "\n" + FOOTER)


def synthetic_table(summary, paper_dir):
    """Stake, operator difference and averaging gain for every synthetic configuration."""
    summary = summary[~summary["control"].astype(bool)]
    block = "@{\\hspace{8pt}}r@{\\hspace{3pt}}r@{\\hspace{3pt}}c"
    lines = ["\\begin{tabular}{lll" + block * 4 + "}", "\\toprule",
             "& & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{config.ESTIMATOR_LABELS[e]}}}"
                                   for e in config.ESTIMATORS) + " \\\\",
             "$m$ & depth & $n$" + " & stake & gain &" * 4 + " \\\\", "\\midrule"]
    keys = summary[["domain_size", "depth", "n_train"]].drop_duplicates()
    keys = keys.assign(order=keys["depth"].fillna(1e9)).sort_values(
        ["domain_size", "order", "n_train"])
    for _, key in keys.iterrows():
        depth = "$\\infty$" if pd.isna(key["depth"]) else str(int(key["depth"]))
        cells = [str(int(key["domain_size"])), depth, str(int(key["n_train"]))]
        for estimator in config.ESTIMATORS:
            row = summary[(summary["estimator"] == estimator)
                          & (summary["domain_size"] == key["domain_size"])
                          & (summary["depth"].fillna(-1) == (-1 if pd.isna(key["depth"])
                                                             else key["depth"]))
                          & (summary["n_train"] == key["n_train"])]
            if row.empty:
                cells += ["", "", ""]
                continue
            row = row.iloc[0]
            cells += [fmt_sci(row["stake_mean"]), fmt_sci(row["A3_mean"]), ""]
        lines.append(" & ".join(cells) + " \\\\")
    _save(paper_dir, "tab_synthetic.tex", "\n".join(lines) + "\n" + FOOTER)


def boosting_table(summary, paper_dir):
    """The gradient boosting pilot."""
    names = {f"gb{d}": f"GB, depth {d}" for d in config.BOOSTING_DEPTHS}
    names["hgb"] = "HistGB"
    lines = ["\\begin{tabular}{ll@{\\hspace{5pt}}r@{\\hspace{5pt}}r@{\\hspace{5pt}}r"
             "@{\\hspace{5pt}}r@{\\hspace{5pt}}r@{\\hspace{5pt}}r@{\\hspace{5pt}}r"
             "@{\\hspace{5pt}}r@{\\hspace{5pt}}r}", "\\toprule",
             " & & & & & & & \\multicolumn{2}{c}{exact average} & "
             "\\multicolumn{2}{c}{alternating} \\\\",
             "task & model & changed & stake & $>10^{-2}$ & $s^{\\leq} - s^{<}$ & "
             "$s^{avg} - s^{mid}$ & removed & (AUC) & removed & (AUC) \\\\"]
    for task in ["classification", "regression"]:
        sub = summary[summary["task"] == task]
        if sub.empty:
            continue
        lines.append("\\midrule")
        for idx, (_, row) in enumerate(sub.iterrows()):
            lines.append(" & ".join([
                task if idx == 0 else "", names.get(row["model"], row["model"]),
                f"{fmt_percent(row['changed_median'])}\\%", fmt_sci(row["stake_median"]),
                f"{fmt_percent(row['stake_share_centi'])}\\%",
                f"{row['A1_wins']}/{row['A1_losses']}",
                f"{row['A3_wins']}/{row['A3_losses']}",
                f"{fmt_percent(row['removed_avg'])}\\%",
                f"{fmt_percent(row['auc_removed_avg'])}\\%" if pd.notna(row.get("auc_removed_avg"))
                else "",
                f"{fmt_percent(row['removed_alt'])}\\%",
                f"{fmt_percent(row['auc_removed_alt'])}\\%" if pd.notna(row.get("auc_removed_alt"))
                else ""]) + " \\\\")
    _save(paper_dir, "tab_boosting.tex", "\n".join(lines) + "\n" + FOOTER)


def timing_table(frame, paper_dir):
    """Wall-clock cost of the rules relative to a single prediction (timing.py)."""
    lines = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
             " & & & \\multicolumn{6}{c}{compiled exact average (share traversed twice)} \\\\",
             "\\cmidrule(lr){4-9}",
             "estimator & two calls & package & \\multicolumn{2}{c}{500 records, $m = 11$} & "
             "\\multicolumn{2}{c}{100, $m = 11$} & \\multicolumn{2}{c}{100, $m = 51$} \\\\", "\\midrule"]
    for _, row in frame.iterrows():
        cells = [TITLES_SHORT[row["estimator"]], f"{row['ratio_two_calls']:.2f}",
                 f"{row['ratio_package']:.1f}"]
        for tag in ["dense", "risk", "sparse"]:
            cells += [f"{row['ratio_compiled_' + tag]:.2f}",
                      f"({fmt_percent(row['share_second_' + tag])}\\%)"]
        lines.append(" & ".join(cells) + " \\\\")
    _save(paper_dir, "tab_timing.tex", "\n".join(lines) + "\n" + FOOTER)


def retrain_table(frame, paper_dir):
    """
    E10: the model retrained on the negated features against the original under '<': how often
    the two are the same model, the share of records on which they differ and the mean
    difference of their scores, next to the same for '<=' against '<'.
    """
    coding = "coding_minus_avg_mean" in frame
    lines = ["\\begin{tabular}{ll" + "r" * (5 + 3 * coding) + "}", "\\toprule",
             " & & & \\multicolumn{2}{c}{records that differ} & \\multicolumn{2}{c}{mean score difference}"
             + (" & \\multicolumn{3}{c}{average over the codings}" if coding else "") + " \\\\",
             "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}" + ("\\cmidrule(lr){8-10}" if coding else ""),
             "estimator & depth & identical & retrained & $\\leq$ & retrained & $\\leq$"
             + (" & $-$ exact avg. & operator & below $s^{mid}$" if coding else "") + " \\\\",
             "\\midrule"]
    for estimator in ["dtc", "rfc", "dtr", "rfr"]:
        sub = frame[frame["estimator"] == estimator].set_index("depth")
        for idx, (depth, label) in enumerate([("d3", "3"), ("dinf", "unconstrained")]):
            if depth not in sub.index:
                continue
            row = sub.loc[depth]
            cells = [TITLES_SHORT[estimator] if idx == 0 else "", label,
                     f"{fmt_percent(row['share_models_identical'])}\\%",
                     f"{fmt_percent(row['share_retrain_differ_mean'])}\\%",
                     f"{fmt_percent(row['share_op_differ_mean'])}\\%",
                     fmt_sci(row["retrain_diff_mean"]), fmt_sci(row["stake_mean"])]
            if coding:
                cells += [("$+$" if row["coding_minus_avg_mean"] > 0 else "") + fmt_sci(row["coding_minus_avg_mean"]),
                          f"{fmt_sci(row['coding_opdep_mean'])}",
                          f"{fmt_percent(row['share_coding_below_opmean'])}\\%"]
            lines.append(" & ".join(cells) + " \\\\")
    _save(paper_dir, "tab_retrain.tex", "\n".join(lines) + "\n" + FOOTER)


def skew_real_table(frame, paper_dir):
    """
    The skew rule out of sample, on the 20 real datasets of each estimator: datasets whose
    susceptible features are skewed towards small values, the rank correlation of the skew with
    the mean s_leq - s_lt, how often the rule picks the operator with the better mean, and the
    rule's mean score minus that of the exact average and of '<='.
    """
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "estimator & skew $> 0$ & Spearman $\\rho$ ($p$) & picks the better & "
             "rule $-$ average & rule $-$ $\\leq$ \\\\", "\\midrule"]

    def cell(row, key):
        return (f"${1e4 * row[key + '_mean']:+.1f}$ [${1e4 * row[key + '_ci_low']:+.1f}$, "
                f"${1e4 * row[key + '_ci_high']:+.1f}$] "
                f"({int(row[key + '_wins'])}/{int(row[key + '_losses'])})")
    for estimator in ["dtc", "rfc", "dtr", "rfr"]:
        row = frame[frame["estimator"] == estimator].iloc[0]
        lines.append(" & ".join([
            TITLES_SHORT[estimator], f"{int(row['n_positive_skew'])}/{int(row['n_datasets'])}",
            f"${row['spearman_rho']:+.2f}$ ({row['spearman_p']:.2f})",
            f"{int(row['n_rule_right'])}/{int(row['n_decided'])}",
            cell(row, "skew_minus_avg"), cell(row, "skew_minus_leq")]) + " \\\\")
    _save(paper_dir, "tab_skew_real.tex", "\n".join(lines) + "\n" + FOOTER)


def selectability_table(frame, paper_dir):
    """
    E9: where one operator is systematically better, the operator difference, how often
    cross-validation and the skew rule pick the better operator, and the mean score of the
    better fixed operator, of cross-validation and of the skew rule relative to the exact
    average (all in 1e-4, standard errors in parentheses).
    """
    names = {"skewed": "skewed count, square root", "interaction": "interaction",
             "low_linear": "small values common, linear", "high_linear": "large values common, linear"}
    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
             " & & & \\multicolumn{2}{c}{picks the better} & \\multicolumn{3}{c}{minus the exact average} \\\\",
             "\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}",
             "estimator & process & $s^{\\leq} - s^{<}$ & CV & skew & better fixed & CV & skew \\\\"]

    def cell(row, key):
        return f"${1e4 * row[key + '_mean']:+.1f}$ ({1e4 * row[key + '_se']:.1f})"
    for estimator in ["dtc", "rfc", "dtr", "rfr"]:
        lines.append("\\midrule")
        sub = frame[frame["estimator"] == estimator].set_index("process")
        for idx, process in enumerate(names):
            if process not in sub.index:
                continue
            row = sub.loc[process]
            lines.append(" & ".join([TITLES_SHORT[estimator] if idx == 0 else "", names[process],
                                     cell(row, "op_diff"),
                                     f"{fmt_percent(row['cv_right'])}\\%",
                                     f"{fmt_percent(row['skew_right'])}\\%",
                                     cell(row, "fixed_minus_avg"), cell(row, "cv_minus_avg"),
                                     cell(row, "skew_minus_avg")]) + " \\\\")
    _save(paper_dir, "tab_selectability.tex", "\n".join(lines) + "\n" + FOOTER)


def curvature_table(frame, paper_dir):
    """
    E8: the mean operator difference (in 1e-4, with its standard error) for every distribution
    of the lattice feature and form of its effect.
    """
    labels = {"uniform": "uniform", "low": "small values common", "high": "large values common"}
    links = ["concave", "linear", "convex"]
    lines = ["\\begin{tabular}{ll" + "r" * len(links) + "}", "\\toprule",
             "estimator & lattice feature & " + " & ".join(f"{k} effect" for k in links)
             + " \\\\"]
    for estimator in ["dtc", "rfc", "dtr", "rfr"]:
        lines.append("\\midrule")
        for idx, (key, label) in enumerate(labels.items()):
            cells = [TITLES_SHORT[estimator] if idx == 0 else "", label]
            for link in links:
                row = frame[(frame["estimator"] == estimator) & (frame["distribution"] == key)
                            & (frame["link"] == link)].iloc[0]
                cells.append(f"${1e4 * row['diff_mean']:+.1f}$ ({1e4 * row['diff_se']:.1f})")
            lines.append(" & ".join(cells) + " \\\\")
    _save(paper_dir, "tab_curvature.tex", "\n".join(lines) + "\n" + FOOTER)


def robustness_table(frame, paper_dir):
    """
    E6: the tail of the stake under variants of the data-generating process, for models
    trained on 100 records at unconstrained depth: the share of final models with more than
    1e-3 and 1e-2 at stake, per estimator.
    """
    variants = [("", 1, "additive", "default: one lattice feature, 77\\% of the signal variance"),
                (0.1, 1, "additive", "one lattice feature, 10\\%"),
                (0.25, 1, "additive", "one lattice feature, 25\\%"),
                (0.5, 1, "additive", "one lattice feature, 50\\%"),
                (0.75, 1, "additive", "one lattice feature, 75\\%"),
                (0.5, 3, "additive", "three lattice features, 50\\%"),
                (0.5, 1, "interaction", "interaction with a continuous feature, 50\\%"),
                (0.5, 1, "skewed", "skewed count, square-root signal, 50\\%")]
    order = ["dtc", "rfc", "dtr", "rfr"]
    lines = ["\\begin{tabular}{l" + "rr" * len(order) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{TITLES_SHORT[e]}}}" for e in order)
             + " \\\\",
             "data-generating process" + " & $>10^{-3}$ & $>10^{-2}$" * len(order) + " \\\\",
             "\\midrule"]
    share = frame["share"].fillna("").astype(str)
    for value, n_lattice, form, label in variants:
        key = "" if value == "" else str(value)
        cells = [label]
        for estimator in order:
            row = frame[(frame["estimator"] == estimator) & (share == key)
                        & (frame["n_lattice"] == n_lattice) & (frame["form"] == form)]
            if row.empty:
                cells += ["", ""]
                continue
            row = row.iloc[0]
            cells += [f"{fmt_percent(row['stake_share_milli'])}\\%",
                      f"{fmt_percent(row['stake_share_centi'])}\\%"]
        lines.append(" & ".join(cells) + " \\\\")
    _save(paper_dir, "tab_robustness.tex", "\n".join(lines) + "\n" + FOOTER)


# ---------------------------------------------------------------------------------------------
# numbers.tex
# ---------------------------------------------------------------------------------------------
def _value_text(column, value):
    if isinstance(value, str):
        return value.replace("_", "-")
    if PERCENT.search(column) and pd.notna(value) and abs(value) <= 1:
        return fmt_percent(value)
    return fmt_math(value)


def numbers(results_dir, paper_dir):
    """One macro per statistic the running text may quote."""
    macros = {}
    display = _display()

    def add(name, value):
        assert re.fullmatch("[A-Za-z]+", name), name
        macros["cb" + name] = value

    def add_frame(prefix, frame, keys, skip=()):
        for _, row in frame.iterrows():
            base = prefix + "".join(camel(row[k]) for k in keys)
            for column, value in row.items():
                if column in keys or column in skip:
                    continue
                if isinstance(value, str) and column.endswith("name"):
                    value = display.get(value, value)
                add(base + camel(column), _value_text(column, value))

    for name, keys, prefix in [("real_descriptive.csv", ["pool", "estimator"], "Real"),
                               ("real_risk.csv", ["pool", "estimator", "metric"], "Risk"),
                               ("real_meta.csv", ["pool", "comparison", "estimator"], "Meta"),
                               ("boosting_summary.csv", ["task", "model"], "Boost"),
                               ("real_decisions.csv", ["pool", "estimator"], "Dec"),
                               ("real_examples.csv", ["name", "estimator"], "Ex"),
                               ("curvature.csv", ["estimator", "distribution", "link"], "Curv"),
                               ("real_sensitivity.csv", ["filter", "estimator"], "Sens"),
                               ("selectability.csv", ["estimator", "process"], "Learn"),
                               ("robustness_seed.csv", ["estimator"], "Seed"),
                               ("retrain.csv", ["estimator", "depth"], "Retrain"),
                               ("real_skew.csv", ["estimator"], "SkewReal"),
                               ("robustness_synthetic.csv", ["config"], "Rob"),
                               ("catalogue_susceptibility.csv", ["task"], "Cat"),
                               ("real_switch.csv", ["pool", "estimator", "metric", "operator"],
                                "Switch"),
                               ("alternatives_weighted.csv", ["pool", "estimator", "metric"],
                                "Alt"),
                               ("alternatives_selection.csv", ["estimator"], "Sel"),
                               ("alternatives_rules.csv", ["pool", "estimator", "metric", "rule"],
                                "Rule"),
                               ("timing.csv", ["estimator"], "Time")]:
        frame = _read(results_dir, name)
        if frame is not None:
            add_frame(prefix, frame, keys)
            if name == "real_meta.csv":
                # totals over the estimators of a pool and comparison
                for (pool, comparison), group in frame.groupby(["pool", "comparison"]):
                    base = "Meta" + camel(pool) + camel(comparison) + "All"
                    add(base + "NSignificant", str(int(group["n_significant"].sum())))
                    add(base + "NSignificantPos", str(int(group["n_significant_pos"].sum())))
                    add(base + "NSignificantNeg", str(int(group["n_significant_neg"].sum())))
                    add(base + "NDatasets", str(int(group["n_datasets"].sum())))
                    add(base + "SignPHolmMax", fmt_math(group["sign_p_holm"].max()))

    synthetic = _read(results_dir, "synthetic_summary.csv")
    if synthetic is not None:
        frame = synthetic.copy()
        frame["config"] = frame["config"].str.replace(r"^[a-z]+_", "", regex=True)
        add_frame("Synth", frame, ["estimator", "config"],
                  skip=("domain_size", "depth", "n_train", "control"))
        tested = synthetic[~synthetic["control"].astype(bool)]
        for estimator, group in tested.groupby("estimator"):
            code = CODES[estimator]
            add(f"SynthAll{code}Configs", str(len(group)))
            add(f"SynthAll{code}AOneSig", str(int((group["A1_p"] < config.ALPHA).sum())))
            add(f"SynthAll{code}AThreeSigPos",
                str(int(((group["A3_p"] < config.ALPHA) & (group["A3_mean"] > 0)).sum())))
            add(f"SynthAll{code}AThreeSigNeg",
                str(int(((group["A3_p"] < config.ALPHA) & (group["A3_mean"] < 0)).sum())))
            add(f"SynthAll{code}StakeMax", fmt_math(group["stake_max"].max()))
            add(f"SynthAll{code}StakeMeanMax", fmt_math(group["stake_mean"].max()))
            add(f"SynthAll{code}Replicates", str(int(group["n_replicates"].sum())))
        add("SynthAllConfigs", str(len(tested)))
        add("SynthAllAOneSig", str(int((tested["A1_p"] < config.ALPHA).sum())))
        control = synthetic[synthetic["control"].astype(bool)]
        if len(control):
            add("SynthControlMaxDiff", fmt_math(control["max_abs_operator_difference"].max()))

    boosting = _read(results_dir, "boosting_summary.csv")
    if boosting is not None:
        exact = boosting[boosting["model"].str.startswith("gb")]
        for task, group in exact.groupby("task"):
            for column in ["changed_median", "changed_max", "removed_alt", "auc_removed_alt",
                           "stake_share_centi"]:
                if column in group and group[column].notna().any():
                    add(f"BoostAll{camel(task)}{camel(column)}Min",
                        _value_text(column, group[column].min()))
                    add(f"BoostAll{camel(task)}{camel(column)}Max",
                        _value_text(column, group[column].max()))
    if synthetic is not None:
        tested = synthetic[~synthetic["control"].astype(bool)]
        for n_min, tag in [(500, "NFiveHundred"), (2000, "NTwoThousand")]:
            add(f"SynthAllMaxStake{tag}",
                fmt_math(tested[tested["n_train"] >= n_min]["stake_max"].max()))
    robust = _read(results_dir, "robustness_synthetic.csv")
    if robust is not None:
        for estimator, group in robust.groupby("estimator"):
            code = CODES[estimator]
            for column, tag in [("stake_share_milli", "Milli"), ("stake_share_centi", "Centi")]:
                add(f"RobAll{code}{tag}Min", fmt_percent(group[column].min()))
                add(f"RobAll{code}{tag}Max", fmt_percent(group[column].max()))
            add(f"RobAll{code}OpOverSeedMin", fmt_percent(group["op_over_seed_mean"].min()))
            add(f"RobAll{code}OpOverSeedMax", fmt_percent(group["op_over_seed_mean"].max()))
        add("RobAllOpOverSeedMin", fmt_percent(robust["op_over_seed_mean"].min()))
        add("RobAllOpOverSeedMax", fmt_percent(robust["op_over_seed_mean"].max()))
        # the skewed process: how much better the better operator is, across estimators
        skewed = robust[robust["form"] == "skewed"]
        if not skewed.empty and "op_diff_mean" in skewed:
            size = skewed["op_diff_mean"].abs()
            add("RobSkewedOpDiffAbsMin", fmt_math(size.min()))
            add("RobSkewedOpDiffAbsMax", fmt_math(size.max()))
            add("RobSkewedOpDiffPMax", fmt_math(skewed["op_diff_p"].max()))
            add("RobSkewedNLtBetter", str(int((skewed["op_diff_mean"] < 0).sum())))
    learn = _read(results_dir, "selectability.csv")
    if learn is not None:
        trees, forests = learn[learn["estimator"].isin(["dtc", "dtr"])], learn[learn["estimator"].isin(["rfc", "rfr"])]
        add("LearnTreeFixedMinusAvgMin", fmt_math(-trees["fixed_minus_avg_mean"].max()))
        add("LearnTreeFixedMinusAvgMax", fmt_math(-trees["fixed_minus_avg_mean"].min()))
        add("LearnForestFixedMinusAvgMax", fmt_math(forests["fixed_minus_avg_mean"].max()))
        add("LearnAllCvMinusAvgMax", fmt_math(learn["cv_minus_avg_mean"].max()))
        add("LearnForestCvRightMin", fmt_percent(forests["cv_right"].min()))
        add("LearnForestCvRightMax", fmt_percent(forests["cv_right"].max()))
        add("LearnTreeCvRightMin", fmt_percent(trees["cv_right"].min()))
        add("LearnNTreeAvgBeatsFixed", str(int((trees["fixed_minus_avg_mean"] < 0).sum())))
        add("LearnNTreeCells", str(len(trees)))
        add("LearnNCells", str(len(learn)))
        add("LearnNCvBeatsAvg", str(int((learn["cv_minus_avg_mean"] > 2 * learn["cv_minus_avg_se"]).sum())))
    # the largest mean operator difference in any process that is not symmetric under reflection
    sizes = []
    for name, column in [("curvature.csv", "diff_mean"), ("selectability.csv", "op_diff_mean")]:
        frame = _read(results_dir, name)
        if frame is not None:
            sizes.append(frame[column].abs().max())
    if robust is not None:
        sizes.append(robust[robust["form"].isin(["skewed", "interaction"])]["op_diff_mean"]
                     .abs().max())
    if sizes:
        add("AsymOpDiffAbsMax", fmt_math(max(sizes)))
    seeds_avg = _read(results_dir, "retrain_seeds.csv")
    if seeds_avg is not None:
        k = max(int(c.split("_k")[1].split("_")[0]) for c in seeds_avg.columns if "_k" in c)
        add("RetrainSeedsK", str(k))
        for _, row in seeds_avg.iterrows():
            for variant in ("feat", "dir"):
                name = f"RetrainSeeds{variant.title()}{row['estimator'].upper()}"
                for tag in ("retrain_gap", "seed_gap", "stake"):
                    for kk in (1, k):
                        label = "".join(w.title() for w in tag.split("_"))
                        add(f"{name}{label}K{'One' if kk == 1 else 'Many'}",
                            fmt_math(row[f"{variant}_k{kk}_{tag}_mean"]))
    brier = _read(results_dir, "brier_depth.csv")
    if brier is not None:
        for _, row in brier.iterrows():
            name = f"BrierDepth{'Pop' if row['source'] == 'population' else 'Real'}{row['estimator'].upper()}"
            add(f"{name}StakeShareMilli", fmt_percent(row["stake_share_milli"]))
            add(f"{name}StakeShareCenti", fmt_percent(row["stake_share_centi"]))
            add(f"{name}Unconstrained", fmt_percent(row["depth_unconstrained"]))
    retrain = _read(results_dir, "retrain.csv")
    if retrain is not None:
        deep = retrain[retrain["depth"] == "dinf"]
        add("RetrainDeepDifferMin", fmt_percent(deep["share_retrain_differ_mean"].min()))
        add("RetrainDeepDifferMax", fmt_percent(deep["share_retrain_differ_mean"].max()))
        add("RetrainDeepOverStakeMin", f"{deep['retrain_over_stake'].min():.1f}")
        add("RetrainDeepOverStakeMax", f"{deep['retrain_over_stake'].max():.1f}")
        if "coding_minus_avg_mean" in retrain:
            add("RetrainCodingOverAvgMin", fmt_math(retrain["coding_minus_avg_mean"].min()))
            add("RetrainCodingOverAvgMax", fmt_math(retrain["coding_minus_avg_mean"].max()))
            add("RetrainCodingGainRatioMin",
                f"{(retrain['gain_coding_mean'] / retrain['gain_avg_mean']).min():.1f}")
            add("RetrainCodingGainRatioMax",
                f"{(retrain['gain_coding_mean'] / retrain['gain_avg_mean']).max():.0f}")
            add("RetrainCodingOpdepMax", fmt_percent(retrain["coding_opdep_over_stake"].max()))
            add("RetrainCodingBelowMin", fmt_percent(retrain["share_coding_below_opmean"].min()))
            add("RetrainCodingBelowMax", fmt_percent(retrain["share_coding_below_opmean"].max()))
            add("RetrainCodingNotSig", str(int((retrain["coding_minus_avg_p"] >= 0.05).sum())))
    skew_real = _read(results_dir, "real_skew.csv")
    if skew_real is not None:
        add("SkewRealRhoAbsMax", f"{skew_real['spearman_rho'].abs().max():.2f}")
        add("SkewRealRightMin", fmt_percent((skew_real["n_rule_right"] / skew_real["n_decided"]).min()))
        add("SkewRealRightMax", fmt_percent((skew_real["n_rule_right"] / skew_real["n_decided"]).max()))
        add("SkewRealNBelowAvg", str(int((skew_real["skew_minus_avg_mean"] < 0).sum())))
        add("SkewRealPositiveMin", str(int(skew_real["n_positive_skew"].min())))
    timing = _read(results_dir, "timing.csv")
    if timing is not None and "ratio_compiled_dense" in timing:
        ratios = timing.filter(regex="^ratio_compiled_")
        add("TimeAllRatioCompiledMin", f"{ratios.min().min():.2f}")
        add("TimeAllRatioCompiledMax", f"{ratios.max().max():.2f}")
        add("TimeAllShareSecondMax",
            fmt_percent(timing.filter(regex="^share_second_").max().max()))
        add("TimeAllRatioPackageMin", f"{timing['ratio_package'].min():.1f}")
        add("TimeAllRatioPackageMax", f"{timing['ratio_package'].max():.1f}")
        add("TimeAllRatioTwoCallsMin", f"{timing['ratio_two_calls'].min():.1f}")
        add("TimeAllRatioTwoCallsMax", f"{timing['ratio_two_calls'].max():.1f}")
    seed = _read(results_dir, "robustness_seed.csv")
    if seed is not None:
        add("SeedAllOpOverSeedMin", fmt_percent(seed["op_over_seed_mean"].min()))
        add("SeedAllOpOverSeedMax", fmt_percent(seed["op_over_seed_mean"].max()))

    lines = ["% Generated by experiments/make_tables.py from the derived results. Do not edit."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(macros.items())]
    _save(paper_dir, "numbers.tex", "\n".join(lines) + "\n")


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    parser.add_argument("--paper-dir", default=config.PAPER_DIR)
    args = parser.parse_args()

    dataset_tables(args.paper_dir)
    per_dataset = _read(args.results_dir, "real_per_dataset.csv")
    meta = _read(args.results_dir, "real_meta.csv")
    descriptive = _read(args.results_dir, "real_descriptive.csv")
    real_risk = _read(args.results_dir, "real_risk.csv")
    synthetic = _read(args.results_dir, "synthetic_summary.csv")
    if per_dataset is not None:
        result_tables(per_dataset, args.paper_dir)
        meta_table(meta, descriptive, args.paper_dir)
    robust = _read(args.results_dir, "robustness_synthetic.csv")
    risk_table(real_risk, synthetic, descriptive, args.paper_dir, robust=robust,
               seed=_read(args.results_dir, "robustness_seed.csv"),
               sensitivity=_read(args.results_dir, "real_sensitivity.csv"))
    rules = _read(args.results_dir, "alternatives_rules.csv")
    if rules is not None:
        rules_table(rules, args.paper_dir)
    risk_table(real_risk, synthetic, descriptive, args.paper_dir, metric="auc")
    if synthetic is not None:
        synthetic_table(synthetic, args.paper_dir)
    boosting = _read(args.results_dir, "boosting_summary.csv")
    if boosting is not None:
        boosting_table(boosting, args.paper_dir)
    robust = _read(args.results_dir, "robustness_synthetic.csv")
    if robust is not None:
        robustness_table(robust, args.paper_dir)
    learn = _read(args.results_dir, "selectability.csv")
    if learn is not None:
        selectability_table(learn, args.paper_dir)
    timing = _read(args.results_dir, "timing.csv")
    if timing is not None and "ratio_compiled_dense" in timing:
        timing_table(timing, args.paper_dir)
    curvature = _read(args.results_dir, "curvature.csv")
    if curvature is not None:
        curvature_table(curvature, args.paper_dir)
    retrain = _read(args.results_dir, "retrain.csv")
    if retrain is not None:
        retrain_table(retrain, args.paper_dir)
    skew_real = _read(args.results_dir, "real_skew.csv")
    if skew_real is not None:
        skew_real_table(skew_real, args.paper_dir)
    numbers(args.results_dir, args.paper_dir)


if __name__ == "__main__":
    main()
