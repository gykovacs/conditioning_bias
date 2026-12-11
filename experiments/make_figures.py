"""
Writes the figures of the paper.

  python make_figures.py

  risk_profile.pdf   the share of final models falling short of the mean of the operators by
                     more than x: fixed operator and half-and-half forest (the exact
                     average has none by construction)
  fade.pdf           how the stake of a final model shrinks with the training-set size
  tree_routes.pdf, tree_mirrored.pdf, tab_loan.tex
                     the worked example: the fitted tree with the routes of both operators,
                     its mirrored copy, and the table of its training records
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.lines
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

import config

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "cm"

TITLES = {"dtc": "Decision tree, classification", "rfc": "Random forest, classification",
          "dtr": "Decision tree, regression", "rfr": "Random forest, regression"}


def _save(fig, paper_dir, name):
    os.makedirs(paper_dir, exist_ok=True)
    path = os.path.join(paper_dir, name)
    # no creation date, so that the same data gives the same file
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote {path}")


def _synthetic(results_dir):
    paths = glob.glob(os.path.join(results_dir, "raw", "synthetic", "*.csv"))
    if not paths:
        return None
    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return frame[~frame["control"].astype(bool)]


def _shortfalls(frame):
    """Shortfall below the mean of the operators: operators (both), half-and-half, exact."""
    mid = (frame["s_leq"] + frame["s_lt"]) / 2
    return {
        "a fixed operator": np.concatenate([(mid - frame["s_leq"]).clip(lower=0).values,
                                            (mid - frame["s_lt"]).clip(lower=0).values]),
        "half-and-half": (mid - frame["s_half"]).clip(lower=0).values
        if frame["s_half"].notna().any() else None,
        "exact average": (mid - frame["s_avg"]).clip(lower=0).values,
    }


def risk_profile_figure(results_dir, paper_dir):
    """
    The share of final models falling short of the mean of the two operators by more than x,
    for a fixed operator and the half-and-half forest (the exact average has none by
    construction, so it is not drawn): population scores of final models trained on 100
    records (synthetic, unconstrained depth), and test scores on the main pool of real datasets.
    """
    synthetic = _synthetic(results_dir)
    path = os.path.join(results_dir, "derived", "real_per_split.csv")
    if synthetic is None or not os.path.exists(path):
        return
    synthetic = synthetic.assign(s_avg=synthetic["s_avg_full"], s_half=synthetic["s_avg_half"])
    real = pd.read_csv(path)
    real = real[real["pool"] == "main"]
    rows = [("population, $n = 100$",
             lambda e: synthetic[(synthetic["estimator"] == e) & (synthetic["n_train"] == 100)
                                 & synthetic["depth"].isna()]),
            ("real data, held out", lambda e: real[real["estimator"] == e])]
    styles = {"a fixed operator": ("#c0392b", "-"), "half-and-half": ("#7f8c8d", "--"),
              "exact average": ("#1f4e8c", "-")}
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.3), sharex=True, sharey=True)
    for i, (row_label, select) in enumerate(rows):
        for j, estimator in enumerate(config.ESTIMATORS):
            ax = axes[i, j]
            frame = select(estimator)
            grid = np.logspace(-6, 0, 200)
            for label, values in _shortfalls(frame).items():
                # the exact average has no shortfall by construction: nothing to plot
                if values is None or len(values) == 0 or label == "exact average":
                    continue
                share = np.array([(values > x).mean() for x in grid])
                color, style = styles[label]
                ax.plot(grid, np.where(share > 0, share, np.nan), color=color, linestyle=style,
                        linewidth=1.2, label=label)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(1e-5, 1)
            ax.set_ylim(1e-3, 1)
            ax.axvline(1e-2, color="#bbb", linewidth=0.6, linestyle=":")
            ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(TITLES[estimator], fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{row_label}\nshare of final models", fontsize=7)
            if i == 1:
                ax.set_xlabel("shortfall below $s^{mid}$ exceeding", fontsize=7)
    # one legend for the figure, above the panels, where it covers no curve
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6.5, loc="upper center", ncol=3, handlelength=2.5,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, paper_dir, "risk_profile.pdf")


def fade_figure(results_dir, paper_dir):
    """How the stake of a final model shrinks with the training-set size (population scores)."""
    path = os.path.join(results_dir, "derived", "synthetic_summary.csv")
    if not os.path.exists(path):
        return
    summary = pd.read_csv(path)
    summary = summary[(~summary["control"].astype(bool)) & (summary["domain_size"] == 11)
                      & (summary["depth"].isna() | (summary["depth"] == 8))]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.85))
    colors = {"dtc": "#c0392b", "rfc": "#e67e22", "dtr": "#1f4e8c", "rfr": "#5dade2"}
    for estimator in config.ESTIMATORS:
        for depth, style in [(None, "-"), (8, "--")]:
            sub = summary[(summary["estimator"] == estimator)
                          & ((summary["depth"].isna()) if depth is None
                             else (summary["depth"] == depth))].sort_values("n_train")
            label = f"{config.ESTIMATOR_LABELS[estimator]}, " + ("unconstrained" if depth is None
                                                                  else "depth 8")
            axes[0].plot(sub["n_train"], sub["stake_share_milli"] * 100, color=colors[estimator],
                         linestyle=style, marker="o", markersize=3, label=label)
            axes[1].plot(sub["n_train"], sub["stake_mean"].where(sub["stake_mean"] > 0),
                         color=colors[estimator], linestyle=style, marker="o", markersize=3)
    axes[0].set_ylabel("models with\nstake $> 10^{-3}$ (%)", fontsize=7.5)
    axes[1].set_ylabel("mean stake\n$|s^{\\leq} - s^{<}|$", fontsize=7.5)
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("training records", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, ncol=4, handlelength=2.5, frameon=False,
               loc="lower center")
    fig.tight_layout(rect=[0, 0.14, 1, 1])
    _save(fig, paper_dir, "fade.pdf")


def _draw_tree(nodes, edges, paper_dir, name, routes=(), tie=None, legend_loc="lower left"):
    """
    Draws a small tree at its printed size: 3.4 in wide, 7.5 pt node labels, so that it is
    included without scaling. `routes` are (list of node keys, colour, line style, legend
    label) drawn over the edges, side by side where they share an edge; `tie` is the node
    whose threshold the record meets, drawn with a heavier border.
    """
    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    ax.set_xlim(-0.6, 11.0)
    ax.set_ylim(-0.25, 5.6)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    # padding between the text and the box border, in inches
    pad_x, pad_y = 0.07, 0.045
    x_per_inch = 11.6 / 3.4
    y_per_inch = 5.85 / 1.6
    boxes = {}
    for key, (x, y, label) in nodes.items():
        text = ax.text(x, y, label, ha="center", va="center", fontsize=7.5, zorder=3)
        # size the box from the rendered extent of its label, not from a glyph count
        (x0, y0), (x1, y1) = to_data.transform(text.get_window_extent(renderer).get_points())
        width = (x1 - x0) + 2 * pad_x * x_per_inch
        height = max(y1 - y0, 0.3) + 2 * pad_y * y_per_inch
        ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0,rounding_size=0.12", linewidth=1.6 if key == tie else 0.7,
            edgecolor="black", facecolor="white", zorder=2))
        boxes[key] = (x, y, height)
    on_route = {(a, b) for keys, *_ in routes for a, b in zip(keys[:-1], keys[1:])}
    shared = {e for e in on_route
              if sum(e in set(zip(k[:-1], k[1:])) for k, *_ in routes) > 1}
    for parent, child, label, _ in edges:
        px, py, ph = boxes[parent]
        cx, cy, ch = boxes[child]
        start = (px + (0.28 if cx > px else (-0.28 if cx < px else 0)), py - ph / 2 - 0.08)
        end = (cx, cy + ch / 2 + 0.1)
        if (parent, child) not in on_route:
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7,
                                         linewidth=0.7, color="black", zorder=1))
        # the label on the middle of the edge, over every line drawn along it (one thin arrow,
        # or one or two routes side by side), which it interrupts: shallow edges leave no
        # room beside them between the boxes, and a label beside them would be crossed
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, label,
                ha="center", va="center", fontsize=7, style="italic", zorder=4,
                bbox={"boxstyle": "round,pad=0.12,rounding_size=0.2", "facecolor": "white",
                      "edgecolor": "none"})
    # the routes of the record, offset sideways so that shared edges show both
    handles = []
    for k, (keys, colour, style, label) in enumerate(routes):
        for parent, child in zip(keys[:-1], keys[1:]):
            offset = (k - (len(routes) - 1) / 2) * 0.22 if (parent, child) in shared else 0
            px, py, ph = boxes[parent]
            cx, cy, ch = boxes[child]
            start = (px + (0.28 if cx > px else -0.28) + offset, py - ph / 2 - 0.08)
            end = (cx + offset, cy + ch / 2 + 0.1)
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                         linewidth=1.6, linestyle=style, color=colour,
                                         zorder=1.5))
        handles.append(matplotlib.lines.Line2D([], [], color=colour, linestyle=style,
                                               linewidth=1.6, label=label))
    if handles:
        ax.legend(handles=handles, loc=legend_loc, fontsize=7, frameon=False,
                  handlelength=2.2, borderaxespad=0.1)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    os.makedirs(paper_dir, exist_ok=True)
    path = os.path.join(paper_dir, name)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote {path}")


# The worked example: five past loan cases (income in thousands, dependents, 1 if the loan
# defaulted) and an applicant whose 3 dependents meet a threshold of the tree grown from them.
LOAN_RECORDS = [(60, 1, 1), (80, 1, 0), (50, 2, 0), (50, 4, 1), (70, 4, 0)]
LOAN_FEATURES = ["income", "dependents"]
LOAN_APPLICANT = (50, 3)


def _loan_label(feature, threshold, mirrored):
    unit = "k" if LOAN_FEATURES[feature] == "income" else ""
    if mirrored:
        return f"$-${LOAN_FEATURES[feature]} $\\leq$ $-${-threshold:g}{unit}"
    return f"{LOAN_FEATURES[feature]} $\\leq$ {threshold:g}{unit}"


def _loan_layout(tree, mirrored):
    """Node positions from the fitted tree: leaves left to right, parents above the middle."""
    t = tree.tree_
    xs, ys, order = {}, {}, []

    def leaves(node, depth):
        ys[node] = 5.0 - 1.45 * depth
        if t.children_left[node] < 0:
            order.append(node)
            return
        leaves(t.children_left[node], depth + 1)
        leaves(t.children_right[node], depth + 1)
    leaves(0, 0)
    for rank, node in enumerate(order):
        xs[node] = 0.8 + rank * 9.4 / max(1, len(order) - 1)

    def centre(node):
        if t.children_left[node] < 0:
            return xs[node]
        xs[node] = (centre(t.children_left[node]) + centre(t.children_right[node])) / 2
        return xs[node]
    centre(0)
    nodes, edges = {}, []
    for node in xs:
        if t.children_left[node] < 0:
            label = "defaults" if np.argmax(t.value[node][0]) == 1 else "pays"
        else:
            label = _loan_label(t.feature[node], t.threshold[node], mirrored)
        nodes[node] = (xs[node], ys[node], label)
        if t.children_left[node] >= 0:
            edges.append((node, t.children_left[node], "yes", 0))
            edges.append((node, t.children_right[node], "no", 0))
    return nodes, edges


def _route(tree, x, strict):
    """The nodes a record visits, and the node where its value equals the threshold."""
    t, node, path, tie = tree.tree_, 0, [0], None
    while t.children_left[node] >= 0:
        value, threshold = x[t.feature[node]], t.threshold[node]
        if value == threshold and tie is None:
            tie = node
        left = value < threshold if strict else value <= threshold
        node = t.children_left[node] if left else t.children_right[node]
        path.append(node)
    return path, tie


def loan_tree():
    """The tree scikit-learn grows from the five past cases."""
    from sklearn.tree import DecisionTreeClassifier  # pylint: disable=import-outside-toplevel
    data = np.array(LOAN_RECORDS, dtype=float)
    return DecisionTreeClassifier(random_state=config.RANDOM_SEED).fit(
        data[:, :2], data[:, 2].astype(int))


def tree_figures(paper_dir):
    """
    The worked example, drawn from the fitted tree: (a) the tree with the applicant's route
    under each operator, (b) the mirrored tree with the negated applicant's route under '<='.
    Also writes the five records as a table.
    """
    from conditioning_bias import mirror_tree  # pylint: disable=import-outside-toplevel
    blue, red = "#1f5fa8", "#c0392b"
    tree = loan_tree()
    applicant = np.array(LOAN_APPLICANT, dtype=float)
    nodes, edges = _loan_layout(tree, mirrored=False)
    route_leq, tie = _route(tree, applicant, strict=False)
    route_lt, _ = _route(tree, applicant, strict=True)
    routes = [(route_leq, blue, "-", r"applicant, evaluated with $\leq$"),
              (route_lt, red, "-", r"applicant, evaluated with $<$")]
    _draw_tree(nodes, edges, paper_dir, "tree_routes.pdf", routes=routes, tie=tie,
               legend_loc="lower right")

    mirrored = mirror_tree(tree)
    nodes, edges = _loan_layout(mirrored, mirrored=True)
    route, tie = _route(mirrored, -applicant, strict=False)
    _draw_tree(nodes, edges, paper_dir, "tree_mirrored.pdf",
               routes=[(route, red, "-", r"negated applicant, with $\leq$")],
               tie=tie, legend_loc="lower left")

    lines = ["\\begin{tabular}{rrr}", "\\toprule",
             "income (k) & dependents & target \\\\", "\\midrule"]
    lines += [f"{a} & {b} & {c} \\\\" for a, b, c in LOAN_RECORDS]
    lines += ["\\bottomrule", "\\end{tabular}"]
    path = os.path.join(paper_dir, "tab_loan.tex")
    with open(path, "w", encoding="utf-8") as file:
        file.write("% Generated by experiments/make_figures.py. Do not edit.\n"
                   + "\n".join(lines) + "\n")
    print(f"wrote {path}")


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    parser.add_argument("--paper-dir", default=config.PAPER_DIR)
    args = parser.parse_args()
    risk_profile_figure(args.results_dir, args.paper_dir)
    fade_figure(args.results_dir, args.paper_dir)
    tree_figures(args.paper_dir)


if __name__ == "__main__":
    main()
