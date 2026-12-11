<div align="center">

# 🔬 Experiments

**The pipeline behind every table, figure and number of the paper**

[Pipeline](#-the-pipeline) ·
[Running](#-running) ·
[Paper outputs](#-where-each-paper-output-comes-from) ·
[Experiments](#-the-experiments) ·
[Comparisons](#-what-is-compared) ·
[Files](#-files) ·
[Reproducibility](#-reproducibility)

</div>

---

## 🧭 The pipeline

The pipeline has three stages, and each stage reads only the output of the one before it:

```mermaid
flowchart LR
    S1["<b>Stage 1</b><br/>run_*.py"] -->|"predictions and scores,<br/>as computed"| RAW[("results/raw/")]
    RAW --> S2["<b>Stage 2</b><br/>analyze.py"]
    S2 -->|"every statistic,<br/>as CSV"| DER[("results/derived/")]
    DER --> S3["<b>Stage 3</b><br/>make_tables.py<br/>make_figures.py"]
    S3 -->|"tables, figures,<br/>numbers.tex"| P[("results/paper/")]
```

Stage 1 stores the prediction of every test record, so a change in how methods are compared
reruns only stages 2 and 3, which take seconds.

## 🚀 Running

From this directory, in the environment of [`../requirements-lock.txt`](../requirements-lock.txt):

| Command | What it does | Time on 16 cores |
|---|---|---|
| `make paper` | stages 2 and 3: analysis, tables, figures and `numbers.tex` | seconds |
| `make smoke` | every stage on a tiny configuration, twice; fails if the two passes differ | minutes |
| `make all` | every experiment, then `make paper` | hours |
| `make test` | the unit tests | about a minute |

<details>
<summary><b>One experiment at a time</b></summary>

<br>

| Command | Experiment |
|---|---|
| `make real` | **E1**: nested repeated holdout on the 40 datasets of the main pool |
| `make synthetic` | **E2**: synthetic experiment |
| `make large` | **E4**: E1 on 9 larger datasets, 20 splits |
| `make boosting` | **E5**: gradient boosting pilot |
| `make robustness` | **E6**: variants of the data-generating process, and seed stakes of the E1 models |
| `make alternatives` | **E7**: count-weighted routing, and operator selection by the Brier score |
| `make curvature` | **E8**: skew and curvature of the lattice feature |
| `make selectability` | **E9**: whether the better operator can be learned from the data |
| `make retrain` | **E10**: retraining on negated features, and averaging over the codings |
| `make brier-depth` | **E11**: E6's tail with the depth selected by the Brier score |
| `make excluded` | E1 on the 3 datasets excluded from the main pool, for disclosure |
| `make timing` | wall-clock cost of the prediction rules (machine-dependent, not part of `all` or `smoke`) |

</details>

**Options:** `JOBS=8` sets the number of worker processes (default: all cores but two),
`RESULTS=<dir>` and `PAPER=<dir>` redirect the outputs, and `PYTHON=<interpreter>` selects the
interpreter.

> [!NOTE]
> Every unit of work (an estimator and a dataset, or a synthetic configuration) is one file,
> written when complete. A file is reused only if its configuration hash matches; the hash
> covers the configuration, the data digests, the code of the experiment and of the package,
> and the numpy and scikit-learn versions. An interrupted run continues where it stopped. The
> included results were computed before a later compatibility fix to the package (support for
> scikit-learn 1.10), so `make all` recomputes them rather than reusing them; `make paper`
> works from them directly.

## 🧾 Where each paper output comes from

All outputs are written to [`../results/paper/`](../results/paper).

| Output | Content | Experiments |
|---|---|---|
| `tab_datasets_*.tex` | the datasets of the main pool | (the frozen manifest) |
| `tab_results_*.tex`, `tab_meta.tex` | per-dataset and pooled comparisons of the operators and of averaging | E1 |
| `tab_risk.tex`, `tab_risk_auc.tex` | the tail of the stake: real data and population, Brier score / r2 and AUC | E1, E2, E4, E6 |
| `risk_profile.pdf` | the share of models falling short of the operators' mean | E1, E2 |
| `fade.pdf` | how the stake shrinks with the training-set size | E2 |
| `tab_synthetic.tex` | the synthetic sweeps over domain size, depth and training size | E2 |
| `tab_boosting.tex` | gradient boosting and histogram gradient boosting | E5 |
| `tab_robustness.tex` | variants of the data-generating process | E6 |
| `tab_rules.tex` | averaging against count-weighted routing and operator selection | E7 |
| `tab_curvature.tex` | skew and curvature of the lattice feature | E8 |
| `tab_selectability.tex` | picking the operator by cross-validation or by the skew rule | E9 |
| `tab_skew_real.tex` | the skew rule out of sample on the real datasets | E1 |
| `tab_retrain.tex` | retraining on negated features, and averaging over the codings | E10 |
| `tab_timing.tex` | the cost of exact averaging | timing |
| `tab_loan.tex`, `tree_routes.pdf`, `tree_mirrored.pdf` | the worked loan example | (no data) |
| `numbers.tex` | one macro per statistic quoted in the text | all, including E11 and the dataset catalogue |

## 🧪 The experiments

The experiments are numbered as in the paper. E3, an earlier comparison of a single tree with a
forest at matched depths, was retired; the other experiments keep their numbers.

<details>
<summary><b>E1 · Real data</b> &nbsp;<code>run_real.py main</code></summary>

<br>

For each of the 40 datasets and four estimators (decision tree and random forest of
scikit-learn; classification scored by AUC and regression by r2): 100 random splits with 90% for
training.

- **Depth selection.** Inside the training portion a 5-fold cross-validation refits the model at
  every candidate maximum depth (2 to 15, unconstrained) and scores it with both operators. The
  depth with the best mean of the two scores is selected, so the selection does not favor
  either operator; then the operator with the better score at that depth.
- **Final model.** The model is refit at the selected depth on the whole training portion, as a
  final model would be, and predicts the held-out portion with `<=`, with `<`, with their exact
  average and, for forests, with the half-and-half average.
- **Stored.** Per test record: the four predictions and whether the record reaches a node whose
  threshold equals its value. Per split: the selections, the inner scores, the node counts and
  the node visits of exact averaging.

</details>

<details>
<summary><b>E2 · Synthetic</b> &nbsp;<code>run_synthetic.py</code></summary>

<br>

Three standard normal features and one on the domain {0, ..., m-1}; the target is their noisy
sum (or its sign). Each replicate is a final model fitted once to a fresh training set and
scored on a fresh test set of 50,000 records, so its score is the population-level score and
replicates are independent.

- **Configurations:** sweeps over the domain size, the depth and the training-set size (100 to
  10,000), each distinct configuration run once.
- **Replicates:** 1,000 for training sets of at most 200 records, 100 otherwise.
- **Negative control:** with a continuous feature the operators must be identical, or the
  analysis fails.

</details>

<details>
<summary><b>E4 · Larger datasets</b> &nbsp;<code>run_real.py main --pool large</code></summary>

<br>

E1 with 20 splits on the five largest classification and the four largest regression datasets
of the catalogue that have a susceptible feature, at least 2,000 records, and no source shared
with the main pool. The paper reports their tail in the risk table. The three datasets excluded
from the main pool (`--pool excluded`) are run for disclosure only.

</details>

<details>
<summary><b>E5 · Boosting pilot</b> &nbsp;<code>run_real.py boosting</code></summary>

<br>

scikit-learn's GradientBoosting (exact CART trees with mid-point thresholds; depths 2, 3, 4, 5,
6, 8 and 10) and HistGradientBoosting (binned features, thresholds between consecutive values
of the whole training set), otherwise with default settings, on the first 20 splits of E1.

</details>

<details>
<summary><b>E6 · Robustness</b> &nbsp;<code>run_robustness.py synthetic | seed</code></summary>

<br>

- **`synthetic`:** models trained on 100 records at unconstrained depth, 1,000 replicates, under
  variants of E2's process:
  - the lattice feature's share of the signal variance from 10% to 75%;
  - three lattice features;
  - an interaction;
  - a skewed count feature (value k with probability proportional to 0.7^k) entering through a
    square-root link, so that the two operators are not exchangeable by symmetry;
  - the depth selected by nested cross-validation instead of unconstrained.

  The default variant reproduces E2. Every replicate is also refitted with another seed.
- **`seed`:** every E1 final model of the main pool refitted with another seed at its selected
  depth.

</details>

<details>
<summary><b>E7 · Alternatives</b> &nbsp;<code>run_alternatives.py weighted | selection</code></summary>

<br>

- **`weighted`:** the E1 final models (main and large pools) predicting with count-weighted
  routing at ties, as C4.5 routes unknown values.
- **`selection`:** E1's nested selection for classification, with the Brier score in place of
  AUC.

</details>

<details>
<summary><b>E8 · Skew and curvature</b> &nbsp;<code>run_curvature.py</code></summary>

<br>

The distribution of the lattice feature (uniform, small values common, large values common) and
the form of its effect (concave, linear, convex) are varied independently, with 1,000 replicates
each. Mirrored cells check the code.

</details>

<details>
<summary><b>E9 · Learnability</b> &nbsp;<code>run_selectability.py</code></summary>

<br>

In processes where one operator is better (E6's skewed and interaction processes, E8's skewed
linear cells), 500 models per process are trained on 100 records. The operator picked by 5-fold
cross-validation on the training records, and the one picked by the skew rule (`<` when the
lattice feature's skewness is positive), are compared with the exact average. The skew rule is
also tested out of sample on the real datasets (`analyze.py`, `real_skew.csv`).

</details>

<details>
<summary><b>E10 · Retraining on negated features</b> &nbsp;<code>run_retrain.py</code></summary>

<br>

In the default process (lattice size 11, 100 records, depth 3 and unconstrained, 500
replicates), a model is fitted to `X` and another, with the same random state, to `-X`.

- **Retrained against original:** how far the retrained model under `<=` is from the original
  under `<`, which Proposition 1 equates for an idealized learner.
- **Averaging over the codings:** both models under `<`, against the exact average, with its
  dependence on the operator and how often it falls below the operators' mean.
- **Proposition 1 in distribution:** for single trees at unconstrained depth (200 training
  sets), averages of 100 trees retrained on `-X` under `<=` against averages of 100 original
  trees under `<`, next to two independent averages of original trees (the Monte Carlo floor).
  This is done once with scikit-learn's seeds only (random feature order), and once with the
  direction of every feature drawn at random as well (`retrain_seeds.csv`).

</details>

<details>
<summary><b>E11 · Depth selected by the Brier score</b> &nbsp;<code>run_brier_depth.py</code></summary>

<br>

E6's cvdepth variant for the two classifiers (E2's process, 100 records, 1,000 replicates), with
the depth selected on the mean Brier score of the two operators instead of AUC. It is analysed
together with E7's real-data refits at the Brier-selected depth (`brier_depth.csv`).

</details>

## 📐 What is compared

A *final model* is a split of E1 or a replicate of E2. Its scores are 1 - Brier score for
classification (AUC as a secondary measure) and r2 for regression. With `s` its test score and
`s_mid = (s_leq + s_lt) / 2` the expected score of an operator picked without knowing which is
better:

| Id | Quantity | Question |
|---|---|---|
| A1 | `s_leq - s_lt` | Is either operator better? (corrected test, and a confidence interval) |
| A2 | stake `abs(s_leq - s_lt)` | How much is at stake in the choice, and how heavy is its tail? |
| A3 | `s_avg - s_mid` | Does averaging change the expected score? |
| A4 | `s_avg - s_leq`, `s_avg - s_lt` | Averaging against each operator |
| A5 | `s_sel - s_avg` | Can cross-validation pick the operator instead? |
| A6 | `max(0, s_mid - s)` for each method | The downside of each method, and how much of the operators' downside averaging removes |
| A7 | A1 and A3 on the records that reach a tie | Is the effect diluted by unaffected records? |

**Statistics.** Per dataset, differences over the 100 splits are tested with the corrected
resampled t-test of Nadeau and Bengio (variance factor `1/R + 1/9`). Across datasets, a sign
test (Holm-adjusted across the four estimators where the paper says so) and a t-interval of the
per-dataset means are used. Differences that are nonnegative by construction (the exact average
against the mid-score, for the Brier score and r2) are not tested.

> [!IMPORTANT]
> No comparison takes a minimum or maximum over the two operators' scores, which would favor
> averaging by construction.

## 📁 Files

| File | Stage | Role |
|---|:---:|---|
| `config.py` | | every constant: seeds, grids, sample sizes, synthetic configurations |
| `dataset_manifest.csv` | | the frozen dataset pools with SHA-256 digests of the data |
| `build_manifest.py` | | how the pools were selected; documents the manifest |
| `datasets.py` | | loads a dataset of the manifest, verifies its digests, rounds to single precision |
| `core.py` | | one nested outer split; node counts; tie detection and node visits |
| `synthetic.py` | | the synthetic data-generating process |
| `boosting.py` | | one split of the gradient boosting experiment |
| `stats.py` | | corrected t-test, sign test, Fisher, Holm, Gini, Wilcoxon |
| `common.py` | | thread limits, code and configuration hashes, atomic writes, run manifests |
| `run_real.py` | 1 | E1, E4, E5 |
| `run_synthetic.py` | 1 | E2 |
| `run_robustness.py` | 1 | E6 |
| `run_alternatives.py` | 1 | E7 |
| `run_curvature.py` | 1 | E8 |
| `run_selectability.py` | 1 | E9 |
| `run_retrain.py` | 1 | E10 |
| `run_brier_depth.py` | 1 | E11 |
| `timing.py` | 1 | wall-clock timings (machine-dependent, outside `make all`) |
| `fast_average.c`, `fast_average.py` | 1 | the exact average compiled in C (built with the system compiler on first use, loaded with ctypes), timed against a compiled single prediction on the same tree arrays |
| `analyze.py` | 2 | every statistic, into `results/derived/` |
| `make_tables.py`, `make_figures.py` | 3 | tables, figures and `numbers.tex`, into `results/paper/` |

What each result file holds is described in [`../results/README.md`](../results/README.md).

## 🔁 Reproducibility

| | |
|---|---|
| 📌 **Environment** | `requirements-lock.txt` pins every package. A dataset that differs from the digests in the manifest is refused. |
| 🎯 **Precision and ties** | scikit-learn compares features in single precision; the datasets are rounded to single precision on loading, and the package rounds as well. A mid-point computed in double precision from single precision values can miss a lattice value by a rounding error (between 0.1 and 0.3 it is not float32(0.2)), so a record counts as at a threshold when it equals the threshold rounded to single precision (`conditioning_bias.is_tie`). Predictions under both operators come from scikit-learn's own prediction of the model with shifted thresholds (`conditioning_bias.shift_tree`), which routes such ties by the operator. |
| 🎲 **Seeds** | Splits, inner folds and model fits are seeded from `config.RANDOM_SEED`; each synthetic replicate has its own training and test streams derived from the configuration name. Nothing depends on the number of worker processes or the order of execution; each worker is single-threaded. |
| ✅ **Checks** | `make smoke` runs the pipeline twice and compares the outputs byte for byte. The analysis fails if the two operators ever disagree on a record that reaches no tie, and if they differ at all in the negative control. |
| 🔢 **Numbers in the text** | `make_tables.py` writes `numbers.tex`, and the paper quotes statistics only through its macros. |
