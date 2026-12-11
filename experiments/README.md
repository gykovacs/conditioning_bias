# Experiments

Everything the paper reports is produced here, in three stages. Each stage reads only the
output of the one before it.

```
run_real.py, run_synthetic.py   ->  results/raw/        predictions and scores, as computed
analyze.py                      ->  results/derived/    every statistic, as CSV
make_tables.py, make_figures.py ->  results/paper/      tables, figures, numbers.tex
```

The raw results hold the prediction of every test record, so a change in how methods are
compared needs only the second and third stages, which take seconds.

## Running

From this directory, in the environment of `../requirements-lock.txt`:

| Command | What it does |
|---|---|
| `make smoke` | every stage on a tiny configuration, twice; fails if the two passes differ |
| `make real` | E1: nested repeated holdout on the 40 datasets of the main pool |
| `make synthetic` | E2: synthetic experiment |
| `make large` | E4: E1 on 9 larger datasets, 20 splits |
| `make boosting` | E5: gradient boosting pilot (code in `boosting.py`) |
| `make robustness` | E6: data-generating process variants, and seed stakes of the E1 models |
| `make alternatives` | E7: count-weighted routing on the E1 models, and operator selection by the Brier score |
| `make curvature` | E8: skew and curvature of the lattice feature |
| `make selectability` | E9: whether the better operator can be learned from the data |
| `make retrain` | E10: retraining on negated features, and averaging over the codings |
| `make brier-depth` | E11: E6's tail with the depth selected by the Brier score |
| `make timing` | wall-clock cost of the prediction rules (machine-dependent, not in `all` or `smoke`) |
| `make excluded` | E1 on the 3 datasets excluded from the main pool, for disclosure |
| `make paper` | analysis, tables, figures and `numbers.tex` (seconds) |
| `make all` | all of the above |
| `make test` | the unit tests |

Options: `JOBS=8` sets the number of worker processes (default: all cores but two),
`RESULTS=<dir>` and `PAPER=<dir>` redirect the outputs, `PYTHON=<interpreter>`.

Every unit of work (an estimator and a dataset, or a synthetic configuration) is one file,
written when complete. A file is reused only if its configuration hash matches, and the hash
covers the configuration, the data digests, the code of the experiment and of the package,
and the numpy and scikit-learn versions. An interrupted run continues where it stopped.

## The experiments

**E1, real data (`run_real.py main`).** For each of the 40 datasets and four estimators
(decision tree and random forest of scikit-learn, classification scored by AUC and regression
by r2): 100 random splits with 90% for training. Inside the training portion a 5-fold
cross-validation refits the model at every candidate maximum depth (2 to 15, unconstrained)
and scores it with both operators; the depth with the best mean of the two scores is selected,
so the selection does not favor either operator, and then the operator with the better score
at that depth. The model is refit at the selected depth on the whole training portion, as a
final model would be, and predicts the held-out portion with `<=`, with `<`, with their exact
average and, for forests, with the half-and-half average. Stored per test record: the four
predictions and whether the record reaches a node whose threshold equals its value. Stored per
split: the selections, the inner scores, the node counts and the node visits of exact
averaging.

**E2, synthetic (`run_synthetic.py`).** Three standard normal features and one on the domain
{0, ..., m-1}; the target is their noisy sum (or its sign). Each replicate is a final model
fitted once to a fresh training set and scored on a fresh test set of 50,000 records, so its
score is the population-level score and replicates are independent. Configurations: domain
size, depth and training-set size (100 to 10,000) sweeps, each distinct configuration run
once; 1,000 replicates for training sets of at most 200 records, 100 otherwise. A negative
control with a continuous feature must show identical operators, or the analysis fails.

E3, a comparison of a single tree with a forest at matched depths, is no longer part of the
study; the other experiments keep their numbers.

**E4, larger datasets (`run_real.py main --pool large`).** E1 with 20 splits on the five
largest classification and the four largest regression datasets of the catalogue with a
susceptible feature, at least 2,000 records, and no source shared with the main pool. The paper
reports their tail in the risk table; the three datasets excluded from the main pool
(`--pool excluded`) are run for disclosure only.

**E5, boosting pilot (`run_real.py boosting`).** scikit-learn's GradientBoosting (exact CART
trees with mid-point thresholds; depths 2, 3, 4, 5, 6, 8 and 10) and HistGradientBoosting
(binned features, thresholds between consecutive values of the whole training set), otherwise
default settings, on the first 20 splits of E1.

**E6, robustness (`run_robustness.py`).** `synthetic`: models trained on 100 records at
unconstrained depth, 1,000 replicates, under variants of E2's process (the lattice feature's
share of the signal variance 10-75%, three lattice features, an interaction, a skewed count
feature (value k with probability proportional to 0.7^k) entering through a square-root link,
so that the two operators are not exchangeable by symmetry, and a variant with the depth selected
by nested cross-validation instead of unconstrained); its default variant reproduces E2. Every replicate is also refitted with another seed. `seed`: every E1
final model of the main pool refitted with another seed at its selected depth.

**E7, alternatives (`run_alternatives.py`).** `weighted`: the E1 final models (main and large
pools) predicting with count-weighted routing at ties, as C4.5 routes unknown values.
`selection`: E1's nested selection for classification with the Brier score in place of AUC.

**E8, skew and curvature (`run_curvature.py`).** The distribution of the lattice feature
(uniform, small or large values common) and the form of its effect (concave, linear, convex)
varied independently, 1,000 replicates each; mirrored cells check the code.

**E9, learnability (`run_selectability.py`).** In processes where one operator is better (E6's
skewed and interaction processes, E8's skewed linear cells), 500 models per process trained on
100 records: the operator picked by 5-fold cross-validation on the training records and by the
skew rule (`<` when the lattice feature's skewness is positive), against the exact average. The
skew rule is also tested out of sample on the real datasets (`analyze.py`, `real_skew.csv`).

**E10, retraining on negated features (`run_retrain.py`).** In the default process (lattice size
11, 100 records, depth 3 and unconstrained, 500 replicates), a model fitted to `X` and one fitted
with the same random state to `-X`: how far the retrained model under `<=` is from the original
under `<`, which Proposition 1 equates for an idealized learner; and the average over the codings
(both models under `<`), against the exact average, with its operator dependence and how often it
falls below the operators' mean. Finally, Proposition 1 in distribution: for single trees at
unconstrained depth (200 training sets), averages of 100 trees retrained on `-X` under `<=` against
averages of 100 original trees under `<`, next to two independent averages of original trees (the
Monte Carlo floor), once with scikit-learn's seeds only (random feature order) and once with the
direction of every feature drawn at random as well (`retrain_seeds.csv`).

**E11, depth selected by the Brier score (`run_brier_depth.py`).** E6's cvdepth variant for the
two classifiers (E2's process, 100 records, 1,000 replicates), with the depth selected on the mean
Brier score of the two operators instead of AUC; analysed with E7's real-data refits at the
Brier-selected depth (`brier_depth.csv`).

## What is compared

A *final model* is a split of E1 (or a replicate of E2). Scores: 1 - Brier score for
classification (AUC as a secondary measure), r2 for regression. With `s` its test score and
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

Per dataset, differences over the 100 splits are tested with the corrected resampled t-test of
Nadeau and Bengio (variance factor `1/R + 1/9`); across datasets with a sign test (Holm-adjusted
across the four estimators where the paper says so) and a t-interval of the per-dataset means.
Differences that are nonnegative by construction (the exact average against the mid-score, for
the Brier score and r2) are not tested. No comparison
takes a minimum or maximum over the two operators' scores, which would favor averaging by
construction.

## Files

| File | Role |
|---|---|
| `config.py` | every constant: seeds, grids, sample sizes, synthetic configurations |
| `dataset_manifest.csv` | the frozen dataset pools with SHA-256 digests of the data |
| `build_manifest.py` | how the pools were selected; documents the manifest |
| `datasets.py` | loads a dataset of the manifest, verifies its digests, rounds to single precision |
| `core.py` | one nested outer split; node counts; tie detection and node visits |
| `boosting.py` | one split of the gradient boosting experiment |
| `synthetic.py` | the synthetic data-generating process |
| `stats.py` | corrected t-test, sign test, Fisher, Holm, Gini, Wilcoxon |
| `common.py` | thread limits, code and configuration hashes, atomic writes, run manifests |
| `run_real.py`, `run_synthetic.py`, `run_robustness.py`, `run_alternatives.py` | stage 1 |
| `timing.py` | wall-clock timings (machine-dependent, outside `make experiments`) |
| `fast_average.c`, `fast_average.py` | the exact average compiled in C (built with the system compiler on first use, loaded with ctypes), timed by `timing.py` against a compiled single prediction on the same tree arrays |
| `analyze.py` | stage 2 |
| `make_tables.py`, `make_figures.py` | stage 3 |

## Outputs

`results/raw/`
- `real/<pool>/<estimator>__<dataset>.npz`: arrays prefixed `i_` hold one entry per test
  record of every split (`i_split`, `i_index`, `i_y`, `i_p_leq`, `i_p_lt`, `i_p_avg_full`,
  `i_p_avg_half`, `i_hit`, `i_frac_trees_hit`); `s_` one entry per split; `d_` one per dataset.
- `synthetic/<configuration>.csv`: one row per replicate.
- `boosting/<dataset>.csv`: one row per split and model.
- `robustness/`, `alternatives/`: one file per variant or estimator and dataset.
- `run_manifest_<stage>.json`: git commit, code hash, package versions, configuration, timing.

`results/derived/`: `real_per_split.csv`, `real_per_dataset.csv`, `real_meta.csv`,
`real_descriptive.csv`, `real_risk.csv`, `real_decisions.csv`, `real_switch.csv`,
`synthetic_summary.csv`, `boosting_*.csv`, `robustness_*.csv`, `alternatives_*.csv`,
`catalogue_susceptibility.csv`, `timing.csv`.

## Reproducibility

- **Environment.** `requirements-lock.txt` pins every package. A dataset that differs from the
  digests in the manifest is refused.
- **Precision and ties.** scikit-learn compares features in single precision; the datasets are
  rounded to single precision on loading and the package rounds as well. A mid-point computed
  in double precision from single precision values can miss a lattice value by a rounding
  error (between 0.1 and 0.3 it is not float32(0.2)), so a record counts as at a threshold
  when it equals the threshold rounded to single precision (`conditioning_bias.is_tie`). Predictions under both
  operators come from scikit-learn's own prediction of the model with shifted thresholds
  (`conditioning_bias.shift_tree`), which routes such ties by the operator.
- **Seeds.** Splits, inner folds and model fits are seeded from `config.RANDOM_SEED`; each
  synthetic replicate has its own training and test streams derived from the configuration
  name. Nothing depends on the number of worker processes or the order of execution; each
  worker is single-threaded.
- **Checks.** `make smoke` runs the pipeline twice and compares the outputs byte for byte.
  The analysis fails if the two operators ever disagree on a record that reaches no tie, and
  if they differ at all in the negative control.
- **Numbers in the text.** `make_tables.py` writes `numbers.tex`; the paper quotes
  statistics only through its macros.
