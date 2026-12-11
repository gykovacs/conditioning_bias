<div align="center">

# 📦 Results

**The complete output of the full experiment run behind the paper**

[Layout](#-layout) ·
[Raw](#-raw-the-output-of-every-experiment) ·
[Derived](#-derived-every-statistic) ·
[Paper](#-paper-the-tables-figures-and-numbers) ·
[Provenance](#-provenance)

</div>

---

These are the files the [pipeline](../experiments) wrote in the full run on which the paper is
based. With them, `make paper` in [`../experiments`](../experiments) regenerates every table,
figure and number of the paper in seconds, without rerunning any experiment.

## 📂 Layout

```
results/
├── raw/        stage 1: the output of every experiment, one file per unit of work
├── derived/    stage 2: every statistic, as CSV (analyze.py)
└── paper/      stage 3: the tables, figures and numbers.tex of the paper
```

> [!NOTE]
> Every raw file carries a `config_hash` column (or field) that identifies the configuration,
> the data digests, the code and the package versions it was computed with. The scores `s_*`
> are 1 - Brier score for classification and r2 for regression; `a_*` is the AUC. Suffixes:
> `leq` and `lt` for the two operators, `avg` / `avg_full` for their exact average, `avg_half`
> for the half-and-half forest.

## 🧪 `raw/`: the output of every experiment

| Path | Experiment | One record per |
|---|---|---|
| `real/<pool>/<estimator>__<dataset>.npz` | E1 (`main`), E4 (`large`), excluded datasets (`excluded`) | test record, split or dataset (see below) |
| `synthetic/<estimator>_m<domain>_d<depth>_n<train>.csv` | E2 | replicate |
| `boosting/<dataset>.csv` | E5 | split and model |
| `robustness/synthetic/`, `robustness/seed/` | E6 | replicate, or split |
| `alternatives/weighted/`, `alternatives/selection/` | E7 | split |
| `curvature/<estimator>_<distribution>_<link>.csv` | E8 | replicate |
| `selectability/<estimator>_<process>.csv` | E9 | replicate |
| `retrain/<estimator>_d<depth>.csv`, `retrain/seeds_<estimator>.csv` | E10 | replicate, or training set |
| `brier_depth/<estimator>_m11_dinf_n100.csv` | E11 | replicate |
| `run_manifest_<stage>.json` | all | run (see [Provenance](#-provenance)) |

Estimators: `dtc`, `dtr`, `rfc`, `rfr` (decision tree and random forest, classification and
regression).

<details>
<summary><b>The arrays of a real-data <code>.npz</code> file</b></summary>

<br>

Load with `numpy.load(path, allow_pickle=True)`. The prefix of an array gives its granularity:

| Prefix | One entry per | Arrays |
|---|---|---|
| `i_` | test record of every split | `i_split`, `i_index` (row in the dataset), `i_y`, `i_p_leq`, `i_p_lt`, `i_p_avg_full`, `i_p_avg_half` (predictions), `i_hit` (reaches a node whose threshold equals its value), `i_frac_trees_hit` (forests: share of trees with such a node) |
| `s_` | split | `s_depth` (selected depth), `s_selected_lt` (operator selected), `s_inner_leq`, `s_inner_lt`, `s_inner_tie` (inner scores), `s_n_internal`, `s_n_lattice` (node counts), `s_visits_exact`, `s_visits_single` (node visits of exact averaging and of a single prediction), and the same counts at unconstrained depth (`s_unc_*`) |
| `d_` | dataset | `d_modal_depth`, `d_all_modal_counts`, `d_all_unc_counts` |

`name`, `estimator`, `n_repeats` and `config_hash` describe the file.

</details>

## 📈 `derived/`: every statistic

| File | Content |
|---|---|
| `real_per_split.csv` | the scores of every real-data final model (pools `main`, `large`, `excluded`) under every prediction rule |
| `real_per_dataset.csv` | per dataset: mean scores, the comparisons A1 to A5 with their tests, and the stake |
| `real_meta.csv`, `real_descriptive.csv` | across datasets: sign tests, intervals, descriptive statistics |
| `real_risk.csv` | the tail of the stake on real data, with bootstrap intervals |
| `real_decisions.csv` | how many class decisions the operator changes, and their accuracy |
| `real_switch.csv` | the gain or loss from switching a model to the other operator |
| `real_sensitivity.csv` | the tail of the stake on subsets of the models (sensitivity analyses) |
| `real_examples.csv` | per-dataset examples quoted in the text |
| `real_skew.csv` | the skew rule out of sample on the real datasets |
| `synthetic_summary.csv` | E2 per configuration |
| `boosting_per_dataset.csv`, `boosting_summary.csv` | E5 |
| `robustness_synthetic.csv`, `robustness_seed.csv` | E6 |
| `alternatives_weighted.csv`, `alternatives_selection.csv`, `alternatives_rules.csv` | E7: count-weighted routing, Brier-score selection, and every prediction rule against the operators |
| `curvature.csv` | E8 |
| `selectability.csv` | E9 |
| `retrain.csv`, `retrain_seeds.csv` | E10 |
| `brier_depth.csv` | E11 |
| `catalogue_susceptibility.csv` | how common lattice features are in the UCI and KEEL catalogue |
| `timing.csv` | the cost of the prediction rules |

The comparisons A1 to A7 are defined in
[`../experiments/README.md`](../experiments/README.md#-what-is-compared).

## 📄 `paper/`: the tables, figures and numbers

The LaTeX tables (`tab_*.tex`), the figures (`*.pdf`) and `numbers.tex`, which defines one macro
per statistic quoted in the text of the paper. Which experiment produces which output is listed
in [`../experiments/README.md`](../experiments/README.md#-where-each-paper-output-comes-from).

## 🔖 Provenance

Each `run_manifest_<stage>.json` records a stage of the run:

| Field | Content |
|---|---|
| `stage`, `arguments` | the command that was run |
| `code_hash` | the hash of the experiment code and the package the results were computed with |
| `config` | the configuration of the stage |
| `environment` | Python, platform, and the versions of numpy, scipy, scikit-learn, pandas, joblib, matplotlib and common-datasets |
| `started`, `finished` | when the stage ran |
| `computed`, `reused` | which units of work were computed and which were reused from an earlier run |

The results were computed with Python 3.11 and scikit-learn 1.6.1, the environment pinned in
[`../requirements-lock.txt`](../requirements-lock.txt). The `git_commit` fields refer to the
authors' development repository; `code_hash` identifies the code.
