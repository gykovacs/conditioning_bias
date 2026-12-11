<div align="center">

# conditioning_bias

### `x <= t` or `x < t`? Tree predictions that do not depend on the answer.

*Decision trees, random forests and gradient boosting that predict with either comparison
operator, or with their exact average*

[![Tests](https://github.com/gykovacs/conditioning_bias/actions/workflows/pythonpackage.yml/badge.svg)](https://github.com/gykovacs/conditioning_bias/actions/workflows/pythonpackage.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%89%A51.4-f7931e?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Reproducible](https://img.shields.io/badge/results-fully%20reproducible-2ea44f)](#-reproducing-the-paper)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[The problem](#-the-problem) ·
[Findings](#-findings) ·
[Install](#-installation) ·
[Quick start](#-quick-start) ·
[API](#-api-at-a-glance) ·
[Affected models](#-which-models-are-affected) ·
[Reproduce](#-reproducing-the-paper) ·
[Cite](#-citation)

</div>

---

> [!NOTE]
> This repository accompanies the paper **The Conditioning Bias of Tree Models Trained on Small
> Data, and Its Removal** by Gábor Timár and György Kovács (under review). It contains the
> `conditioning_bias` package, which implements the remedy for scikit-learn models, and the
> pipeline and results that reproduce every table, figure and number of the paper.

## 🌳 The problem

A binary tree places each threshold half-way between two observed values and sends a record to
the left child by one of two comparisons, depending on the software:

<div align="center">

| | `x <= t` | `x < t` |
|---|:---:|:---:|
| **used by** | scikit-learn | the R package `tree` |

</div>

For a continuous feature the choice is immaterial. When a feature takes values on a **lattice**
(an integer age, a count, an amount rounded to whole units), the mid-point of 2 and 4 is 3,
itself a possible value, and a record with the value 3 goes left under one operator and right
under the other. In the loan example of the paper, the same applicant is predicted to pay under
`<=` and to default under `<`:

<p align="center">
  <img src="docs/tree_routes.png" alt="A decision tree in which an applicant with 3 dependents reaches the leaf 'pays' under the operator <= and the leaf 'defaults' under <" width="520">
</p>

The prediction thus depends on a convention of the software that the user did not choose. We
call this dependence the **conditioning bias**.

## 📊 Findings

| | Finding |
|---|---|
| 🔍 **Common** | Lattice features occur in **86%** of the 44 binary classification and in **all 32** regression datasets of the UCI and KEEL repositories. |
| ⚖️ **Neither operator is better** | Coding a feature in the opposite direction exchanges the two operators. On 40 small real datasets, neither cross-validation nor the skewness of the features identifies the better one. |
| 🎯 **Small data is at risk** | With 100 training records and the depth selected by cross-validation, **7.2% to 30%** of the models have more than 10<sup>-3</sup> of their Brier score or R<sup>2</sup> at stake, and up to **1.2%** more than 10<sup>-2</sup>. |
| ✅ **Averaging removes it** | For probabilities and regression values and any loss convex in the prediction, the average of the two operators never scores below their mean. Computed exactly in compiled code, it takes **1.07 to 1.30 times** the time of a single prediction. |

The stake shrinks quickly as the training set grows:

<p align="center">
  <img src="docs/stake_by_training_size.png" alt="Share of models with a stake above 0.001, and the mean stake, against the number of training records, for decision trees and random forests" width="760">
</p>

## 📦 Installation

```bash
pip install git+https://github.com/gykovacs/conditioning_bias.git
```

or, from a clone:

```bash
pip install .                         # numpy, scipy and scikit-learn
pip install ".[tests]"                # with the test dependencies
pip install ".[experiments,tests]"    # with everything the pipeline of the paper needs
```

## 🚀 Quick start

The loan example of the paper, with scikit-learn's own decision tree:

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from conditioning_bias import predict_operator, predict_averaged, threshold_hits

#             income (k), dependents
X = np.array([[60, 1], [80, 1], [50, 2], [50, 4], [70, 4]])
y = np.array([1, 0, 0, 1, 0])                        # 1: defaults, 0: pays
tree = DecisionTreeClassifier(random_state=5).fit(X, y)

applicant = np.array([[50, 3]])
threshold_hits(applicant, tree)            # array([ True])  the prediction depends on the operator
predict_operator(tree, applicant, "<=")    # [[1., 0.]]      pays      (= tree.predict_proba)
predict_operator(tree, applicant, "<")     # [[0., 1.]]      defaults
predict_averaged(tree, applicant)          # [[0.5, 0.5]]    no longer depends on the choice
```

## 🧰 API at a glance

| Function or class | What it does |
|---|---|
| `predict_operator(model, X, operator)` | predictions of a fitted model under `"<="` or `"<"` |
| `predict_averaged(model, X, method="exact")` | the exact average of the two operators (`"half"` for forests: half of the trees with each) |
| `shift_thresholds(model, operator)` | a copy whose own `predict` implements the operator |
| `mirror(model)` | a mirrored copy: `mirror(model).predict(-X)` gives the predictions under `"<"` |
| `Operator{DecisionTree,RandomForest}{Classifier,Regressor}` | drop-in scikit-learn estimators with a `mode` parameter |
| `threshold_hits(X, tree)`, `is_tie(values, threshold)` | which records reach a node of a tree whose threshold equals their value |
| `lattice_features(X)` | which features have values on a lattice |

The model-level functions accept fitted `DecisionTree*`, `RandomForest*`, `ExtraTrees*` and
`GradientBoosting*` models, and return class probabilities for classifiers and values for
regressors.

<details>
<summary><b>Exact averaging at almost no cost</b></summary>

<br>

```python
from sklearn.ensemble import RandomForestRegressor

forest = RandomForestRegressor(random_state=0).fit(X_train, y_train)
predict_averaged(forest, X_new)                  # exact average of the two operators
predict_averaged(forest, X_new, method="half")   # half of the trees with each operator
```

The paths of the two operators coincide until the first node whose threshold equals the
record's value. `predict_averaged` traverses every tree once and traverses again only the
records that reach such a node, typically a small fraction, so it costs barely more than a
single prediction.

</details>

<details>
<summary><b>Unmodified inference engines</b></summary>

<br>

```python
from conditioning_bias import shift_thresholds

leq = shift_thresholds(forest, "<=")   # scikit-learn's own predict now implements '<='
lt = shift_thresholds(forest, "<")     # ... and '<', ties up to rounding included
(leq.predict(X_new) + lt.predict(X_new)) / 2   # the exact average, with two engine calls
```

A threshold computed in double precision from single precision values can miss a lattice
value by a rounding error, so a record counts as at a threshold when it equals the threshold
rounded to single precision (`is_tie`); every function of the package uses this definition.

</details>

<details>
<summary><b>Drop-in estimators</b></summary>

<br>

```python
from conditioning_bias import OperatorRandomForestClassifier

model = OperatorRandomForestClassifier(mode="avg", random_state=0).fit(X_train, y_train)
model.predict_proba(X_new)
model.set_mode("<").predict(X_new)    # modes: "<=", "<", "avg", and "avg_half" for forests
```

`OperatorDecisionTreeClassifier`, `OperatorDecisionTreeRegressor`,
`OperatorRandomForestClassifier` and `OperatorRandomForestRegressor` subclass their
scikit-learn counterparts, so they work with `clone`, pipelines and grid search.

</details>

<details>
<summary><b>When the inference engine cannot be changed</b></summary>

<br>

`x < t` holds exactly when `-x <= -t` does not. Mirroring a model (swapping the children and
negating the threshold of every node) gives the other operator through an **unmodified**
engine, for example a deployment service or a no-code platform:

```python
from conditioning_bias import mirror

mirror(model).predict(-X_new)    # == predict_operator(model, X_new, "<")
```

If not even the fitted model is accessible, a model trained on `-X` gives the other operator:
exactly under deterministic tie-breaking, and in distribution when ties between equally good
splits are resolved at random, as in scikit-learn.

</details>

## 🎯 Which models are affected

The effect needs thresholds at mid-points that can coincide with feature values:

| Model | Thresholds | Affected |
|---|---|:---:|
| `DecisionTree*`, `RandomForest*` | mid-points of the values in a node | 🔴 yes |
| `GradientBoosting*` | mid-points of the values in a node | 🔴 yes |
| `HistGradientBoosting*` | mid-points of consecutive values of the whole training set | 🟡 only for values absent from the training data |
| `ExtraTrees*` | drawn at random | 🟢 no |

`lattice_features(X)` flags the features with values on a lattice: some observed value `v` has
observed values at both `v - r` and `v + r`, so a mid-point threshold can coincide with a value.

## 🔬 Reproducing the paper

Every table, figure and number of the paper is generated by the pipeline in
[`experiments/`](experiments); the paper contains no hand-typed statistic. The results of the
full run are included, so the paper's outputs can be regenerated in seconds:

```bash
conda create -n conditioning-bias python=3.11 && conda activate conditioning-bias
pip install -r requirements-lock.txt
pip install -e . --no-deps

cd experiments
make paper    # seconds:       every table, figure and number, from the included results
make smoke    # a few minutes: the whole pipeline on a tiny configuration, run twice and compared
make all      # a few hours:   the full study from scratch on 16 cores
```

```mermaid
flowchart LR
    D[("40 + 9 real datasets<br/>synthetic processes")] --> R["<b>run_*.py</b><br/>experiments E1–E11"]
    R --> RAW[("results/raw/<br/>every prediction")]
    RAW --> A["<b>analyze.py</b>"]
    A --> DER[("results/derived/<br/>every statistic")]
    DER --> T["<b>make_tables.py</b><br/><b>make_figures.py</b>"]
    T --> P[("results/paper/<br/>tables, figures, numbers.tex")]
```

> [!TIP]
> - [`experiments/README.md`](experiments/README.md): the experiments, what they compare, and
>   which command produces which table.
> - [`results/README.md`](results/README.md): what each result file holds.

## 📂 Repository layout

```
conditioning_bias/     the package
experiments/           the pipeline of the paper: run, analyze, tables, figures
results/
├── raw/               the output of every experiment, with run manifests
├── derived/           every statistic, as CSV
└── paper/             the tables, figures and numbers.tex of the paper
tests/                 tests of the package and of the pipeline
docs/                  the figures of this README
```

## 📝 Citation

If you use the package or the results, please cite:

```bibtex
@article{conditioning-bias,
    author = {G\'abor Tim\'ar and Gy\"orgy Kov\'acs},
    title  = {The Conditioning Bias of Tree Models Trained on Small Data, and Its Removal},
    year   = {2026},
    note   = {Under review}
}
```

## 📜 License

[MIT](LICENSE)
