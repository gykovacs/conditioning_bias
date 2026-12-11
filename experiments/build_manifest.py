"""
Writes ``dataset_manifest.csv``. Kept to document how the pool was chosen; the experiments
read the manifest and never run this selection again.

Main pool (40 datasets), as in the paper: from the ``common-datasets`` catalogue, datasets
with at least one feature susceptible to the bias, one per phenotype, the 20 smallest by
records x attributes for each task. Two regression datasets (o-ring, diabetes) were replaced
during the revision by the next two in that order, concrete and boom_bikes: their held-out
portions of 3 and 5 records often have a constant target (r2 undefined, reported as 0 or 1 by
scikit-learn), which made depth selection unstable.

Large pool (scope check): datasets with at least 2000 records and at least one susceptible
feature, one per phenotype, from source families not in the main pool (so that no source
dataset is in both pools), the 5 with the most records for each task; the catalogue has only
4 such regression datasets. Names are taken from the loader functions, because the catalogue
mislabels load_page_blocks0 as 'new_thyroid2'.

Excluded pool (disclosure): the dataset excluded from the main pool by its selection rule
(iris0, perfectly separable; dermatology-6, also separable, is too large to have entered) or replaced during the study (o-ring
and diabetes, whose depth selection was unstable). They are evaluated like the main pool and
reported separately.
"""

import re

import numpy as np
import pandas as pd

import common_datasets.binary_classification as binclas
import common_datasets.regression as regr

from config import MANIFEST_PATH
from datasets import digest

N_MAIN, N_LARGE = 20, 5
SEPARABLE = ["iris0", "dermatology-6"]
EXCLUDED_REGR = ["o-ring", "diabetes"]
ADDED_REGR = ["concrete", "boom_bikes"]
DISPLAY = {"lymphography-normal-fibrosis": "lymphography",
           "stock_portfolio_performance": "stock-portfolio"}
# the catalogue attributes several UCI datasets to the KRNN paper that collected them
CITATION_OVERRIDE = {"concrete": "uci", "boom_bikes": "boombikes", "hepatitis": "uci",
                     "slump_test": "uci", "yacht_hydrodynamics": "uci", "cpu_performance": "uci",
                     "airfoil": "uci", "hypothyroid": "uci", "satimage": "uci",
                     "winequality_white": "uci"}


def _loader_name(row):
    return row["data_loader_function"].__name__[len("load_"):]


def _family(name):
    """The source family of a dataset: the leading word of its (loader) name."""
    return re.match("[a-z]+", name.lower()).group(0)


def _catalogue(module, loaders):
    summary = module.get_summary_pdf()
    summary = summary[summary["data_loader_function"].isin(loaders)].copy()
    summary["n_lattice"] = summary["grid"].apply(lambda g: int(np.sum(np.array(g))))
    summary["total"] = summary["n"] * summary["n_col"]
    return summary[summary["n_lattice"] > 0]


def _rows(summary, pool_name, task, loader_names=False):
    rows = []
    for _, row in summary.iterrows():
        if loader_names:
            row = row.copy()
            row["name"] = _loader_name(row)
        loader = row["data_loader_function"]
        data = loader()
        X, y = np.asarray(data["data"]), np.asarray(data["target"])
        assert X.shape == (row["n"], row["n_col"]), row["name"]
        rows.append({
            "pool": pool_name, "task": task, "name": row["name"],
            "display_name": DISPLAY.get(row["name"], row["name"]).replace("_", "-"),
            "loader_module": loader.__module__, "loader_name": loader.__name__,
            "n": int(row["n"]), "n_features": int(row["n_col"]),
            "n_lattice": int(row["n_lattice"]),
            "n_minority": int(row["n_minority"]) if task == "classification" else "",
            "citation_key": CITATION_OVERRIDE.get(row["name"], row["citation_key"]),
            "sha256_X": digest(X), "sha256_y": digest(y),
        })
    return rows


def main():
    rows = []

    # --- main pool, classification
    loaders = binclas.get_filtered_data_loaders(
        n_bounds=(1, 1000), n_minority_bounds=(5, 1000), n_from_phenotypes=1)
    cat = _catalogue(binclas, loaders)
    cat = cat[~cat["name"].isin(SEPARABLE)].sort_values(["total", "name"]).iloc[:N_MAIN]
    main_clas = cat["name"].tolist()
    rows += _rows(cat, "main", "classification")

    # --- main pool, regression
    loaders = regr.get_filtered_data_loaders(n_bounds=(1, 2000), n_from_phenotypes=1)
    cat = _catalogue(regr, loaders).sort_values(["total", "name"]).iloc[:N_MAIN]
    cat = cat[~cat["name"].isin(EXCLUDED_REGR)]
    loaders = regr.get_filtered_data_loaders(n_bounds=(1, 1_000_000), n_from_phenotypes=1)
    everything = _catalogue(regr, loaders)
    added = everything[everything["name"].isin(ADDED_REGR)].sort_values("n")
    cat = pd.concat([cat, added])
    main_regr = cat["name"].tolist()
    rows += _rows(cat, "main", "regression")

    # --- large pool: other source families only
    loaders = binclas.get_filtered_data_loaders(
        n_bounds=(2000, 1_000_000), n_minority_bounds=(20, 1_000_000), n_from_phenotypes=1)
    cat = _catalogue(binclas, loaders)
    families = {_family(n) for n in main_clas} | {_family(n) for n in SEPARABLE}
    cat = cat[[_family(_loader_name(r)) not in families for _, r in cat.iterrows()]]
    rows += _rows(cat.sort_values("n", ascending=False).iloc[:N_LARGE].sort_values("n"),
                  "large", "classification", loader_names=True)

    loaders = regr.get_filtered_data_loaders(n_bounds=(2000, 1_000_000), n_from_phenotypes=1)
    cat = _catalogue(regr, loaders)
    families = {_family(n) for n in main_regr} | {_family(n) for n in EXCLUDED_REGR}
    cat = cat[[_family(_loader_name(r)) not in families for _, r in cat.iterrows()]]
    rows += _rows(cat.sort_values("n", ascending=False).iloc[:N_LARGE].sort_values("n"),
                  "large", "regression", loader_names=True)

    # --- excluded datasets, for disclosure
    everything = _catalogue(binclas, binclas.get_filtered_data_loaders(
        n_bounds=(1, 1_000_000), n_minority_bounds=(1, 1_000_000)))
    # of the separable datasets only iris0 is small enough to have entered the pool
    rows += _rows(everything[everything["name"] == "iris0"], "excluded", "classification")
    everything = _catalogue(regr, regr.get_filtered_data_loaders(n_bounds=(1, 1_000_000)))
    rows += _rows(everything[everything["name"].isin(EXCLUDED_REGR)], "excluded", "regression")

    manifest = pd.DataFrame(rows)
    manifest.to_csv(MANIFEST_PATH, index=False)
    print(manifest[["pool", "task", "name", "n", "n_features", "n_lattice"]].to_string())


if __name__ == "__main__":
    main()
