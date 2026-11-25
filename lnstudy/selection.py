"""TabPFN-guided feature selection (Supplementary Methods, "Feature Selection").

The feature list of every reported model is packaged in `feature_sets.json`, and every other step uses those lists.
This step writes its lists under `modeling/selection/` of the experiment and leaves the packaged ones untouched. Every development lesion takes part in the selection, in four of the five folds, so the
cross-validated results of the models built on the lists, radiomics models in particular, are optimistic.

One model at a time (`select`). The development lesions are divided into five folds with the lesions of a patient in
one fold, and the steps below run independently on the training lesions of each fold (`select_in_fold`). TabPFN
takes missing values as they are; the single-feature AUCs and the filters use the column median of the training
lesions in their place.
  1. Columns with a variance of 0.01 or less, in their own units, are dropped.
  2. Of two columns with |Spearman correlation| of 0.95 or more, the one with the smaller |single-feature AUC - 0.5|
     is dropped.
  3. When more than 200 columns are left, the 200 with the largest |single-feature AUC - 0.5| stay.
  4. Candidates are ranked by |single-feature AUC - 0.5|. The number of features k is chosen with TabPFN: it is
     cross-validated (5 folds, the lesions of a patient in one fold) on the first k candidates, for every k from 3 to
     10 and about every third k up to 25, and the k with the highest mean AUC is taken.
  5. Sequential forward selection with TabPFN picks the k features among the candidates: scikit-learn's selector
     with its defaults (accuracy over five folds of lesions), which is what the interpretability module of
     tabpfn_extensions runs.
A feature is kept when it was selected in at least three of the five folds. A model that extends another one also
keeps that model's features: a model with clinical variables extends the radiomic model of the same sequences, and
the model with semantic features extends that one.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from livernoduleclf import SEQUENCES
from livernoduleclf import bundle as bundles

from .common import Experiment, use_gpu, write_json

FOLDS, VOTES = 5, 3       # a feature is kept when it is selected in VOTES of the FOLDS training sets
CANDIDATES = 200          # a larger pool of columns is reduced to this many candidates
MIN_VARIANCE = 0.01       # of the feature in its own units
REDUNDANT = 0.95          # |Spearman| from which one of two columns is dropped
FEWEST, MOST = 3, 25      # range of the number of features


def _models() -> dict:
    """model -> (label in the paper's tables, blocks of its pool, model it extends). A set with clinical variables
    extends the radiomic set, and the set with semantic features extends that one."""
    dynamic, every = ["pre", "aphe", "pvp", "tp"], list(SEQUENCES)
    radiomic = {      # model -> (label, sequences)
        "in": ("T1W In-phase Radiomics", ["in"]), "out": ("T1W Out-of-phase Radiomics", ["out"]),
        "t2": ("T2W Radiomics", ["t2"]), "diff_800": ("DWI b800 Radiomics", ["diff_800"]),
        "pre": ("T1W Pre-contrast (Pre) Radiomics", ["pre"]), "aphe": ("T1W Arterial (AP) Radiomics", ["aphe"]),
        "pvp": ("T1W Portal Venous (PVP) Radiomics", ["pvp"]), "tp": ("T1W Transitional (TP) Radiomics", ["tp"]),
        "hbp": ("T1W Hepatobiliary (HBP) Radiomics", ["hbp"]),
        "dynamic_wo_hbp": ("T1W Dynamic", dynamic), "dynamic": ("T1W Dynamic with HBP", dynamic + ["hbp"]),
        "radiomics_wo_hbp": ("All Sequences", every[:-1]), "radiomics": ("All Sequences with HBP", every)}
    extended = {"hbp": "HBP Radiomics", "aphe": "AP Radiomics", "tp": "TP Radiomics", "dynamic_wo_hbp": "T1W Dynamic",
                "dynamic": "T1W Dynamic with HBP", "radiomics_wo_hbp": "All Sequences", "radiomics": "All Sequences with HBP"}
    models = {"clinical_only": ("Clinical", ["clinical"], None), "semantic": ("Semantic", ["semantic"], None),
              "clinical_semantic": ("Clinical + Semantic", ["clinical", "semantic"], None),
              **{model: (label, sequences, None) for model, (label, sequences) in radiomic.items()}}
    for model, label in extended.items():
        sequences = radiomic[model][1]
        models[f"{model}_clinical"] = (f"{label} + Clinical", sequences + ["clinical"], model)
        models[f"{model}_clinical_semantic"] = (f"{label} + Clinical + Semantic", sequences + ["clinical", "semantic"],
                                                f"{model}_clinical")
    return models


MODELS = _models()


def single_feature_auc(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """AUC of each column on its own, with missing values at the column's median; 0.5 for a column without values."""
    from sklearn.metrics import roc_auc_score

    values = X.fillna(X.median()).to_numpy(float)
    return pd.Series([0.5 if np.isnan(column).any() else roc_auc_score(y, column) for column in values.T], index=X.columns)


def candidates(X: pd.DataFrame, y: np.ndarray) -> list:
    """Columns left after the variance and redundancy filters, strongest single-feature discriminator first, cut to
    the CANDIDATES strongest."""
    X = X.fillna(X.median())
    X = X.loc[:, X.var() > MIN_VARIANCE]
    strength = np.abs(single_feature_auc(X, y).to_numpy() - 0.5)
    ranks = X.rank().to_numpy(float)
    correlation = np.abs(np.corrcoef(ranks, rowvar=False)) if X.shape[1] > 1 else np.ones((1, 1))
    first, second = np.nonzero(np.triu(correlation >= REDUNDANT, k=1))
    order = np.lexsort((second, first, correlation[first, second]))[::-1]       # the most correlated pair first
    dropped = np.zeros(X.shape[1], bool)
    for i, j in zip(first[order], second[order]):
        if not (dropped[i] or dropped[j]):
            dropped[i if strength[i] < strength[j] else j] = True
    kept = np.flatnonzero(~dropped)
    return list(X.columns[kept[np.argsort(-strength[kept], kind="stable")][:CANDIDATES]])


def sizes(pool: int) -> list:
    """Numbers of features that are tried, up to 25 or the number of candidates: each one from 3 to 10, then about
    every third one."""
    most = min(MOST, pool)
    fewest = min(FEWEST, most)
    return sorted({*range(fewest, min(fewest + 8, most + 1)), *range(fewest, most + 1, max(1, (most - fewest) // 6)), most})


def select_in_fold(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> tuple[list, dict]:
    """Features selected on the training lesions of one fold, from the columns of the model's pool `X`."""
    from sklearn.feature_selection import SequentialFeatureSelector
    from sklearn.model_selection import GroupKFold, cross_val_score
    from tabpfn import TabPFNClassifier

    pool = candidates(X, y)
    tabpfn = TabPFNClassifier(n_estimators=4)
    folds = list(GroupKFold(5).split(X, y, groups))
    auc = {k: float(cross_val_score(tabpfn, X[pool[:k]], y, cv=folds, scoring="roc_auc", error_score="raise").mean())
           for k in sizes(len(pool))}
    size = max(auc, key=auc.get)                                # the smallest of equally good sizes
    chosen = pool
    if size < len(pool):
        selector = SequentialFeatureSelector(tabpfn, n_features_to_select=size, direction="forward")
        chosen = [c for c, keep in zip(pool, selector.fit(X[pool].to_numpy(float), y).get_support()) if keep]
    return chosen, {"candidates": len(pool), "size": size, "auc_by_size": {k: round(v, 4) for k, v in auc.items()}, "chosen": chosen}


def select(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, parent=(), in_fold=select_in_fold) -> tuple[list, dict]:
    """Features of one model from the columns of its pool `X`, and a record of how they were reached: the features
    selected in at least VOTES of FOLDS training sets, then those of the model it extends (`parent`). `groups` is the
    patient of each lesion."""
    from sklearn.model_selection import GroupKFold

    votes, folds = Counter(), []
    for train, _ in GroupKFold(FOLDS).split(X, y, groups):
        chosen, record = in_fold(X.iloc[train], y[train], groups[train])
        votes.update(chosen)
        folds.append(record)
    kept = [c for c in X.columns if votes[c] >= VOTES]
    carried = [c for c in parent if c not in kept]
    record = {"columns": X.shape[1], "folds": folds, "votes": {c: votes[c] for c in X.columns if votes[c]},
              "kept": kept, "carried_from_parent": carried}
    return kept + carried, record


def run(exp: Experiment) -> None:
    """Select the features of every model of the paper on the development set. Writes `feature_sets.json` (same
    layout as the packaged file) and `log.json` (how each list was reached) to `modeling/selection/`."""
    from . import modeling

    exp.log(f"select: TabPFN on GPU {use_gpu()}")
    data = modeling.development(exp)
    chosen, log = {}, {}
    for name, (_, blocks, parent) in MODELS.items():
        columns = [c for block in blocks for c in data.blocks[block]]
        chosen[name], log[name] = select(data.X[columns], data.y, data.groups, chosen.get(parent, []))
        exp.log(f"select: {name}: {log[name]['columns']} columns, sizes by fold {[fold['size'] for fold in log[name]['folds']]}, "
                f"{len(log[name]['kept'])} features in {VOTES} of {FOLDS} folds, {len(chosen[name])} features")
    features, labels = {}, {}
    for name, (label, _, _) in MODELS.items():                  # identical lists are kept once, with their labels joined
        ordered = sorted(chosen[name], key=lambda c: (bundles.feature_entry(c)["kind"] != "radiomic", c))
        same = next((other for other in features if features[other] == ordered), None)
        if same:
            labels[same] += f" = {label}"
        else:
            features[name], labels[name] = ordered, label
    folder = exp.dir("modeling", "selection")
    (folder / "feature_sets.json").write_text(json.dumps({"labels": labels, "features": features}, indent=1))
    write_json(folder / "log.json", log)
    exp.log(f"select: {len(features)} distinct feature lists for {len(MODELS)} models, written to {folder}")
