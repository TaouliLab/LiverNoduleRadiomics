"""Performance tables for the development set (nested-CV out-of-fold predictions, averaged over repeats) and the
test set, for every model and classifier, and the analyses of the primary model. Needs the frozen protocol:
this is the step that reads test-set outcomes. Intervals and comparisons resample patients."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from livernoduleclf import SEQUENCES
from livernoduleclf import bundle as bundles

from . import modeling, stats, tables
from .common import Experiment, limit_threads, use_gpu

LIRADS = "LI-RADS category alone"


@dataclass
class Scores:
    name: str                # "development" (out-of-fold) or "test"
    p: pd.DataFrame          # lesions x (model, classifier): predicted probability of malignancy
    y: np.ndarray
    patients: np.ndarray
    info: pd.DataFrame       # lesion descriptors used for subgroups, same row order


def load(exp: Experiment) -> tuple[dict, list]:
    """The frozen protocol and the scores of both sets."""
    protocol = json.loads((exp.root / "modeling" / "protocol_frozen.json").read_text())
    outcomes = exp.outcomes("all", reason="evaluation after the protocol freeze").set_index("lesion_id")
    outcomes = outcomes[outcomes["malignant"].notna()]
    info = exp.lesions().set_index("lesion_id").join(
        outcomes[["pathology_proven", "resolved", "upgrade_after_24mo", "followup_ge_36mo"]])
    scanners = tables.scanner_of_exam(exp)
    if scanners is not None:
        info = info.join(scanners, on="exam_id")
    oof = pd.read_parquet(exp.root / "modeling" / "nested_cv" / "predictions.parquet")
    oof = oof.groupby(["pool", "classifier", "lesion_id"])["p"].mean().unstack(["pool", "classifier"])
    test = pd.read_parquet(exp.root / "modeling" / "final" / "predictions.parquet")
    test = test.set_index(["pool", "classifier", "lesion_id"])["p"].unstack(["pool", "classifier"])
    sets = []
    for name, p in (("development", oof), ("test", test)):
        rows = outcomes.index[outcomes["split"] == name]
        if set(rows) != set(p.index):
            raise SystemExit(f"{name}: predictions and outcomes cover different lesions")
        sets.append(Scores(name, p.loc[rows], outcomes.loc[rows, "malignant"].to_numpy(int),
                           outcomes.loc[rows, "patient_id"].to_numpy(), info.loc[rows]))
    return protocol, sets


def _auc_row(scores: Scores, column) -> dict:
    limit_threads(1)
    return {"pool": column[0], "classifier": column[1], "set": scores.name,
            **stats.auc_ci(scores.y, scores.p[column].to_numpy(), scores.patients)}


def performance(exp: Experiment, sets: list) -> pd.DataFrame:
    """AUC with a patient-bootstrap interval for every model and classifier, development and test side by side."""
    rows = pd.DataFrame(Parallel(n_jobs=exp.workers)(delayed(_auc_row)(scores, column) for scores in sets for column in scores.p.columns))
    wide = rows.pivot(index=["pool", "classifier"], columns="set", values=["estimate", "low", "high"])
    wide.columns = [f"{name}_{'auc' if value == 'estimate' else value}" for value, name in wide.columns]
    lists, labels = modeling.feature_sets()
    wide = wide.reset_index()
    wide.insert(0, "name", wide["pool"].map(labels))
    wide.insert(1, "title", wide["pool"].map(lambda pool: bundles.model_title(lists[pool])))
    wide.insert(2, "features", wide["pool"].map(lambda pool: len(lists[pool])))
    wide = wide.assign(model_order=wide["pool"].map(list(lists).index), classifier_order=wide["classifier"].map(modeling.CLASSIFIERS.index))
    wide = wide.sort_values(["model_order", "classifier_order"])
    names = ["development", "test"]
    return wide[["name", "title", "pool", "features", "classifier"]
                + [f"{n}_{k}" for n in names for k in ("auc", "low", "high")]].reset_index(drop=True)


def _difference(scores: Scores, new, old, label: str) -> dict:
    limit_threads(1)
    reference = scores.info["lirads"].to_numpy(float) if old == LIRADS else scores.p[old].to_numpy()
    result = stats.auc_difference(scores.y, scores.p[new].to_numpy(), reference, scores.patients)
    return {"set": scores.name, "model": new[0], "classifier": new[1], "compared_with": old if old == LIRADS else old[0],
            "comparison": label, "auc_model": stats.auc(scores.y, scores.p[new]), "auc_comparator": stats.auc(scores.y, reference),
            "difference": result["estimate"], "low": result["low"], "high": result["high"], "p": result["p"]}


def comparisons(exp: Experiment, sets: list, focus: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(focus models against their comparators, every radiomics + clinical + semantic model against clinical +
    semantic with the same classifier): paired AUC differences with patient-bootstrap intervals and p-values."""
    lists, _ = modeling.feature_sets()
    jobs, added = [], []
    for label, (pool, classifier) in focus.items():
        for other in modeling.comparators(pool, lists):
            jobs += [delayed(_difference)(scores, (pool, classifier), (other, classifier), label) for scores in sets]
        jobs += [delayed(_difference)(scores, (pool, classifier), LIRADS, label) for scores in sets]
    for pool, features in lists.items():
        if {"clinical", "semantic"} <= set(bundles.sources(features)) and pool != "clinical_semantic":
            added += [delayed(_difference)(scores, (pool, classifier), ("clinical_semantic", classifier), "added to clinical + semantic")
                      for scores in sets for classifier in modeling.CLASSIFIERS if (pool, classifier) in scores.p.columns]
    results = Parallel(n_jobs=exp.workers)(jobs + added)
    return pd.DataFrame(results[:len(jobs)]), pd.DataFrame(results[len(jobs):])


def _subgroups(info: pd.DataFrame, y: np.ndarray, features: list) -> dict:
    """name -> (rows kept, outcome to use). The 24-month analysis relabels later upgrades as benign."""
    everything = np.ones(len(y), bool)
    used = [s for s in bundles.sources(features) if s in SEQUENCES]
    flag = lambda name: info[name].eq(True).to_numpy()  # noqa: E731
    groups = {
        "all lesions": (everything, y),
        "pathology-proven": (flag("pathology_proven"), y),
        "resolved lesions excluded": (~flag("resolved"), y),
        "history of treated HCC": (info["history_of_hcc"].to_numpy() == 1, y),
        "no history of HCC": (info["history_of_hcc"].to_numpy() == 0, y),
        "upgrades after 24 months counted as benign": (everything, np.where(flag("upgrade_after_24mo"), 0, y)),
        "follow-up of 36 months or more": (flag("followup_ge_36mo"), y),
        "LR-3": (info["lirads"].to_numpy() == 0, y),
        "LR-4": (info["lirads"].to_numpy() == 1, y),
    }
    groups["lesion of 10 mm or less"] = (info["lesion_size"].to_numpy() <= 10, y)
    groups["lesion larger than 10 mm"] = (info["lesion_size"].to_numpy() > 10, y)
    groups["index MRI before 2019"] = (info["exam_year"].to_numpy() < 2019, y)
    groups["index MRI in 2019 or later"] = (info["exam_year"].to_numpy() >= 2019, y)
    if "field_strength" in info:
        for strength in ("1.5 T", "3 T"):
            groups[f"{strength} scanner"] = (info["field_strength"].to_numpy() == strength, y)
        for maker in ("Siemens", "GE"):
            groups[f"{maker} scanner"] = (info["manufacturer"].to_numpy() == maker, y)
    if used:
        drawn = (info[[f"mask_{s}" for s in used]] == "manual").all(axis=1).to_numpy()
        groups["lesion drawn on every model sequence"] = (drawn, y)
        groups["mask transferred on at least one model sequence"] = (~drawn, y)
    return groups


def main_models(pool: str, lists: dict) -> list:
    """The model family reported in the main text: clinical, semantic, both, the radiomics of `pool`, radiomics with
    clinical variables, and `pool` itself."""
    radiomic = modeling.radiomics_only(pool, lists)
    family = ["clinical_only", "semantic", "clinical_semantic", radiomic, f"{radiomic}_clinical" if radiomic else None, pool]
    return list(dict.fromkeys(m for m in family if m in lists))


def pairwise(exp: Experiment, sets: list, column: tuple) -> pd.DataFrame:
    """Paired AUC differences between every two models of the main family, with the primary classifier."""
    lists, _ = modeling.feature_sets()
    family = main_models(column[0], lists)
    jobs = [delayed(_difference)(scores, (a, column[1]), (b, column[1]), "pairwise")
            for scores in sets for i, a in enumerate(family) for b in family[:i]]
    return pd.DataFrame(Parallel(n_jobs=exp.workers)(jobs))


def patient_level(scores: Scores, column: tuple, cutoffs: list) -> pd.DataFrame:
    """The focus model against clinical + semantic with patients as the unit: a patient is malignant when any
    lesion is, and takes the highest lesion probability."""
    y, new = stats.per_patient(scores.y, scores.p[column].to_numpy(), scores.patients)
    _, old = stats.per_patient(scores.y, scores.p[("clinical_semantic", column[1])].to_numpy(), scores.patients)
    each = np.arange(len(y))
    rows = [{"measure": "auc", **stats.auc_ci(y, new, each)}, {"measure": "auc_clinical_semantic", **stats.auc_ci(y, old, each)},
            {"measure": "auc_difference", **stats.auc_difference(y, new, old, each)}]
    table = pd.concat([pd.DataFrame(rows), stats.reclassification(y, new, old, each, cutoffs).rename_axis("measure").reset_index()])
    return table.assign(patients=len(y), malignant=int(y.sum()))


def focus_tables(sets: list, focus: dict) -> dict:
    """Subgroup AUCs, calibration, classification at thresholds, decision curves and reclassification for the
    focus models. Thresholds are taken from the development out-of-fold predictions and applied unchanged to the test set."""
    lists, _ = modeling.feature_sets()
    development = sets[0]
    out = {name: [] for name in ("subgroups", "calibration", "calibration_curve", "thresholds", "decision_curve", "reclassification",
                                 "patient_level")}
    for label, column in focus.items():
        tag = {"model": column[0], "classifier": column[1], "role": label}
        cutoffs = modeling.thresholds_from(development.y, development.p[column].to_numpy())
        for scores in sets:
            p, y, patients = scores.p[column].to_numpy(), scores.y, scores.patients
            where = {**tag, "set": scores.name}
            for name, (rows, outcome) in _subgroups(scores.info, y, lists[column[0]]).items():
                row = {**where, "subgroup": name, "lesions": int(rows.sum()), "malignant": int(outcome[rows].sum())}
                if min(row["malignant"], row["lesions"] - row["malignant"]) >= 5:     # too few of one class: no estimate
                    interval = stats.auc_ci(outcome[rows], p[rows], patients[rows])
                    row.update(auc=interval["estimate"], low=interval["low"], high=interval["high"])
                out["subgroups"].append(row)
            for measure, value in stats.calibration(y, p, patients).items():
                out["calibration"].append({**where, "measure": measure, **value})
            out["calibration_curve"].append(stats.calibration_curve(y, p, bins=8 if len(y) > 150 else 5).assign(**where))
            rules = [(f"model, {name} threshold", p, cutoff) for name, cutoff in cutoffs.items()]
            rules.append(("LI-RADS category (LR-4 positive)", scores.info["lirads"].to_numpy(float), 0.5))
            category = scores.info["lirads"].to_numpy()
            for subset, rows in (("all lesions", np.ones(len(y), bool)), ("LR-3", category == 0), ("LR-4", category == 1)):
                for name, score, cutoff in rules:
                    if subset != "all lesions" and name.startswith("LI-RADS"):      # constant within a category
                        continue
                    table = stats.classification(y[rows], score[rows], cutoff, patients[rows])
                    out["thresholds"].append(table.rename_axis("measure").reset_index().assign(
                        **where, subset=subset, lesions=int(rows.sum()), malignant=int(y[rows].sum()), rule=name, threshold=cutoff,
                        positive=int(np.sum(score[rows] >= cutoff)), positive_pct=100 * float(np.mean(score[rows] >= cutoff))))
            for pool in main_models(column[0], lists):
                curve = stats.decision_curve(y, scores.p[(pool, column[1])].to_numpy(), patients)
                out["decision_curve"].append(curve.assign(**where, curve=pool))
            if column[0] != "clinical_semantic":
                risk_groups = [cutoffs["rule_out"], cutoffs["rule_in"]]
                table = stats.reclassification(y, p, scores.p[("clinical_semantic", column[1])].to_numpy(), patients, risk_groups)
                out["reclassification"].append(table.rename_axis("measure").reset_index().assign(**where, compared_with="clinical_semantic"))
                out["patient_level"].append(patient_level(scores, column, risk_groups).assign(**where))
    return {name: pd.concat(parts, ignore_index=True) if parts and isinstance(parts[0], pd.DataFrame) else pd.DataFrame(parts)
            for name, parts in out.items()}


def _refit(exp: Experiment, column: tuple) -> tuple:
    """`modeling.refit` of a model; a TabPFN model takes a GPU first (once per process)."""
    if column[1] == "tabpfn" and not _refit.gpu:
        _refit.gpu = True
        exp.log(f"TabPFN of the final model on GPU {use_gpu()}")
    return modeling.refit(exp, *column, tolerance=0.02 if column[1] == "tabpfn" else 1e-6)


_refit.gpu = False


def _shap(parts: dict, classifier: str, X: pd.DataFrame, background: pd.DataFrame, seed: int) -> tuple[np.ndarray, float]:
    """(SHAP values of the rows of X, base value) on the model's scale: probability, or log-odds for XGBoost.
    Tree models: exact TreeSHAP. Other models: permutation SHAP against the background rows."""
    import shap

    features = parts["features"]
    if classifier in ("forest", "xgboost"):
        explainer = shap.TreeExplainer(parts["model"])
        values = explainer.shap_values(parts["imputer"](X), check_additivity=False)
        values = values[..., 1] if getattr(values, "ndim", 0) == 3 else values[1] if isinstance(values, list) else values
        return values, float(np.ravel(explainer.expected_value)[-1])

    predict = lambda rows: modeling.predict(parts, pd.DataFrame(rows, columns=features))  # noqa: E731
    explainer = shap.PermutationExplainer(predict, shap.maskers.Independent(background.to_numpy(float), max_samples=len(background)),
                                          seed=seed)
    result = explainer(X.to_numpy(float), silent=True)
    return result.values, float(np.mean(result.base_values))


def _background(data, train: np.ndarray, features: list, size: int, seed: int) -> pd.DataFrame:
    sample = np.random.default_rng(seed).choice(train, min(size, len(train)), replace=False)
    return data.X.iloc[sample][features].astype(float)


def explain(exp: Experiment, column: tuple, background: int = 100) -> pd.DataFrame:
    """SHAP values of the final primary model: one row per lesion and feature, with the value given to the model.
    Tree models: every lesion. Other models: the test lesions, with a random sample of development lesions as the
    background."""
    parts, data, train, test, _ = _refit(exp, column)
    features = parts["features"]
    rows = np.arange(len(data.y)) if column[1] in ("forest", "xgboost") else test
    X = data.X.iloc[rows][features].astype(float)
    values, base = _shap(parts, column[1], X, _background(data, train, features, background, exp.seed), exp.seed)
    given = pd.DataFrame(parts["imputer"](X) if "imputer" in parts else X.to_numpy(), index=X.index, columns=features)
    long = pd.DataFrame(values, index=X.index, columns=features).rename_axis("lesion_id").reset_index().melt(
        "lesion_id", var_name="feature", value_name="shap")
    long["value"] = given.rename_axis("lesion_id").reset_index().melt("lesion_id")["value"].to_numpy()
    long["set"] = long["lesion_id"].map(pd.Series(np.where(data.y >= 0, "development", "test"), index=data.X.index))
    long["base"] = base
    return long


def explain_lesion(exp: Experiment, column: tuple, lesion: str) -> bundles.Prediction:
    """Prediction and SHAP contributions for one lesion from a model that has not seen its patient: the final
    model for a test lesion; for a development lesion, the same model fitted without that patient. The background
    of a model that is not a tree model is every lesion the model was fitted on."""
    parts, data, train, _, _ = _refit(exp, column)
    features, row = parts["features"], data.X.index.get_loc(lesion)
    if data.y[row] >= 0:
        train = train[data.groups[train] != data.groups[row]]
        _, parts = modeling.fit_predict(data, features, train, np.array([row]), column[1], parts["params"], exp.seed)
    X = data.X.iloc[[row]][features].astype(float)
    values, base = _shap(parts, column[1], X, _background(data, train, features, len(train), exp.seed), exp.seed)
    given = (parts["imputer"](X) if "imputer" in parts else X.to_numpy())[0]
    scale = "log-odds" if column[1] == "xgboost" else "probability"
    total = base + float(values[0].sum())
    return bundles.Prediction(probability=total if scale == "probability" else 1 / (1 + np.exp(-total)), base=base, scale=scale,
                              contributions=dict(zip(features, map(float, values[0]))), values=dict(zip(features, map(float, given))),
                              imputed=[name for name in features if "imputer" in parts and pd.isna(X.iloc[0][name])])


def run(exp: Experiment) -> None:
    protocol, sets = load(exp)
    folder = exp.dir("results", "tables")
    focus = {"primary": (protocol["primary"]["model"], protocol["primary"]["classifier"])}

    table = performance(exp, sets)
    table.to_csv(folder / "model_performance.csv", index=False)
    against, added = comparisons(exp, sets, focus)
    against.to_csv(folder / "focus_model_comparisons.csv", index=False)
    added.to_csv(folder / "radiomics_added_to_clinical_semantic.csv", index=False)
    pairwise(exp, sets, focus["primary"]).to_csv(folder / "primary_model_pairwise.csv", index=False)
    for name, frame in focus_tables(sets, focus).items():
        frame.to_csv(folder / f"focus_model_{name}.csv", index=False)
    tables.run(exp, primary=focus["primary"][0])
    explain(exp, focus["primary"]).to_parquet(folder / "primary_model_shap.parquet", index=False)
    from . import figures
    figures.run(exp, sets, focus["primary"])

    lines = [f"report: {len(sets[0].y)} development lesions ({int(sets[0].y.sum())} malignant), "
             f"{len(sets[1].y)} test lesions ({int(sets[1].y.sum())} malignant); tables in results/tables/"]
    for label, (pool, classifier) in focus.items():
        row = table[(table["pool"] == pool) & (table["classifier"] == classifier)].iloc[0]
        lines.append(f"  {label}: {row['name']} ({classifier}) | development {row['development_auc']:.3f} "
                     f"({row['development_low']:.3f}-{row['development_high']:.3f}) | test {row['test_auc']:.3f} "
                     f"({row['test_low']:.3f}-{row['test_high']:.3f})")
    exp.log("\n".join(lines))
