"""Model development: repeated nested cross-validation of every feature set and classifier on the development
set, the protocol freeze, the final models and their release bundles. Nothing here reads test-set outcomes."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from livernoduleclf import SEQUENCES
from livernoduleclf import bundle as bundles
from livernoduleclf import clinical

from . import extract
from .common import Experiment, limit_threads, use_gpu, write_json

FEATURE_SETS = Path(__file__).with_name("feature_sets.json")


def feature_sets() -> tuple[dict, dict]:
    """The feature list of every reported model, in this study's column names, in a fixed order
    (`feature_sets.json`). Returns (model -> features, model -> label in the tables).

    The lists come from the feature selection of the original analysis (`selection.py`) and are held fixed. Models
    whose lists are identical are kept once, with their labels joined. PyRadiomics `diagnostics_*` entries (image
    properties, not lesion features; one in each of the T2W and three HBP lists) are left out."""
    stored = json.loads(FEATURE_SETS.read_text())
    return stored["features"], stored["labels"]


# --- development data -----------------------------------------------------------------------------------------------
@dataclass
class Data:
    X: pd.DataFrame          # model columns of the development lesions; missing values left as they are
    y: np.ndarray
    groups: np.ndarray       # patient of each lesion
    blocks: dict             # "clinical", "semantic" and each sequence -> its columns


def predictors(exp: Experiment, columns=None) -> pd.DataFrame:
    """Clinical, semantic and radiomic model columns of every lesion (or only `columns`), indexed by lesion_id."""
    table = clinical.encode(exp.lesions().set_index("lesion_id")).join(extract.features(exp))
    return table if columns is None else table[list(columns)]


def development(exp: Experiment, columns=None, with_test: bool = False) -> Data:
    """Development-set predictors (all, or only `columns`) and outcomes. `with_test` appends the test lesions'
    predictors after the development rows, with outcome -1: their outcomes are not read, so the final models can
    score them."""
    outcomes = exp.outcomes("development").set_index("lesion_id")
    outcomes = outcomes[outcomes["malignant"].notna()]
    table = predictors(exp, columns)
    y, groups, rows = outcomes["malignant"].to_numpy(int), outcomes["patient_id"].to_numpy(), list(outcomes.index)
    if with_test:
        test = exp.lesions().query("split == 'test'").set_index("lesion_id")["patient_id"]
        y, groups, rows = np.r_[y, np.full(len(test), -1)], np.r_[groups, test.to_numpy()], rows + list(test.index)
    table = table.loc[rows]
    blocks = {}
    for column in table.columns:
        entry = bundles.feature_entry(column)
        blocks.setdefault(entry.get("sequence", entry["kind"]), []).append(column)
    return Data(table, y, groups, blocks)


def outer_folds(data: Data, repeats: int, seed: int):
    """(tag, training rows, validation rows): patient-grouped, outcome-stratified 5-fold, repeated."""
    from sklearn.model_selection import StratifiedGroupKFold

    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed + repeat)
        for fold, (train, test) in enumerate(splitter.split(data.X, data.y, data.groups)):
            yield f"r{repeat}f{fold}", train, test


def inner_folds(data: Data, train: np.ndarray, seed: int):
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for a, b in splitter.split(train, data.y[train], data.groups[train]):
        yield train[a], train[b]


# --- preprocessing and classifiers ------------------------------------------------------------------------------
CLASSIFIERS = ("logistic", "knn", "forest", "xgboost", "tabpfn")     # simplest first; ties go to the simpler one
TRIALS = {"logistic": 12, "knn": 12, "forest": 12, "xgboost": 25}    # tuning trials; TabPFN is used as it comes
EXPORTABLE = ("logistic", "forest", "xgboost")      # models that are parameters only; KNN and TabPFN hold training rows


class Imputer:
    """Missing-value handling fitted on training rows of one model's features: chained linear regressions among its
    clinical and semantic columns, medians for radiomic columns. Exportable as plain parameters."""

    def fit(self, X: pd.DataFrame, seed: int = 0):
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import BayesianRidge

        self.columns = list(X.columns)
        self.fill = X.median().fillna(0.0).to_numpy(float)
        self.tabular = [i for i, c in enumerate(self.columns) if bundles.feature_entry(c)["kind"] != "radiomic"]
        self.chain = None
        if len(self.tabular) >= 2 and X.iloc[:, self.tabular].isna().any().any():
            block = X.iloc[:, self.tabular]
            self.chain = IterativeImputer(BayesianRidge(), max_iter=10, initial_strategy="median", random_state=seed,
                                          min_value=block.min().to_numpy(), max_value=block.max().to_numpy(),
                                          skip_complete=False).fit(block.to_numpy(float))
        return self

    def __call__(self, X: pd.DataFrame) -> np.ndarray:
        return bundles.impute(X[self.columns].to_numpy(float), self.spec())

    def spec(self) -> dict:
        """Parameters in the form `livernoduleclf.bundle.impute` replays."""
        steps = []
        if self.chain is not None:
            lower, upper = self.chain._min_value, self.chain._max_value
            for triplet in self.chain.imputation_sequence_:
                steps.append({"feature": self.tabular[triplet.feat_idx],
                              "predictors": [self.tabular[i] for i in triplet.neighbor_feat_idx],
                              "coefficients": triplet.estimator.coef_.tolist(), "intercept": float(triplet.estimator.intercept_),
                              "min": float(lower[triplet.feat_idx]), "max": float(upper[triplet.feat_idx])})
        return {"method": "chained" if steps else "constant", "fill": self.fill.tolist(), "steps": steps}


def make_classifier(name: str, params: dict, seed: int):
    """An unfitted classifier with the tuned hyperparameters `params`."""
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**params, n_jobs=1, random_state=seed)
    if name == "forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, **params, n_jobs=1, random_state=seed)
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**params, max_iter=2000)
    if name == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(**params)
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(**params, random_state=seed)
    raise ValueError(name)


def impute(data: Data, features: list, train, test, seed: int = 0) -> tuple:
    """(training matrix, test matrix, imputer) with missing values filled by an imputer fitted on `train` rows."""
    imputer = Imputer().fit(data.X.iloc[train][features], seed)
    return imputer(data.X.iloc[train][features]), imputer(data.X.iloc[test][features]), imputer


def fit_predict(data: Data, features: list, train, test, classifier: str, params: dict | None = None, seed: int = 0,
                imputed: tuple | None = None):
    """Probabilities for `test` rows from a model fitted on `train` rows; preprocessing is fitted on `train` only.
    Returns (probabilities, fitted parts) where the parts allow the model to be exported. `imputed` is the result
    of `impute` for the same rows, when it has been computed already (it does not depend on the classifier)."""
    parts = {"features": features, "classifier": classifier}
    if classifier == "tabpfn":                                  # takes missing values as they are
        a, b = data.X.iloc[train][features].to_numpy(float), data.X.iloc[test][features].to_numpy(float)
    else:
        a, b, parts["imputer"] = imputed or impute(data, features, train, test, seed)
    if classifier in ("logistic", "knn"):
        low, high = np.percentile(a, [1, 99], axis=0)
        a, b = np.clip(a, low, high), np.clip(b, low, high)
        mean, std = a.mean(axis=0), a.std(axis=0)
        std[std == 0] = 1.0
        parts["scale"] = {"mean": mean.tolist(), "std": std.tolist(), "clip": [low.tolist(), high.tolist()]}
        a, b = (a - mean) / std, (b - mean) / std
    model = make_classifier(classifier, params or {}, seed).fit(pd.DataFrame(a, columns=features) if classifier == "xgboost" else a,
                                                                data.y[train])
    parts["model"] = model
    return model.predict_proba(pd.DataFrame(b, columns=features) if classifier == "xgboost" else b)[:, 1], parts


def predict(parts: dict, X: pd.DataFrame) -> np.ndarray:
    """Probabilities for the rows of `X` from the fitted parts that `fit_predict` returns."""
    features = parts["features"]
    x = parts["imputer"](X[features]) if "imputer" in parts else X[features].to_numpy(float)
    if "scale" in parts:
        scale = parts["scale"]
        x = (np.clip(x, *scale["clip"]) - np.array(scale["mean"])) / np.array(scale["std"])
    return parts["model"].predict_proba(pd.DataFrame(x, columns=features) if parts["classifier"] == "xgboost" else x)[:, 1]


# --- tuned nested cross-validation ------------------------------------------------------------------------------
def _search_space(classifier: str, trial) -> dict:
    if classifier == "xgboost":
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, 400, step=50), max_depth=trial.suggest_int("max_depth", 1, 4),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0), colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.1, 10.0, log=True))
    if classifier == "forest":
        return dict(max_depth=trial.suggest_int("max_depth", 2, 8), min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 15),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", 0.5]))
    if classifier == "logistic":
        return dict(C=trial.suggest_float("C", 1e-3, 10.0, log=True))
    if classifier == "knn":
        return dict(n_neighbors=trial.suggest_int("n_neighbors", 5, 45, step=2),
                    weights=trial.suggest_categorical("weights", ["uniform", "distance"]))
    raise ValueError(classifier)


def tune(data: Data, features: list, classifier: str, seed: int, folds: list, imputed: list) -> dict:
    """Hyperparameters with the best mean AUC over the inner `folds`; `imputed` holds `impute` of every fold."""
    import optuna
    from sklearn.metrics import roc_auc_score

    def objective(trial) -> float:
        params = _search_space(classifier, trial)
        return float(np.mean([roc_auc_score(data.y[b], fit_predict(data, features, a, b, classifier, params, seed, filled)[0])
                              for (a, b), filled in zip(folds, imputed)]))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=TRIALS[classifier])
    return study.best_params


def _tuned_predictions(data: Data, features: list, train, test, seed: int) -> dict:
    """Tuned classifier -> (hyperparameters, probabilities for `test`, fitted parts), all fitted on `train` rows.
    Imputation is fitted once per training fold and shared by the classifiers."""
    folds = list(inner_folds(data, train, seed))
    inner = [impute(data, features, a, b, seed) for a, b in folds]
    outer = impute(data, features, train, test, seed)
    out = {}
    for classifier in TRIALS:
        params = tune(data, features, classifier, seed, folds, inner)
        out[classifier] = (params, *fit_predict(data, features, train, test, classifier, params, seed, outer))
    return out


def _partition(data: Data, tag: str, train, test, sets: dict, seed: int) -> list:
    limit_threads(1)
    return [{"pool": pool, "classifier": classifier, "partition": tag, "params": json.dumps(params),
             "lesion_id": list(data.X.index[test]), "p": probability.tolist()}
            for pool, features in sets.items()
            for classifier, (params, probability, _) in _tuned_predictions(data, features, train, test, seed).items()]


def _save(rows: list, folder: Path) -> None:
    pd.DataFrame(rows).explode(["lesion_id", "p"]).astype({"p": float}).to_parquet(folder / "predictions.parquet", index=False)


def nested_cv(exp: Experiment, repeats: int = 5) -> None:
    """Nested cross-validation of every model and classifier with the fixed feature lists: 5 folds by patient,
    repeated. Imputation, scaling and tuning are fitted on the outer-training rows. The tuned classifiers run in
    worker processes; TabPFN runs afterwards in this process on the GPU, on the same partitions."""
    sets, _ = feature_sets()
    data = development(exp, columns=sorted({c for features in sets.values() for c in features}))
    partitions = list(outer_folds(data, repeats, exp.seed))
    exp.log(f"nested_cv: {len(data.y)} development lesions ({int(data.y.sum())} malignant), {len(sets)} models x "
            f"{len(CLASSIFIERS)} classifiers, {len(partitions)} outer partitions, {min(len(partitions), exp.workers)} processes")
    results = Parallel(n_jobs=min(len(partitions), exp.workers))(
        delayed(_partition)(data, tag, train, test, sets, exp.seed) for tag, train, test in partitions)
    rows = [row for part in results for row in part]
    folder = exp.dir("modeling", "nested_cv")
    _save(rows, folder)                                       # the tuned classifiers are safe before the GPU step starts
    try:
        exp.log(f"nested_cv: TabPFN on GPU {use_gpu()}")
        for tag, train, test in partitions:
            for pool, features in sets.items():
                probability, _ = fit_predict(data, features, train, test, "tabpfn", seed=exp.seed)
                rows.append({"pool": pool, "classifier": "tabpfn", "partition": tag, "params": "{}",
                             "lesion_id": list(data.X.index[test]), "p": probability.tolist()})
        _save(rows, folder)
    except Exception as error:                                # keep what is done
        exp.log(f"nested_cv: TabPFN step failed ({type(error).__name__}: {str(error)[:200]}); other classifiers are saved")
    summary = _summarise(exp, data)
    exp.log("nested_cv: done; summary in modeling/nested_cv/summary.csv\n"
            + summary.sort_values("auc", ascending=False).head(12)[["title", "pool", "classifier", "auc", "sd", "features"]].round(3).to_string(index=False))


def _summarise(exp: Experiment, data: Data) -> pd.DataFrame:
    """Per model and classifier: AUC of the out-of-fold predictions of each repeat, as mean and SD across repeats."""
    from sklearn.metrics import roc_auc_score

    folder = exp.root / "modeling" / "nested_cv"
    table = pd.read_parquet(folder / "predictions.parquet")
    table["y"] = table["lesion_id"].map(pd.Series(data.y, index=data.X.index))
    table["repeat"] = table["partition"].str.extract(r"r(\d+)f")[0]
    per_repeat = table.groupby(["pool", "classifier", "repeat"])[["y", "p"]].apply(
        lambda frame: roc_auc_score(frame["y"], frame["p"])).rename("auc").reset_index()
    summary = per_repeat.groupby(["pool", "classifier"])["auc"].agg(auc="mean", sd="std").reset_index()
    sets, labels = feature_sets()
    summary["features"] = summary["pool"].map(lambda pool: len(sets[pool]))
    summary["title"] = summary["pool"].map(lambda pool: bundles.model_title(sets[pool]))
    summary["sequences"] = summary["pool"].map(lambda pool: sum(s in SEQUENCES for s in bundles.sources(sets[pool])))
    summary["submitted_as"] = summary["pool"].map(labels)
    summary.to_csv(folder / "summary.csv", index=False)
    return summary


# --- primary model, protocol freeze, final models --------------------------------------------------------------------
TIE = 0.01      # nested-CV AUCs within this of the best count as tied


def primary_model(summary: pd.DataFrame) -> pd.Series:
    """The rule fixed before any result: highest nested-CV AUC over all models and classifiers; among those within
    `TIE` of it, the fewest contributing sequences, then the simplest classifier, then the higher AUC."""
    tied = summary[summary["auc"] >= summary["auc"].max() - TIE].copy()
    tied["simplicity"] = tied["classifier"].map(CLASSIFIERS.index)
    return tied.sort_values(["sequences", "simplicity", "auc"], ascending=[True, True, False]).iloc[0]


def radiomics_only(pool: str, sets: dict) -> str | None:
    """The reported radiomics-only model that goes with a combined model: the same name without its clinical and
    semantic part, else a model made of exactly its radiomic features."""
    radiomic = {c for c in sets[pool] if bundles.feature_entry(c)["kind"] == "radiomic"}
    if not radiomic or len(radiomic) == len(sets[pool]):
        return None
    stem = pool.removesuffix("_clinical_semantic").removesuffix("_clinical")
    if stem != pool and stem in sets:
        return stem
    return next((other for other, features in sets.items() if set(features) == radiomic), None)


def comparators(pool: str, sets: dict) -> list:
    """Models a model is compared with: clinical, semantic, both, and its own radiomic features alone."""
    return [c for c in ["clinical_only", "semantic", "clinical_semantic", radiomics_only(pool, sets)] if c and c != pool]


def freeze(exp: Experiment) -> None:
    """Fix the primary model and the test-set analysis from development results. Writing this file is what releases
    the test-set outcomes (`Experiment.outcomes`); it is written once."""
    path = exp.dir("modeling") / "protocol_frozen.json"
    if path.is_file():
        raise SystemExit(f"{path} exists: the protocol is already frozen")
    summary = pd.read_csv(exp.root / "modeling" / "nested_cv" / "summary.csv")
    primary, best = primary_model(summary), summary.loc[summary["auc"].idxmax()]
    sets, _ = feature_sets()
    describe = lambda row: {"model": row["pool"], "title": row["title"], "submitted_as": row["submitted_as"],  # noqa: E731
                            "classifier": row["classifier"], "nested_cv_auc": round(float(row["auc"]), 4)}
    protocol = {
        "frozen": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", "development_results": "modeling/nested_cv/summary.csv",
        "rule": f"Highest nested-CV AUC over all models and classifiers; within {TIE} of it, the fewest contributing "
                "sequences, then the simplest classifier (order: " + ", ".join(CLASSIFIERS) + ").",
        "highest": describe(best), "primary": describe(primary),
        "tied_with_highest": int((summary["auc"] >= summary["auc"].max() - TIE).sum()),
        "comparators": comparators(primary["pool"], sets) + ["LI-RADS category alone"],
        "test_set": "One evaluation. Every model is tuned and refitted once on the whole development set and scores "
                    "the test lesions once. Decision thresholds come from development out-of-fold predictions. "
                    "Confirmatory comparisons are the primary model against its comparators; the other models are "
                    "reported for completeness.",
    }
    write_json(path, protocol)
    exp.log(f"freeze: primary model {protocol['primary']}; highest {protocol['highest']}; written to {path}")


def _final_pool(data: Data, pool: str, features: list, train, test, seed: int):
    limit_threads(1)
    return pool, _tuned_predictions(data, features, train, test, seed)


def final(exp: Experiment) -> None:
    """Tune and refit every model on the whole development set and score the test lesions once. Reads no test-set
    outcome. Needs the frozen protocol; writes the release-format bundles (`export_bundles`)."""
    if not (exp.root / "modeling" / "protocol_frozen.json").is_file():
        raise SystemExit("freeze the protocol first (lnstudy freeze)")
    sets, _ = feature_sets()
    data = development(exp, columns=sorted({c for features in sets.values() for c in features}), with_test=True)
    train, test = np.flatnonzero(data.y >= 0), np.flatnonzero(data.y < 0)
    exp.log(f"final: {len(sets)} models x {len(CLASSIFIERS)} classifiers, fitted on {len(train)} development lesions, "
            f"scoring {len(test)} test lesions, {min(len(sets), exp.workers)} processes")
    results = dict(Parallel(n_jobs=min(len(sets), exp.workers))(
        delayed(_final_pool)(data, pool, features, train, test, exp.seed) for pool, features in sets.items()))
    rows = [{"pool": pool, "classifier": classifier, "params": json.dumps(params), "lesion_id": list(data.X.index[test]),
             "p": probability.tolist()} for pool, fitted in results.items() for classifier, (params, probability, _) in fitted.items()]
    folder = exp.dir("modeling", "final")
    _save(rows, folder)
    exp.log(f"final: TabPFN on GPU {use_gpu()}")
    for pool, features in sets.items():
        probability, _ = fit_predict(data, features, train, test, "tabpfn", seed=exp.seed)
        rows.append({"pool": pool, "classifier": "tabpfn", "params": "{}", "lesion_id": list(data.X.index[test]),
                     "p": probability.tolist()})
    _save(rows, folder)
    exp.log("final: done; test predictions in modeling/final/predictions.parquet")
    export_bundles(exp)


def refit(exp: Experiment, pool: str, classifier: str, tolerance: float = 1e-6):
    """One final model again, fitted on the development set with the hyperparameters `final` saved. Returns (fitted
    parts, data, development rows, test rows, test probabilities) and stops if the probabilities differ from the saved
    ones by more than `tolerance` (TabPFN on a GPU is not reproducible to the last digits). Reads no test-set outcome."""
    features = feature_sets()[0][pool]
    saved = pd.read_parquet(exp.root / "modeling" / "final" / "predictions.parquet")
    saved = saved[(saved["pool"] == pool) & (saved["classifier"] == classifier)].set_index("lesion_id")
    data = development(exp, columns=features, with_test=True)
    train, test = np.flatnonzero(data.y >= 0), np.flatnonzero(data.y < 0)
    params = json.loads(saved["params"].iloc[0])
    probability, parts = fit_predict(data, features, train, test, classifier, params, exp.seed)
    parts["params"] = params
    worst = float(np.abs(probability - saved["p"].reindex(data.X.index[test]).to_numpy()).max())
    if worst > tolerance:
        raise SystemExit(f"refit of {pool} ({classifier}) differs from the saved test predictions by {worst:.2g}")
    return parts, data, train, test, probability


def thresholds_from(y: np.ndarray, p: np.ndarray, rule_out_sensitivity=0.95, rule_in_specificity=0.90) -> dict:
    """Decision thresholds from out-of-fold predictions: Youden, a high-sensitivity rule-out, a high-specificity rule-in."""
    order = np.unique(p)
    sensitivity = np.array([(p[y == 1] >= t).mean() for t in order])
    specificity = np.array([(p[y == 0] < t).mean() for t in order])
    rule_out = order[sensitivity >= rule_out_sensitivity].max()
    rule_in = order[specificity >= rule_in_specificity].min()
    return {"rule_out": float(rule_out), "youden": float(order[np.argmax(sensitivity + specificity - 1)]),
            "rule_in": float(rule_in)}


def export_bundles(exp: Experiment) -> None:
    """Release-format bundles of the feature sets of the primary model and its comparators, one for each exportable
    classifier (a fitted TabPFN or k-nearest-neighbour model holds training rows and is not exported), with
    thresholds from the development out-of-fold predictions of the same model. No patient-level data is stored."""
    protocol = json.loads((exp.root / "modeling" / "protocol_frozen.json").read_text())
    sets, labels = feature_sets()
    oof = pd.read_parquet(exp.root / "modeling" / "nested_cv" / "predictions.parquet")
    oof = oof.groupby(["pool", "classifier", "lesion_id"])["p"].mean()
    primary = protocol["primary"]["model"]
    for pool in [primary] + comparators(primary, sets):
        for classifier in EXPORTABLE:
            parts, data, train, test, probability = refit(exp, pool, classifier)
            truth = pd.Series(data.y[train], index=data.X.index[train])
            scores = oof.loc[(pool, classifier)].reindex(truth.index)
            name, model = f"{pool}_{classifier}", parts["model"]
            manifest = {
                "name": name, "title": bundles.model_title(sets[pool]), "status": "candidate",
                "description": f"{labels[pool]} ({classifier}), fitted on the development set of the study.",
                "created": str(date.today()), "features": [bundles.feature_entry(c) for c in sets[pool]],
                "impute": parts["imputer"].spec(), "scale": parts.get("scale"), "calibration": {"slope": 1.0, "intercept": 0.0},
                "thresholds": thresholds_from(truth.to_numpy(), scores.to_numpy()),
                "training": {"lesions": int(len(train)), "malignant": int(data.y[train].sum())}, "classifier": classifier,
            }
            if classifier == "logistic":
                manifest.update(coefficients=model.coef_.ravel().tolist(), intercept=float(model.intercept_[0]))
            trees = model.get_booster() if classifier == "xgboost" else bundles.forest_trees(model) if classifier == "forest" else None
            check = bundles.Bundle(bundles.write(exp.dir("bundles") / name, manifest, trees))
            worst = max(abs(check.predict(data.X.iloc[row][sets[pool]]).probability - probability[i]) for i, row in enumerate(test[:25]))
            exp.log(f"bundles: {name} ({check.title}); bundle vs model probability, max difference {worst:.1e}")
