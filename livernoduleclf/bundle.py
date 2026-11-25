"""A released model ("bundle"): a folder with `manifest.json` and, for tree models, `model.json`
(XGBoost's own format, or the trees of a random forest as plain arrays).

The manifest names the model's inputs, preprocessing parameters, calibration and decision thresholds, so
the command line and the app need no model-specific code. Bundles hold parameters only: no pickled
objects and no patient data.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import SEQUENCES, clinical

FORMAT = 1
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
INPUT_KINDS = {"radiomic": "MRI radiomics", "clinical": "clinical variables", "semantic": "imaging findings"}
CLASSIFIERS = {"logistic": "Logistic regression", "forest": "Random forest", "xgboost": "XGBoost"}


@dataclass
class Prediction:
    probability: float
    base: float                       # model output for an average case, on `scale`
    contributions: dict               # feature -> SHAP contribution on `scale`; base + sum = the prediction
    values: dict                      # feature -> value given to the model (after imputation)
    imputed: list = field(default_factory=list)
    scale: str = "log-odds"           # "log-odds" (XGBoost, logistic regression) or "probability" (random forest)

    def to_probability(self, value: float) -> float:
        """A point on `scale` as a probability."""
        return value if self.scale == "probability" else 1.0 / (1.0 + math.exp(-value))

    @property
    def base_probability(self) -> float:
        return self.to_probability(self.base)


def available(models_dir: Path = MODELS_DIR) -> list[str]:
    return sorted(p.parent.name for p in Path(models_dir).glob("*/manifest.json"))


class Bundle:
    def __init__(self, folder):
        self.folder = Path(folder)
        if not (self.folder / "manifest.json").is_file():
            self.folder = MODELS_DIR / str(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        if self.manifest.get("format") != FORMAT:
            raise ValueError(f"unsupported bundle format {self.manifest.get('format')}")
        self.features = [f["name"] for f in self.manifest["features"]]
        self._booster = self._forest = None

    # --- what the model needs -------------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.manifest["name"]

    @property
    def title(self) -> str:
        return self.manifest.get("title", self.name)

    @property
    def inputs(self) -> dict:
        """Number of model inputs of each kind: radiomic features, clinical variables, imaging findings."""
        kinds = [f["kind"] for f in self.manifest["features"]]
        return {kind: kinds.count(kind) for kind in INPUT_KINDS if kind in kinds}

    @property
    def label(self) -> str:
        """What the model takes, in words: "MRI radiomics, clinical variables and imaging findings"."""
        names = [INPUT_KINDS[kind] for kind in self.inputs]
        text = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}" if names else self.title
        return text[0].upper() + text[1:]

    @property
    def classifier(self) -> str:
        return CLASSIFIERS.get(self.manifest.get("classifier", ""), "")

    @property
    def radiomic_features(self) -> dict:
        """sequence -> pyradiomics feature names needed from it."""
        needed = {}
        for f in self.manifest["features"]:
            if f["kind"] == "radiomic":
                needed.setdefault(f["sequence"], []).append(f["feature"])
        return needed

    @property
    def sequences(self) -> list[str]:
        """Sequences that must be provided, in acquisition order."""
        return [s for s in SEQUENCES if s in self.radiomic_features]

    @property
    def tabular_columns(self) -> list[str]:
        return [f["name"] for f in self.manifest["features"] if f["kind"] != "radiomic"]

    def form(self) -> list[dict]:
        """Fields to ask the user for. A derived score lists its inputs; either the score or the inputs may be given."""
        fields, seen = [], set()

        def add(variable: clinical.Variable, needed_for=""):
            if variable.name in seen:
                return
            seen.add(variable.name)
            fields.append({"name": variable.name, "label": variable.label, "group": variable.group,
                           "kind": variable.kind, "unit": variable.unit, "choices": list(variable.choices),
                           "limits": list(variable.limits), "derived_from": list(variable.derived_from),
                           "needed_for": needed_for})

        for column in self.tabular_columns:
            variable = clinical.BY_NAME[column.split("=")[0]]
            for part in variable.derived_from:
                add(clinical.BY_NAME[part], needed_for=variable.label)
            add(variable)
        return fields

    # --- prediction ---------------------------------------------------------------------------------------
    def assemble(self, tabular: dict | None = None, radiomics: dict | None = None) -> pd.Series:
        """Model input row from entered clinical/semantic values and per-sequence radiomic features."""
        tabular = dict(tabular or {})
        coded = {name: clinical.to_code(clinical.BY_NAME[name], value)
                 for name, value in tabular.items() if name in clinical.BY_NAME}
        table = clinical.derive(pd.DataFrame([coded]))
        row = clinical.encode(table, self.tabular_columns).iloc[0] if self.tabular_columns else pd.Series(dtype=float)
        for f in self.manifest["features"]:
            if f["kind"] == "radiomic":
                value = ((radiomics or {}).get(f["sequence"]) or {}).get(f["feature"], np.nan)
                row[f["name"]] = float(value) if value is not None else np.nan
        return row.reindex(self.features).astype(float)

    def predict(self, row: pd.Series) -> Prediction:
        x = row.reindex(self.features).to_numpy(dtype=float)[None, :]
        missing = np.isnan(x[0])
        x = impute(x, self.manifest.get("impute"))
        imputed = [name for name, was, now in zip(self.features, missing, np.isnan(x[0])) if was and not now]
        scale = self.manifest.get("scale")
        z = x
        if scale:                                       # values are clipped to the training range, then standardised
            low, high = scale.get("clip") or (-np.inf, np.inf)
            z = (np.clip(x, low, high) - np.array(scale["mean"])) / np.array(scale["std"])

        if self.manifest["classifier"] == "xgboost":
            import xgboost
            if self._booster is None:
                self._booster = xgboost.Booster()
                self._booster.load_model(str(self.folder / "model.json"))
            matrix = xgboost.DMatrix(z, feature_names=self.features, missing=np.nan)
            contributions = self._booster.predict(matrix, pred_contribs=True)[0]
            parts, base = contributions[:-1], float(contributions[-1])
        elif self.manifest["classifier"] == "logistic":
            coefficients = np.array(self.manifest["coefficients"])
            parts, base = coefficients * np.nan_to_num(z[0]), float(self.manifest["intercept"])
        elif self.manifest["classifier"] == "forest":
            if self._forest is None:
                self._forest = [Tree(**tree) for tree in json.loads((self.folder / "model.json").read_text())["trees"]]
            row = z[0].astype(np.float32)                   # scikit-learn compares single-precision values
            parts = np.mean([tree.contributions(row) for tree in self._forest], axis=0)
            base = float(np.mean([tree.expectation for tree in self._forest]))
            return Prediction(probability=base + float(parts.sum()), base=base, scale="probability",
                              contributions=dict(zip(self.features, map(float, parts))),
                              values=dict(zip(self.features, map(float, x[0]))), imputed=imputed)
        else:
            raise ValueError(f"unknown classifier {self.manifest['classifier']}")

        calibration = self.manifest.get("calibration") or {"slope": 1.0, "intercept": 0.0}
        parts = parts * calibration["slope"]
        base = calibration["intercept"] + calibration["slope"] * base
        logit = base + float(parts.sum())
        return Prediction(probability=1.0 / (1.0 + math.exp(-logit)), base=base,
                          contributions=dict(zip(self.features, map(float, parts))),
                          values=dict(zip(self.features, map(float, x[0]))), imputed=imputed)

    def risk_group(self, probability: float) -> str:
        thresholds = self.manifest.get("thresholds") or {}
        if "rule_out" in thresholds and probability < thresholds["rule_out"]:
            return "low"
        if "rule_in" in thresholds and probability >= thresholds["rule_in"]:
            return "high"
        return "intermediate"


@dataclass
class Tree:
    """One decision tree of a random forest: node arrays as scikit-learn stores them. `value` is the share of
    malignant training lesions in a node and `cover` its (weighted) number of training lesions."""
    left: list
    right: list
    feature: list
    threshold: list
    value: list
    cover: list

    @property
    def expectation(self) -> float:
        """Mean prediction over the training lesions."""
        leaves = [i for i, child in enumerate(self.left) if child < 0]
        return sum(self.value[i] * self.cover[i] for i in leaves) / self.cover[0]

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Exact SHAP values of this tree for one row (path-dependent TreeSHAP; Lundberg et al., Nat Mach Intell 2020).
        expectation + contributions.sum() is the tree's prediction for `x`."""
        phi = np.zeros(len(x))
        self._descend(x, phi, 0, [], 1.0, 1.0, -1)
        return phi

    def _descend(self, x, phi, node: int, path: list, zero: float, one: float, feature: int) -> None:
        # `path` holds, per feature split on so far: [feature, share of training lesions that follow this path,
        # 1 if x follows it else 0, weight of the feature subsets of each size]
        path = [list(entry) for entry in path] + [[feature, zero, one, 0.0 if path else 1.0]]
        depth = len(path) - 1
        for i in range(depth - 1, -1, -1):
            path[i + 1][3] += one * path[i][3] * (i + 1) / (depth + 1)
            path[i][3] = zero * path[i][3] * (depth - i) / (depth + 1)
        if self.left[node] < 0:                                             # leaf
            for i in range(1, depth + 1):
                phi[path[i][0]] += _unwound_sum(path, i) * (path[i][2] - path[i][1]) * self.value[node]
            return
        split = self.feature[node]
        hot, cold = ((self.left[node], self.right[node]) if x[split] <= self.threshold[node]
                     else (self.right[node], self.left[node]))
        incoming_zero = incoming_one = 1.0
        for i in range(1, depth + 1):                                       # the feature was split on higher up: undo it
            if path[i][0] == split:
                incoming_zero, incoming_one = path[i][1], path[i][2]
                path = _unwind(path, i)
                break
        self._descend(x, phi, hot, path, incoming_zero * self.cover[hot] / self.cover[node], incoming_one, split)
        self._descend(x, phi, cold, path, incoming_zero * self.cover[cold] / self.cover[node], 0.0, split)


def _unwind(path: list, index: int) -> list:
    depth = len(path) - 1
    zero, one = path[index][1], path[index][2]
    path = [list(entry) for entry in path]
    carry = path[depth][3]
    for i in range(depth - 1, -1, -1):
        if one != 0:
            kept = path[i][3]
            path[i][3] = carry * (depth + 1) / ((i + 1) * one)
            carry = kept - path[i][3] * zero * (depth - i) / (depth + 1)
        else:
            path[i][3] = path[i][3] * (depth + 1) / (zero * (depth - i))
    for i in range(index, depth):
        path[i][:3] = path[i + 1][:3]
    return path[:depth]


def _unwound_sum(path: list, index: int) -> float:
    depth = len(path) - 1
    zero, one = path[index][1], path[index][2]
    carry, total = path[depth][3], 0.0
    for i in range(depth - 1, -1, -1):
        if one != 0:
            part = carry * (depth + 1) / ((i + 1) * one)
            total += part
            carry = path[i][3] - part * zero * (depth - i) / (depth + 1)
        else:
            total += path[i][3] * (depth + 1) / (zero * (depth - i))
    return total


def forest_trees(model) -> list:
    """The trees of a fitted scikit-learn RandomForestClassifier (two classes) as plain lists for `model.json`."""
    trees = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        counts = tree.value[:, 0, :]
        trees.append({"left": tree.children_left.tolist(), "right": tree.children_right.tolist(),
                      "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
                      "value": (counts[:, 1] / counts.sum(axis=1)).tolist(), "cover": tree.weighted_n_node_samples.tolist()})
    return trees


def impute(x: np.ndarray, spec: dict | None) -> np.ndarray:
    """Apply stored imputation parameters. `spec` is None (model takes missing values as they are),
    {"method": "constant", "fill": [...]}, or {"method": "chained", "fill": [...], "steps": [...]}.

    The chained method replays a fitted iterative imputer: starting from `fill`, each step predicts one
    feature's originally missing entries from the other features with a linear model."""
    if not spec or spec.get("method") in (None, "none"):
        return x
    missing = np.isnan(x)
    out = np.where(missing, np.array(spec["fill"], dtype=float)[None, :], x)
    for step in spec.get("steps", []):
        rows = missing[:, step["feature"]]
        if rows.any():
            predicted = out[rows][:, step["predictors"]] @ np.array(step["coefficients"]) + step["intercept"]
            out[rows, step["feature"]] = np.clip(predicted, step.get("min", -np.inf), step.get("max", np.inf))
    return out


def write(folder, manifest: dict, model=None) -> Path:
    """Write a bundle. `model` is an xgboost.Booster, or the list from `forest_trees` for a random forest."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"format": FORMAT, **manifest}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if isinstance(model, list):
        (folder / "model.json").write_text(json.dumps({"trees": model}))
    elif model is not None:
        model.save_model(str(folder / "model.json"))
    return folder


def feature_entry(column: str) -> dict:
    """Manifest entry for a model column: `<sequence>_<pyradiomics name>` or a clinical/semantic column."""
    if column.split("=")[0] in clinical.BY_NAME:      # checked first: some variables share a prefix with a sequence
        return {"name": column, "kind": clinical.group_of(column)}
    for sequence in sorted(SEQUENCES, key=len, reverse=True):
        if column.startswith(sequence + "_"):
            return {"name": column, "kind": "radiomic", "sequence": sequence, "feature": column[len(sequence) + 1:]}
    raise ValueError(f"unrecognised model column: {column}")


def sources(columns) -> list[str]:
    """Sequences and variable groups that contribute at least one feature, in a fixed order."""
    entries = [feature_entry(c) for c in columns]
    used = {e.get("sequence", e["kind"]) for e in entries}
    return [s for s in list(SEQUENCES) + ["clinical", "semantic"] if s in used]


SHORT = {"in": "IP", "out": "OP", "t2": "T2W", "diff_800": "DWI", "pre": "Pre", "aphe": "AP", "pvp": "PVP",
         "tp": "TP", "hbp": "HBP", "clinical": "Clinical", "semantic": "Semantic"}


def model_title(columns) -> str:
    """Name a model by what its features actually come from, e.g. 'AP + TP radiomics + Clinical + Semantic'."""
    used = sources(columns)
    sequences = [SHORT[s] for s in used if s in SEQUENCES]
    parts = ([" + ".join(sequences) + " radiomics"] if sequences else []) + [SHORT[s] for s in used if s not in SEQUENCES]
    return " + ".join(parts)
