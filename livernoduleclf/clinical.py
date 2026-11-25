"""Clinical and semantic variable catalogue, derived scores, and encoding into model columns.

A value that was not provided stays missing (NaN) all the way to the model; it is never replaced by a
reference level here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Variable:
    name: str
    label: str
    group: str                      # "clinical" or "semantic"
    kind: str                       # "number", "binary" or "category"
    unit: str = ""
    choices: tuple = ()             # binary: (label for 0, label for 1); category: levels, first is the reference
    derived_from: tuple = ()        # inputs of a derived score (see DERIVATIONS)
    limits: tuple = field(default=(None, None))  # plausible range, used to warn on entry


def _v(*args, **kwargs):
    return Variable(*args, **kwargs)


VARIABLES = [
    # --- clinical ---
    _v("age", "Age", "clinical", "number", "years", limits=(18, 100)),
    _v("sex", "Sex", "clinical", "binary", choices=("Female", "Male")),
    _v("weight", "Weight", "clinical", "number", "kg", limits=(30, 250)),
    _v("bmi", "BMI", "clinical", "number", "kg/m2", limits=(12, 70)),
    _v("alcohol", "Alcohol use", "clinical", "category", choices=("Absent", "Quit", "Present")),
    _v("diabetes", "Diabetes", "clinical", "binary", choices=("Absent", "Present")),
    _v("ethnicity", "Ethnicity", "clinical", "binary", choices=("Hispanic", "Non-Hispanic")),
    _v("race", "Race", "clinical", "category", choices=("Other", "White", "Black", "Asian")),
    _v("etiology", "Liver disease etiology", "clinical", "category", choices=("Other", "HBV", "HCV", "ALD", "MASH")),
    _v("creatinine", "Serum creatinine", "clinical", "number", "mg/dL", limits=(0.2, 15)),
    _v("sodium", "Serum sodium", "clinical", "number", "mmol/L", limits=(110, 160)),
    _v("alt", "ALT", "clinical", "number", "U/L", limits=(1, 3000)),
    _v("ast", "AST", "clinical", "number", "U/L", limits=(1, 3000)),
    _v("alp", "ALP", "clinical", "number", "U/L", limits=(10, 3000)),
    _v("albumin", "Albumin", "clinical", "number", "g/dL", limits=(1, 6)),
    _v("prothrombin_time", "Prothrombin time", "clinical", "number", "s", limits=(8, 60)),
    _v("inr", "INR", "clinical", "number", "", limits=(0.7, 8)),
    _v("bilirubin", "Total bilirubin", "clinical", "number", "mg/dL", limits=(0.1, 40)),
    _v("platelets", "Platelet count", "clinical", "number", "10^9/L", limits=(5, 1000)),
    _v("afp", "AFP", "clinical", "number", "ng/mL", limits=(0, 100000)),
    _v("ascites", "Ascites", "clinical", "category", choices=("Absent", "Slight", "Moderate to Severe")),
    _v("encephalopathy", "Encephalopathy", "clinical", "category", choices=("Absent", "Slight to Moderate", "Moderate to Severe")),
    _v("history_of_hcc", "History of treated HCC", "clinical", "binary", choices=("No", "Yes")),
    _v("fib4", "FIB-4", "clinical", "number", derived_from=("age", "ast", "alt", "platelets")),
    _v("meld", "MELD 3.0", "clinical", "number",
       derived_from=("sex", "bilirubin", "sodium", "inr", "creatinine", "albumin")),
    _v("child_pugh", "Child-Pugh score", "clinical", "number",
       derived_from=("bilirubin", "albumin", "inr", "ascites", "encephalopathy")),
    # --- semantic (index MRI read) ---
    _v("lirads", "LI-RADS category", "semantic", "binary", choices=("LR-3", "LR-4")),
    _v("lesion_size", "Lesion size", "semantic", "number", "mm", limits=(5, 200)),
    _v("margin", "Margin", "semantic", "binary", choices=("Well-defined", "Irregular")),
    _v("aphe", "Arterial phase hyperenhancement", "semantic", "binary", choices=("Absent", "Present")),
    _v("washout", "Non-peripheral washout", "semantic", "binary", choices=("Absent", "Present")),
    _v("capsule", "Enhancing capsule", "semantic", "binary", choices=("Absent", "Present")),
    _v("restricted_diffusion", "Restricted diffusion", "semantic", "binary", choices=("Absent", "Present")),
    _v("t2_hyperintensity", "Mild-moderate T2 hyperintensity", "semantic", "binary", choices=("Absent", "Present")),
    _v("hbp_hypointensity", "Hepatobiliary phase hypointensity", "semantic", "binary", choices=("Absent", "Present")),
]
BY_NAME = {v.name: v for v in VARIABLES}


def _missing(*values) -> bool:
    return any(v is None or (isinstance(v, float) and math.isnan(v)) for v in values)


def fib4(age, ast, alt, platelets):
    """FIB-4 = age x AST / (platelets x sqrt(ALT))."""
    if _missing(age, ast, alt, platelets) or platelets <= 0 or alt <= 0:
        return np.nan
    return age * ast / (platelets * math.sqrt(alt))


def meld(sex, bilirubin, sodium, inr, creatinine, albumin):
    """MELD 3.0 (Kim et al., Gastroenterology 2021), unrounded, as computed in the study: creatinine has a lower
    bound of 1.0 mg/dL and no upper bound. `sex` is 0 for female, 1 for male."""
    if _missing(sex, bilirubin, sodium, inr, creatinine, albumin):
        return np.nan
    bili = max(1.0, bilirubin)
    inr = max(1.0, inr)
    crea = max(1.0, creatinine)
    na = min(137.0, max(125.0, sodium))
    alb = min(3.5, max(1.5, albumin))
    return (1.33 * (sex == 0) + 4.56 * math.log(bili) + 0.82 * (137 - na) - 0.24 * (137 - na) * math.log(bili)
            + 9.09 * math.log(inr) + 11.14 * math.log(crea) + 1.85 * (3.5 - alb)
            - 1.83 * (3.5 - alb) * math.log(crea) + 6)


def child_pugh(bilirubin, albumin, inr, ascites, encephalopathy):
    """Child-Pugh score; ascites and encephalopathy are level indices (0 = absent)."""
    if _missing(bilirubin, albumin, inr, ascites, encephalopathy):
        return np.nan
    return ((1 if bilirubin < 2 else 2 if bilirubin < 3 else 3)
            + (1 if albumin > 3.5 else 2 if albumin > 2.8 else 3)
            + (1 if inr < 1.7 else 2 if inr <= 2.3 else 3)
            + int(ascites) + 1 + int(encephalopathy) + 1)


DERIVATIONS = {"fib4": fib4, "meld": meld, "child_pugh": child_pugh}


def to_code(variable: Variable, value):
    """Turn an entered value (label, code or number) into its numeric code; unknown or empty gives NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or (isinstance(value, str) and not value.strip()):
        return np.nan
    if variable.kind == "number":
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan
    if isinstance(value, str):
        labels = [c.lower() for c in variable.choices]
        return float(labels.index(value.strip().lower())) if value.strip().lower() in labels else np.nan
    return float(value) if 0 <= float(value) < len(variable.choices) else np.nan


def derive(table: pd.DataFrame, overwrite: bool = False) -> pd.DataFrame:
    """Fill derived scores from their inputs. A score that was entered directly is kept unless `overwrite`."""
    table = table.copy()
    for name, function in DERIVATIONS.items():
        inputs = BY_NAME[name].derived_from
        if not set(inputs) <= set(table.columns):
            continue
        computed = table[list(inputs)].apply(lambda row: function(*row.tolist()), axis=1).astype(float)
        if name in table.columns and not overwrite:
            table[name] = pd.to_numeric(table[name], errors="coerce").fillna(computed)
        else:
            table[name] = computed
    return table


def model_columns(names=None) -> dict:
    """Model column -> (variable name, level index or None). Categories expand to one column per non-reference level."""
    columns = {}
    for variable in VARIABLES:
        if names is not None and variable.name not in names:
            continue
        if variable.kind == "category":
            for index, level in enumerate(variable.choices[1:], start=1):
                columns[f"{variable.name}={level}"] = (variable.name, index)
        else:
            columns[variable.name] = (variable.name, None)
    return columns


def encode(table: pd.DataFrame, columns=None) -> pd.DataFrame:
    """Coded variables (one column per variable) -> model columns. Missing categories stay missing in every level."""
    spec = model_columns()
    columns = list(spec) if columns is None else list(columns)
    out = pd.DataFrame(index=table.index)
    for column in columns:
        name, level = spec[column]
        values = pd.to_numeric(table[name], errors="coerce") if name in table.columns else pd.Series(np.nan, table.index)
        out[column] = values if level is None else (values == level).astype(float).where(values.notna())
    return out


def group_of(column: str) -> str:
    """'clinical' or 'semantic' for a model column."""
    return BY_NAME[column.split("=")[0]].group


def label_of(column: str) -> str:
    """Display label for a model column."""
    name, _, level = column.partition("=")
    return f"{BY_NAME[name].label}: {level}" if level else BY_NAME[name].label
