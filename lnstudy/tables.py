"""Descriptive and association tables of the manuscript: the cohort by set, associations with malignancy (lesions
clustered within patients), missing data, lesion visibility, scanners, agreement of the LI-RADS category with the
clinical report and of the semantic features between readers, and the radiomic features of the primary model.

Outcomes of both sets are read here for description only; nothing in this module feeds model development."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from livernoduleclf import SEQUENCES, clinical
from livernoduleclf import bundle as bundles

from . import modeling, stats
from .common import Experiment

SETS = ("all", "development", "test")
ETIOLOGY = ("HCV", "MASH", "ALD", "HBV", "Other")
RACE = ("White", "Asian", "Black", "Other")


def cohort(exp: Experiment) -> pd.DataFrame:
    """Every lesion with predictors, outcome fields and scanner, indexed by lesion_id."""
    outcomes = exp.outcomes("all", reason="descriptive: cohort tables").set_index("lesion_id")
    table = exp.lesions().set_index("lesion_id").join(outcomes.drop(columns=["patient_id", "exam_id", "split"]))
    scanners = scanner_of_exam(exp)
    if scanners is not None:
        table = table.join(scanners, on="exam_id")
    table["child_pugh_class"] = pd.cut(table["child_pugh"], [0, 6, 9, 15], labels=["A", "B", "C"]).astype("string")
    table["months_to_reference"] = np.where(table["basis"] == "pathology", table["pathology_months"], table["followup_months"])
    return table


def scanner_of_exam(exp: Experiment) -> pd.DataFrame | None:
    """exam_id -> manufacturer, model, field strength, from a DICOM header export with one row per exam (config
    `scanner_sheet`); None when it is not configured."""
    path = exp.config.get("scanner_sheet")
    if not path:
        return None
    from .cohort import _key

    sheet = pd.read_excel(path)
    ids = exp.id_map().drop_duplicates("exam_id").set_index("accession")["exam_id"]
    manufacturer = sheet["Manufacturer"].astype(str).str.upper().str.replace(" MEDICAL SYSTEMS", "").str.replace(" HEALTHINEERS", "")
    out = pd.DataFrame({"exam_id": sheet["Accession"].map(_key).map(ids), "manufacturer": manufacturer.str.title().str.replace("Ge", "GE"),
                        "scanner_model": sheet["MRI Model"].astype(str).str.upper().str.replace("MAGNETOM ", "").str.replace("_", " "),
                        "field_strength": sheet["MagneticFieldStrength"].astype(str).str.replace("T", " T")})
    return out.dropna(subset=["exam_id"]).drop_duplicates("exam_id").set_index("exam_id")


# --- formatting --------------------------------------------------------------------------------------------------
def _mean_sd(values, digits: int = 1) -> str:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return f"{values.mean():.{digits}f} ± {values.std():.{digits}f}" if len(values) else "–"


def _count(flag, total: int | None = None) -> str:
    """Count and percentage of a yes/no variable: of the recorded values, or of `total` when it is given."""
    flag = pd.Series(flag).dropna()
    total = len(flag) if total is None else total
    return f"{int(flag.sum())} ({100 * flag.sum() / total:.1f}%)" if total else "–"


def _p(value: float) -> str:
    if value is None or np.isnan(value):
        return ""
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _test_numeric(a, b) -> float:
    a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
    return float(scipy_stats.mannwhitneyu(a, b).pvalue) if len(a) and len(b) else np.nan


def _test_categories(values: pd.Series, group: pd.Series) -> float:
    """Chi-square test of a categorical variable across two groups; Fisher's exact test for a 2 x 2 table."""
    counts = pd.crosstab(values, group)
    if counts.shape[0] < 2 or counts.shape[1] < 2:
        return np.nan
    if counts.shape == (2, 2):
        return float(scipy_stats.fisher_exact(counts.to_numpy())[1])
    return float(scipy_stats.chi2_contingency(counts.to_numpy())[1])


# --- Table 1: cohort by set -----------------------------------------------------------------------------------------
def characteristics(table: pd.DataFrame) -> pd.DataFrame:
    """Patients (their first examination) and lesions, overall and by set, with a test of development against test.

    Percentages are of all patients or lesions of the set, as in Table 1 of the article, so a value that is not recorded
    counts in the denominator; a race or an etiology that is not recorded is counted as Other, so that the levels add up
    to the set. The tests use the recorded values."""
    patients = table.sort_values(["exam_year", "exam_id"]).drop_duplicates("patient_id")
    longest = table.groupby("patient_id")["followup_months"].max()
    patients = patients.assign(followup=patients["patient_id"].map(longest))
    rows = []

    def add(section, label, frame, value, kind):
        cells = {name: (frame if name == "all" else frame[frame["split"] == name]) for name in SETS}
        series = {name: value(part) for name, part in cells.items()} if value else {}
        if kind == "numeric":
            text = {name: _mean_sd(s) for name, s in series.items()}
            p = _test_numeric(series["development"], series["test"])
        elif kind == "binary":
            text = {name: _count(s, len(cells[name])) for name, s in series.items()}
            both = frame[frame["split"] != "all"]
            p = _test_categories(value(both), both["split"])
        else:                                                   # count only
            text, p = {name: str(len(part)) for name, part in cells.items()}, np.nan
        rows.append({"section": section, "variable": label, **text, "p": _p(p)})

    def levels(section, label, frame, column, names, coded, rest=None):
        both = frame.dropna(subset=[column])
        rows.append({"section": section, "variable": label, "all": "", "development": "", "test": "",
                     "p": _p(_test_categories(both[column], both["split"]))})
        if rest is not None:                                    # counted with the level `rest` when it is not recorded
            frame = frame.assign(**{column: frame[column].fillna(coded(rest))})
        for name in names:
            add(section, f"  {name}", frame, lambda part, n=name: (part[column].dropna() == coded(n)), "binary")
            rows[-1]["p"] = ""

    add("Patients", "Patients, n", patients, None, "count")
    add("Patients", "Age, years", patients, lambda t: t["age"], "numeric")
    add("Patients", "Male sex", patients, lambda t: t["sex"].dropna() == 1, "binary")
    add("Patients", "BMI, kg/m²", patients, lambda t: t["bmi"], "numeric")
    add("Patients", "Diabetes", patients, lambda t: t["diabetes"].dropna() == 1, "binary")
    add("Patients", "History of treated HCC (≥12 months)", patients, lambda t: t["history_of_hcc"].dropna() == 1, "binary")
    choices = lambda name: clinical.BY_NAME[name].choices  # noqa: E731
    levels("Patients", "Race", patients, "race", RACE, lambda n: choices("race").index(n), rest="Other")
    add("Patients", "Non-Hispanic ethnicity", patients, lambda t: t["ethnicity"].dropna() == 1, "binary")
    levels("Patients", "Etiology of liver disease", patients, "etiology", ETIOLOGY, lambda n: choices("etiology").index(n), rest="Other")
    add("Patients", "AFP, ng/mL", patients, lambda t: t["afp"], "numeric")
    add("Patients", "MELD 3.0", patients, lambda t: t["meld"], "numeric")
    add("Patients", "FIB-4", patients, lambda t: t["fib4"], "numeric")
    add("Patients", "Child-Pugh score", patients, lambda t: t["child_pugh"], "numeric")
    levels("Patients", "Child-Pugh class", patients, "child_pugh_class", ("A", "B", "C"), lambda n: n)
    if "field_strength" in patients:
        add("Patients", "3 T scanner (index examination)", patients, lambda t: t["field_strength"].dropna() == "3 T", "binary")
    add("Patients", "Imaging follow-up, months", patients, lambda t: t["followup"], "numeric")

    add("Lesions", "Lesions, n", table, None, "count")
    add("Lesions", "Malignant outcome", table, lambda t: t["malignant"] == 1, "binary")
    add("Lesions", "Reference standard by histopathology", table, lambda t: t["pathology_proven"].astype(bool), "binary")
    add("Lesions", "Lesion size, mm", table, lambda t: t["lesion_size"], "numeric")
    add("Lesions", "LI-RADS 4", table, lambda t: t["lirads"] == 1, "binary")
    for column, label in (("aphe", "APHE"), ("washout", "Non-peripheral washout"), ("capsule", "Enhancing capsule"),
                          ("hbp_hypointensity", "HBP hypointensity"), ("t2_hyperintensity", "Mild-moderate T2 hyperintensity"),
                          ("restricted_diffusion", "Restricted diffusion"), ("margin", "Irregular margin")):
        add("Lesions", label, table, lambda t, c=column: t[c].dropna() == 1, "binary")
    return pd.DataFrame(rows)


# --- Table 2: outcome categories ------------------------------------------------------------------------------------
PATHOLOGY_NAMES = {"Non-Neoplastic Change": "Non-neoplastic change", "Dysplastic Nodule": "Dysplastic nodule",
                   "Regenerative Nodule": "Regenerative nodule", "HCC": "HCC", "ICC": "Cholangiocarcinoma",
                   "cHCC-CC": "Combined HCC-cholangiocarcinoma", "Other": "Other malignancy"}


def outcome_categories(table: pd.DataFrame) -> pd.DataFrame:
    """Lesions per outcome category with the time from the index MRI to the follow-up or pathology that defined it."""
    category = pd.Series("", index=table.index)
    pathology = table["basis"] == "pathology"
    category[pathology] = table.loc[pathology, "pathology"].map(lambda v: PATHOLOGY_NAMES.get(v, v)) + " (pathology)"
    category[table["basis"] == "resolved"] = "Resolved"
    category[table["basis"] == "downgraded"] = "Downgraded to LR-2"
    stable = table["basis"] == "stable"
    category[stable] = "Stable " + table.loc[stable, "followup_category"]
    upgrade = table["basis"] == "upgrade"
    category[upgrade] = "Upgraded to " + table.loc[upgrade, "followup_category"]
    rows = []
    for outcome, name in ((0, "Benign"), (1, "Malignant")):
        part = table[table["malignant"] == outcome]
        groups = [(name, part)] + [(f"  {c}", g) for c, g in sorted(part.groupby(category), key=lambda item: -len(item[1]))]
        for label, lesions in groups:
            months = lesions["months_to_reference"].dropna()
            rows.append({"category": label, "lesions": len(lesions), "pct": round(100 * len(lesions) / len(table), 1),
                         "months_mean": round(months.mean(), 1), "months_sd": round(months.std(), 1) if len(months) > 1 else np.nan,
                         "development": int((lesions["split"] == "development").sum()), "test": int((lesions["split"] == "test").sum())})
    return pd.DataFrame(rows)


# --- Table 3 / S7: associations with malignancy ----------------------------------------------------------------------
def _candidates(table: pd.DataFrame) -> list:
    """(section, label, kind, column of a derived frame). Continuous variables enter per standard deviation."""
    data = pd.DataFrame(index=table.index)
    spec = []

    def binary(section, label, values, group=None):
        data[label] = values.astype(float)
        spec.append((section, label, "binary", group))

    def numeric(section, label, values):
        data[label] = pd.to_numeric(values, errors="coerce")
        spec.append((section, label, "numeric", None))

    numeric("Demographics", "Age, years", table["age"])
    binary("Demographics", AGE_GROUP, (table["age"] >= AGE_SPLIT).where(table["age"].notna()))
    binary("Demographics", "Male sex", table["sex"])
    numeric("Demographics", "BMI, kg/m²", table["bmi"])
    for name in RACE:
        binary("Demographics", f"Race: {name}", (table["race"] == clinical.BY_NAME["race"].choices.index(name)).where(table["race"].notna()), "race")
    binary("Demographics", "Hispanic ethnicity", (table["ethnicity"] == 0).where(table["ethnicity"].notna()))
    numeric("Semantic features", "Lesion size, mm", table["lesion_size"])
    for column, label in (("aphe", "APHE"), ("washout", "Non-peripheral washout"), ("capsule", "Enhancing capsule"),
                          ("hbp_hypointensity", "HBP hypointensity"), ("restricted_diffusion", "Restricted diffusion"),
                          ("t2_hyperintensity", "Mild-moderate T2 hyperintensity"), ("margin", "Irregular margin"),
                          ("lirads", "LI-RADS 4 (vs LI-RADS 3)")):
        binary("Semantic features", label, table[column])
    for name in ETIOLOGY:
        binary("Clinical and biochemical features", f"Etiology: {name}",
               (table["etiology"] == clinical.BY_NAME["etiology"].choices.index(name)).where(table["etiology"].notna()), "etiology")
    binary("Clinical and biochemical features", "History of treated HCC (≥12 months)", table["history_of_hcc"])
    binary("Clinical and biochemical features", "Diabetes", table["diabetes"])
    binary("Clinical and biochemical features", "Alcohol use (current or former)", (table["alcohol"] > 0).where(table["alcohol"].notna()))
    for name in ("B", "C"):
        binary("Clinical and biochemical features", f"Child-Pugh class {name} (vs A)",
               (table["child_pugh_class"] == name).where(table["child_pugh_class"].isin(["A", name])), "child_pugh_class")
    for column, label in (("afp", "AFP, ng/mL"), ("alp", "ALP, U/L"), ("alt", "ALT, U/L"), ("ast", "AST, U/L"),
                          ("albumin", "Albumin, g/dL"), ("bilirubin", "Total bilirubin, mg/dL"), ("creatinine", "Serum creatinine, mg/dL"),
                          ("sodium", "Serum sodium, mmol/L"), ("platelets", "Platelet count, 10⁹/L"),
                          ("prothrombin_time", "Prothrombin time, s"), ("inr", "INR"), ("fib4", "FIB-4"), ("meld", "MELD 3.0"),
                          ("child_pugh", "Child-Pugh score")):
        numeric("Clinical and biochemical features", label, table[column])
    return data, spec


AGE_SPLIT = 60                           # years; the split behind the age rows of Table 3 and Supplementary Table S8
AGE_GROUP = f"Age ≥ {AGE_SPLIT} years"
_LIVER_FUNCTION = ("Albumin, g/dL", "Total bilirubin, mg/dL", "INR", "Prothrombin time, s")
# A composite score, or a second coding of a variable -> the variables it is computed from or repeats. In an adjusted
# model it takes their place, so that it is never adjusted for its own components.
IN_PLACE_OF = {
    "LI-RADS 4 (vs LI-RADS 3)": ("APHE", "Non-peripheral washout", "Enhancing capsule", "HBP hypointensity", "Restricted diffusion",
                                 "Mild-moderate T2 hyperintensity", "Lesion size, mm"),
    "FIB-4": ("Age, years", AGE_GROUP, "AST, U/L", "ALT, U/L", "Platelet count, 10⁹/L"),
    "MELD 3.0": _LIVER_FUNCTION + ("Serum creatinine, mg/dL", "Serum sodium, mmol/L", "Male sex"),
    "Child-Pugh score": _LIVER_FUNCTION, "Child-Pugh class B (vs A)": _LIVER_FUNCTION, "Child-Pugh class C (vs A)": _LIVER_FUNCTION,
    "Age, years": (AGE_GROUP,), "INR": ("Prothrombin time, s",)}


def _plausible(table: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """The table without clinical values outside the plausible range of the collection form (entry errors), and
    without the scores derived from such a value; with the number of values removed."""
    clean, removed = table.copy(), pd.DataFrame(False, index=table.index, columns=[v.name for v in clinical.VARIABLES])
    for variable in clinical.VARIABLES:
        low, high = variable.limits
        if variable.kind == "number" and low is not None and not variable.derived_from:
            removed[variable.name] = (table[variable.name] < low) | (table[variable.name] > high)
    for variable in clinical.VARIABLES:
        if variable.derived_from:
            removed[variable.name] = removed[list(variable.derived_from)].any(axis=1)
    for name in removed.columns[removed.any()]:
        clean.loc[removed[name], name] = np.nan
    return clean, int(removed[[v.name for v in clinical.VARIABLES if not v.derived_from]].to_numpy().sum())


def associations(table: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Per variable: distribution by outcome, odds ratio from a univariable logistic GEE (intercept, patients as
    clusters, independence working correlation, robust standard errors), AUC with a patient-bootstrap interval, and an
    adjusted odds ratio.

    Every adjusted odds ratio comes from the same adjustment set: the variables with a univariable p below 0.05 that
    are neither a composite score nor a second coding (`IN_PLACE_OF`), etiology among them as one variable when one of
    its levels is. A variable of the set is read from the model of the set. Any other variable is added to it. A
    composite score or a second coding takes the place of the variables it is computed from, and the indicator of one
    etiology takes the place of etiology, so that its odds ratio is, as in the univariable column, against all other
    etiologies.

    Continuous variables are scaled to one standard deviation. Distributions and AUCs use the values as recorded; the
    regression models leave out the few values outside a plausible range, which would otherwise dominate them."""
    data, spec = _candidates(table)
    clean, removed = _plausible(table)
    scaled, _ = _candidates(clean)
    y, patients = table["malignant"].to_numpy(float), table["patient_id"].to_numpy()
    for _, label, kind, _ in spec:
        if kind == "numeric":
            scaled[label] = (scaled[label] - scaled[label].mean()) / scaled[label].std()
    frame = scaled.assign(malignant=y, patient=patients)
    rows = []
    for section, label, kind, _ in spec:
        values = data[label]
        benign, malignant = values[y == 0], values[y == 1]
        row = {"section": section, "variable": label,
               "benign": _mean_sd(benign, 2 if values.abs().max() < 20 else 1) if kind == "numeric" else _count(benign.dropna() == 1),
               "malignant": _mean_sd(malignant, 2 if values.abs().max() < 20 else 1) if kind == "numeric" else _count(malignant.dropna() == 1)}
        try:
            fit = stats.gee_logistic(frame, "malignant", [label], "patient").iloc[0]
            row.update(or_uni=fit["odds_ratio"], or_uni_low=fit["low"], or_uni_high=fit["high"], p_uni=fit["p"])
        except Exception:                                    # a level with too few lesions
            pass
        known = values.notna().to_numpy()
        direction = 1.0 if row.get("or_uni", 1.0) >= 1 else -1.0
        interval = stats.auc_ci(y[known], direction * values[known].to_numpy(), patients[known], n_boot)
        row.update(auc=interval["estimate"], auc_low=interval["low"], auc_high=interval["high"])
        rows.append(row)
    out = pd.DataFrame(rows).set_index("variable")

    significant = out.index[out["p_uni"] < 0.05]
    etiology = [f"Etiology: {name}" for name in ETIOLOGY[:-1]] if any(v.startswith("Etiology") for v in significant) else []
    adjustment = [v for v in significant if v not in IN_PLACE_OF and not v.startswith("Etiology")] + etiology
    whole = stats.gee_logistic(frame, "malignant", adjustment, "patient")
    replaced = {}
    for variable in out.index:
        if variable in adjustment and not variable.startswith("Etiology"):
            fit, result = whole, whole.loc[variable]
        else:
            leave = set(IN_PLACE_OF.get(variable, ())) | (set(etiology) if variable.startswith("Etiology") else set())
            fit = stats.gee_logistic(frame, "malignant", [v for v in adjustment if v not in leave] + [variable], "patient")
            result = fit.loc[variable]
            if variable in IN_PLACE_OF:
                replaced[variable] = [v for v in adjustment if v in leave]
        out.loc[variable, ["or_multi", "or_multi_low", "or_multi_high", "p_multi", "n_multi"]] = (
            result["odds_ratio"], result["low"], result["high"], result["p"], fit.attrs["n"])
    used = frame[adjustment + ["malignant"]].dropna()
    summary = {"variables": adjustment, "lesions": whole.attrs["n"], "malignant": int(used["malignant"].sum()),
               "largest_vif": round(stats.largest_vif(used[adjustment]), 2)}
    out = out.reset_index()[["section"] + [c for c in ["variable"] + list(out.columns) if c != "section"]]
    out.attrs.update(adjustment=summary, in_place_of=replaced, implausible_values_not_in_models=removed)
    return out


# --- supplementary descriptive tables ------------------------------------------------------------------------------
def missing_data(table: pd.DataFrame) -> pd.DataFrame:
    """Missing values per variable: patients, lesions, and lesions by outcome with Fisher's exact test."""
    names = [v.name for v in clinical.VARIABLES if v.name in table and table[v.name].isna().any()]
    by_outcome = stats.missingness_by_outcome(table[names], table["malignant"].to_numpy()).set_index("variable")
    patients = table.sort_values(["exam_year", "exam_id"]).drop_duplicates("patient_id")
    rows = []
    for name in names:
        row = by_outcome.loc[name]
        rows.append({"variable": clinical.BY_NAME[name].label, "patients_missing": int(patients[name].isna().sum()),
                     "patients_pct": round(100 * patients[name].isna().mean(), 1),
                     "lesions_missing": int(table[name].isna().sum()), "lesions_pct": round(100 * table[name].isna().mean(), 1),
                     "benign_missing": int(row["missing_benign"]), "benign_pct": round(row["pct_benign"], 1),
                     "malignant_missing": int(row["missing_malignant"]), "malignant_pct": round(row["pct_malignant"], 1), "p": row["p"]})
    return pd.DataFrame(rows).sort_values("lesions_missing", ascending=False)


def visibility(table: pd.DataFrame) -> pd.DataFrame:
    """Per sequence: lesions the reader drew, lesions whose mask was transferred, and sequences unusable for a lesion."""
    rows = []
    for sequence, label in SEQUENCES.items():
        status = table[f"mask_{sequence}"]
        row = {"sequence": label}
        for name in ("manual", "transfer", "artifact", "missing"):
            row[name], row[f"{name}_pct"] = int((status == name).sum()), round(100 * (status == name).mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def scanners(table: pd.DataFrame) -> pd.DataFrame:
    """Examinations by manufacturer, scanner model and field strength, overall and by set."""
    exams = table.drop_duplicates("exam_id")
    counts = exams.groupby(["manufacturer", "scanner_model", "field_strength", "split"]).size().unstack("split", fill_value=0)
    counts.insert(0, "all", counts.sum(axis=1))
    counts.insert(1, "pct", (100 * counts["all"] / len(exams)).round(1))
    return counts.sort_values("all", ascending=False).reset_index()


def category_agreement(table: pd.DataFrame) -> pd.DataFrame:
    """LI-RADS category of the clinical report against the study reader's independent read and against the final
    category used in the study, for lesions the report categorised as LR-3 or LR-4."""
    from sklearn.metrics import cohen_kappa_score

    reported = table[table["lirads_report"].isin(["LR-3", "LR-4"])]
    final = reported["lirads"].map({0: "LR-3", 1: "LR-4"})
    rows = []
    for name, other in (("study reader, independent read", reported["lirads_reader1"]), ("final study category", final)):
        same = reported["lirads_report"] == other
        both = other.isin(["LR-3", "LR-4"])
        rows.append({"compared_with_report": name, "lesions": len(reported), "same_category": int(same.sum()),
                     "agreement_pct": round(100 * same.mean(), 1),
                     "kappa_lr3_lr4": round(cohen_kappa_score(reported.loc[both, "lirads_report"], other[both]), 2),
                     "lesions_in_kappa": int(both.sum())})
    return pd.DataFrame(rows)


READER_FEATURES = (     # study column, name, column of the reader's sheet, entries that count as present
    ("lirads", "LI-RADS category (LR-4 or higher)", "LI-RADS", ("LR-4", "LR-5", "LR-M", "LR-TIV")),
    ("aphe", "APHE", "APHE (Present/Absent/NA-Artifact)", ("Present",)),
    ("washout", "PVP washout", "PVP (hypo/iso/hyper)", ("Hypointense",)),
    ("capsule", "Capsule", "Enhancing Capsule (Present/Absent)", ("Present",)),
    ("hbp_hypointensity", "HBP hypointensity", "HBP (hypo/iso/hyper)", ("Hypointense",)),
    ("restricted_diffusion", "Diffusion restriction", "Restricted Diffusion (Present/Absent/NA-Artifact)", ("Present",)),
    ("t2_hyperintensity", "T2 hyperintensity", "T2W Signal Intensity (Hyper/Mild to Moderate/Hypo/Iso)",
     ("Mild to Moderate Hyperintense",)),
    ("margin", "Irregular margin", "Margin (Well-Defined/Irregular)", ("Irregular",)),
)


def _icc_agreement(a, b) -> float:
    """ICC(2,1) of two raters."""
    return float(stats.icc_agreement(np.column_stack([a, b])))


def reader_agreement(exp: Experiment, table: pd.DataFrame, patients: int = 60, n_boot: int = stats.N_BOOT) -> pd.DataFrame | None:
    """Agreement of the semantic features between radiologists who read a subset of the cohort independently
    (`reader_sheets` in the config: reader -> collection sheet), and of each of them with the study's assessment.

    A random sample of `patients` patients is used, drawn first among patients with a single lesion in the cohort.
    Binary features: Cohen's kappa; lesion size: ICC(2,1). Intervals resample patients."""
    from sklearn.metrics import cohen_kappa_score

    sheets = exp.config.get("reader_sheets")
    if not sheets:
        return None
    ids = exp.id_map()[["accession", "label", "lesion_id"]]
    reads = {"Study": table[[column for column, *_ in READER_FEATURES] + ["lesion_size"]].astype(float)}
    for reader, path in sheets.items():
        sheet = pd.read_excel(path, sheet_name="Interpretation")
        sheet.columns = [" ".join(str(c).split()) for c in sheet.columns]
        key = lambda column: sheet[column].map(lambda v: str(v).strip().removesuffix(".0"))  # noqa: E731
        sheet = sheet.assign(accession=key("Accession"), label=key("LesionID")).merge(ids, on=["accession", "label"])
        coded = pd.DataFrame(index=sheet["lesion_id"])
        for column, _, source, present in READER_FEATURES:
            text = sheet[source].astype("string").str.strip()
            coded[column] = text.isin(present).astype(float).mask(text.isna() | text.str.startswith("NA")).to_numpy()
        coded["lesion_size"] = pd.to_numeric(sheet["Lesion Size (mm)"], errors="coerce").to_numpy()
        reads[reader] = coded
    read_by_all = sorted(set.intersection(*(set(frame.index) for frame in reads.values())))
    subset = table.loc[read_by_all]
    lesions_of = table.groupby("patient_id").size()
    rng = np.random.default_rng(exp.seed)
    order = [patient for single in (True, False)
             for patient in rng.permutation(sorted(set(subset["patient_id"][(subset["patient_id"].map(lesions_of) == 1) == single])))]
    chosen = subset.index[subset["patient_id"].isin(order[:patients])]
    groups = subset.loc[chosen, "patient_id"].to_numpy()
    pd.DataFrame({"lesion_id": chosen}).to_csv(exp.private("reader_agreement_subset.csv"), index=False)

    rows, names = [], list(reads)
    for first, second in [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]:
        for column, name, *_ in list(READER_FEATURES) + [("lesion_size", "Lesion size, mm")]:
            a, b = reads[first].loc[chosen, column].to_numpy(), reads[second].loc[chosen, column].to_numpy()
            rated = ~(np.isnan(a) | np.isnan(b))
            if column == "lesion_size":
                statistic, kind = (lambda rows_: _icc_agreement(a[rated][rows_], b[rated][rows_])), "ICC"
            else:
                statistic, kind = (lambda rows_: cohen_kappa_score(a[rated][rows_], b[rated][rows_], labels=[0, 1])), "kappa"
            result = stats.estimate(statistic, groups[rated], n_boot, exp.seed)
            rows.append({"readers": f"{second} vs {first}" if first == "Study" else f"{first} vs {second}", "feature": name,
                         "lesions": int(rated.sum()), "patients": len(set(groups[rated])), "statistic": kind,
                         "agreement_pct": np.nan if kind == "ICC" else round(100 * float((a[rated] == b[rated]).mean()), 1),
                         "present_first": np.nan if kind == "ICC" else int(a[rated].sum()),
                         "present_second": np.nan if kind == "ICC" else int(b[rated].sum()),
                         "value": result["estimate"], "low": result["low"], "high": result["high"]})
    return pd.DataFrame(rows)


def radiomic_features(exp: Experiment, table: pd.DataFrame, pool: str) -> pd.DataFrame:
    """The radiomic features of one model: distribution by outcome, Mann-Whitney test with Benjamini-Hochberg
    adjustment, and single-feature AUC."""
    from statsmodels.stats.multitest import multipletests

    names = [c for c in modeling.feature_sets()[0][pool] if bundles.feature_entry(c)["kind"] == "radiomic"]
    values = modeling.predictors(exp, columns=names).loc[table.index]
    y = table["malignant"].to_numpy(int)
    rows = []
    for name in names:
        entry = bundles.feature_entry(name)
        column = values[name]
        quartiles = lambda v: "{:.3g} [{:.3g}, {:.3g}]".format(*np.nanpercentile(v, [50, 25, 75]))  # noqa: E731
        known = column.notna().to_numpy()
        rows.append({"sequence": SEQUENCES[entry["sequence"]], "feature": entry["feature"], "benign": quartiles(column[y == 0]),
                     "malignant": quartiles(column[y == 1]),
                     "p": scipy_stats.mannwhitneyu(column[(y == 0) & known], column[(y == 1) & known]).pvalue,
                     "auc": stats.auc(y[known], column[known])})
    out = pd.DataFrame(rows)
    out.insert(5, "p_adjusted", multipletests(out["p"], method="fdr_bh")[1])
    return out


def run(exp: Experiment, primary: str) -> None:
    table = cohort(exp)
    folder = exp.dir("results", "tables")
    characteristics(table).to_csv(folder / "cohort_characteristics.csv", index=False)
    outcome_categories(table).to_csv(folder / "outcome_categories.csv", index=False)
    linked = associations(table)
    linked.to_csv(folder / "associations.csv", index=False)
    (folder / "associations_models.json").write_text(json.dumps({k: v for k, v in linked.attrs.items()}, indent=1))
    missing_data(table).to_csv(folder / "missing_data.csv", index=False)
    visibility(table).to_csv(folder / "lesion_visibility.csv", index=False)
    category_agreement(table).to_csv(folder / "lirads_category_agreement.csv", index=False)
    if "manufacturer" in table:
        scanners(table).to_csv(folder / "scanners.csv", index=False)
    readers = reader_agreement(exp, table)
    if readers is not None:
        readers.to_csv(folder / "semantic_reader_agreement.csv", index=False)
    radiomic_features(exp, table, primary).to_csv(folder / "primary_model_radiomic_features.csv", index=False)
    exp.log(f"tables: {table['patient_id'].nunique()} patients, {len(table)} lesions ({int(table['malignant'].sum())} malignant); "
            "cohort, outcome, association, missing-data, visibility, scanner and agreement tables in results/tables/")
