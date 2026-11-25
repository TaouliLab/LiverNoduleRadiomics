"""Collection sheet -> lesion table, reference standard, study IDs and the development/test split.
Identifiers are written only to the experiment's private folder."""
from __future__ import annotations

import numpy as np
import pandas as pd

from livernoduleclf import SEQUENCES, clinical

from .common import Experiment, write_json

ANNOTATION_COLUMNS = {"in": "Annot-InPhase", "out": "Annot-OutPhase", "t2": "Annot-T2W", "diff_800": "Annot-DWI800",
                      "pre": "Annot-Pre", "aphe": "Annot-APHE", "pvp": "Annot-PVP", "tp": "Annot-TP", "hbp": "Annot-HBP"}
MALIGNANT_PATHOLOGY = {"hcc", "icc", "chcc-cc", "metastasis", "other"}
BENIGN_PATHOLOGY = {"non-neoplastic change", "hemangioma", "adenoma", "regenerative nodule", "dysplastic nodule",
                    "adenofibroma"}
UPGRADE = {"lr-5", "lr-m", "lr-tiv"}
DAYS_PER_MONTH = 30.4375
NUMERIC_COLUMNS = {"age": "Age", "weight": "Weight (kg)", "bmi": "BMI", "creatinine": "Serum Creatinine",
                   "sodium": "Serum Sodium", "alt": "ALT", "ast": "AST", "alp": "ALP", "albumin": "Albumin",
                   "prothrombin_time": "Prothrombin Time", "inr": "INR", "bilirubin": "Total Bilirubin",
                   "platelets": "Platelet #", "afp": "AFP"}


def _key(value) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def _text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower()


def _coded(series: pd.Series, mapping: dict) -> pd.Series:
    """Map lower-cased text to codes; anything not listed (blank, unknown) stays missing."""
    return _text(series).map(mapping).astype(float)


def reference_standard(pathology, followup) -> tuple[float, str]:
    """Malignant (1) / benign (0) and the basis of the label.

    Histopathology decides when available. Otherwise an upgrade to LR-5, LR-M or LR-TIV at any time during
    follow-up is malignant; a downgrade to LR-2, resolution, or a stable LR-3/LR-4 is benign.
    """
    pathology = "" if pd.isna(pathology) else str(pathology).strip().lower()
    followup = "" if pd.isna(followup) else str(followup).strip().lower()
    if pathology in MALIGNANT_PATHOLOGY:
        return 1.0, "pathology"
    if pathology in BENIGN_PATHOLOGY:
        return 0.0, "pathology"
    if pathology:
        return np.nan, "undetermined"
    if followup in UPGRADE:
        return 1.0, "upgrade"
    if followup == "lr-2":
        return 0.0, "downgraded"
    if followup == "not visible":
        return 0.0, "resolved"
    if followup in {"lr-3", "lr-4"}:
        return 0.0, "stable"
    return np.nan, "undetermined"


def _read_included(sheet) -> tuple[pd.DataFrame, pd.DataFrame]:
    book = pd.ExcelFile(sheet)
    lesions = book.parse("Interpretation_MY")
    exams = book.parse("LR3Data")
    lesions.columns = [c.strip() for c in lesions.columns]
    exams.columns = [" ".join(c.split()) for c in exams.columns]
    lesions = lesions[lesions["LI-RADS Final"].isin(["LR-3", "LR-4"]) & lesions["Segmented"].notna()].copy()
    for frame in (lesions, exams):
        frame["mrn"] = frame["MRN"].map(_key)
        frame["accession"] = frame["Accession"].map(_key)
    lesions["label"] = lesions["LesionID"].astype(int)
    return lesions.reset_index(drop=True), exams[exams["accession"].notna()]


def _exam_values(exams: pd.DataFrame, accessions: pd.Series, column: str) -> pd.Series:
    """Exam-level value for each lesion: the first non-empty entry among the exam's rows."""
    first = exams.dropna(subset=[column]).drop_duplicates("accession").set_index("accession")[column]
    return accessions.map(first)


def _predictors(lesions: pd.DataFrame, exams: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    acc = lesions["accession"]
    exam = lambda column: _exam_values(exams, acc, column)  # noqa: E731
    out = pd.DataFrame(index=lesions.index)
    issues = []

    for name, column in NUMERIC_COLUMNS.items():
        values = pd.to_numeric(exam(column), errors="coerce")
        low, high = clinical.BY_NAME[name].limits
        for index in values.index[(values < low) | (values > high)]:
            issues.append((index, "implausible clinical value", f"{column} outside {low}-{high}; used as recorded"))
        out[name] = values

    out["sex"] = _coded(exam("Gender (Male/Female)"), {"female": 0, "male": 1})
    alcohol = _text(exam("Alcohol Consumption (Amount*/Absent/Unknown)")).fillna("")
    out["alcohol"] = np.select([alcohol.str.contains("present"), alcohol.str.contains("quit"),
                                alcohol.str.contains("absent")], [2.0, 1.0, 0.0], default=np.nan)
    out["diabetes"] = _coded(exam("Diabetes ( Type 1, Type 2, Absent / Unknown)"), {"absent": 0, "type 1": 1, "type 2": 1})
    out["ethnicity"] = _coded(exam("Ethnicity (Hispanic / Non-Hispanic / Unknown)"), {"hispanic": 0, "non-hispanic": 1})
    out["race"] = _coded(exam("Race (White/Black/Asian/Other/Unknown)"), {"other": 0, "white": 1, "black": 2, "asian": 3})
    out["etiology"] = _coded(exam("Etiology (HBV/HCV/ALD/MASH/Other)"),
                             {"other": 0, "hbv": 1, "hcv": 2, "ald": 3, "mash": 4})
    out["ascites"] = _coded(exam("Ascites"), {"absent": 0, "slight": 1, "moderate to severe": 2})
    encephalopathy = _text(exam("Encephalopathy"))
    out["encephalopathy"] = encephalopathy.map({"absent": 0, "slight to moderate": 1, "moderate to severe": 2}).astype(float)
    out["history_of_hcc"] = pd.to_numeric(exam("History of HCC"), errors="coerce").where(lambda s: s.isin([0, 1]))

    # Semantic features. Following LI-RADS, a major feature the reader was unsure about counts as absent.
    present = {"present": 1, "absent": 0, "unclear": 0}
    out["lirads"] = _coded(lesions["LI-RADS Final"], {"lr-3": 0, "lr-4": 1})
    out["lesion_size"] = pd.to_numeric(lesions["Lesion Size (mm)"], errors="coerce")
    out["margin"] = _coded(lesions["Margin (Well-Defined/Irregular)"], {"well-defined": 0, "irregular": 1})
    out["aphe"] = _coded(lesions["APHE (Present/Absent)"], present)
    out["washout"] = _coded(lesions["Non-Peripheral Washout (Present/Absent)"], present)
    out["capsule"] = _coded(lesions["Enhancing Capsule (Present/Absent)"], present)
    out["restricted_diffusion"] = _coded(lesions["Restricted Diffusion (Present/Absent)"], {"present": 1, "absent": 0})
    out["t2_hyperintensity"] = _coded(lesions["T2W Signal Intensity (Hyper/Mild/Hypo/Iso)"],
                                      {"mild hyperintense": 1, "isointense": 0, "hypointense": 0, "marked hyperintense": 0})
    # Ancillary features were recorded only when present, so an empty cell means the feature was not seen.
    out["hbp_hypointensity"] = (_text(lesions["Ancillary Features Malignancy"]) == "hbp hypointensity").fillna(False).astype(float)

    out = clinical.derive(out, overwrite=True)
    # Child-Pugh: encephalopathy recorded as "Unknown" (not documented in the chart) is scored as absent.
    undocumented = out.assign(encephalopathy=out["encephalopathy"].where(encephalopathy != "unknown", 0.0))
    out["child_pugh"] = clinical.derive(undocumented, overwrite=True)["child_pugh"]
    return out[[v.name for v in clinical.VARIABLES]], issues


def _mask_status(lesions: pd.DataFrame) -> pd.DataFrame:
    """Per sequence: manual (lesion drawn), transfer (not visible; mask to be transferred), artifact, or missing."""
    out = pd.DataFrame(index=lesions.index)
    for seq, column in ANNOTATION_COLUMNS.items():
        flag = _text(lesions[column])
        out[f"mask_{seq}"] = flag.map({"yes": "manual", "artifact": "artifact", "missing": "missing"}).fillna("transfer")
    return out


def _outcomes(lesions: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    out = pd.DataFrame(index=lesions.index)
    issues = []
    exam_date = pd.to_datetime(lesions["Imaging Date"], errors="coerce")
    followup_date = pd.to_datetime(lesions["Follow Up Date"], errors="coerce")
    pathology_date = pd.to_datetime(lesions["Pathology Date"], errors="coerce")
    labels = [reference_standard(p, f) for p, f in zip(lesions["Pathology Result"], lesions["Follow Up Imaging LI-RADS"])]
    out["malignant"] = [label for label, _ in labels]
    out["basis"] = [basis for _, basis in labels]
    out["followup_category"] = lesions["Follow Up Imaging LI-RADS"].astype("string").str.strip()
    out["pathology"] = lesions["Pathology Result"].astype("string").str.strip()
    out["followup_months"] = (followup_date - exam_date).dt.days / DAYS_PER_MONTH
    out["pathology_months"] = (pathology_date - exam_date).dt.days / DAYS_PER_MONTH
    out["pathology_proven"] = out["basis"] == "pathology"
    out["resolved"] = out["basis"] == "resolved"
    out["upgrade_after_24mo"] = (out["basis"] == "upgrade") & (out["followup_months"] > 24)
    out["followup_ge_36mo"] = out["followup_months"] >= 36

    for index in out.index[out["malignant"].isna()]:
        issues.append((index, "outcome undetermined", "pathology/follow-up combination not covered by the reference standard"))
    for index in out.index[(out["basis"] == "stable") & (out["followup_months"] < 24)]:
        issues.append((index, "stable with under 24 months of follow-up",
                       f"{out.at[index, 'followup_months']:.1f} months; inclusion requires 24"))
    for index in out.index[followup_date < exam_date]:
        issues.append((index, "follow-up date precedes exam date", ""))
    return out, issues


def _assign_ids(lesions: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ids = pd.DataFrame(index=lesions.index)
    for column, prefix, target in (("mrn", "P", "patient_id"), ("accession", "E", "exam_id")):
        unique = np.array(sorted(lesions[column].unique()))
        codes = {value: f"{prefix}{number:03d}" for number, value in zip(rng.permutation(len(unique)) + 1, unique)}
        ids[target] = lesions[column].map(codes)
    ids["lesion_id"] = ids["exam_id"] + "-L" + lesions["label"].astype(str)
    return ids


def _inventory(exp: Experiment, lesions: pd.DataFrame, status: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Which images and masks exist for each lesion and sequence (file names only)."""
    rows, issues = [], []
    for index, accession in lesions["accession"].items():
        folder = exp.images / accession
        if not folder.is_dir():
            issues.append((index, "image folder missing", ""))
            continue
        for seq in SEQUENCES:
            image = (folder / f"{seq}.nrrd").is_file()
            lesion_mask = (folder / f"{seq}_Segmentation.seg.nrrd").is_file()
            liver = ("manual" if (folder / f"{seq}_LiverSegManual.seg.nrrd").is_file()
                     else "excluded" if (folder / f"{seq}_LiverSegExcluded.seg.nrrd").is_file() else "none")
            flag = status.at[index, f"mask_{seq}"]
            rows.append((index, seq, flag, image, lesion_mask, liver))
            if flag == "manual" and not lesion_mask:
                issues.append((index, "lesion flagged as drawn but mask file missing", seq))
            if flag in ("manual", "transfer") and not image:
                issues.append((index, "sequence image missing", seq))
            if image and liver == "none":
                issues.append((index, "no liver mask for sequence", seq))
    return pd.DataFrame(rows, columns=["row", "sequence", "status", "image", "lesion_mask", "liver_mask"]), issues


def _test_patients(exp: Experiment) -> set:
    """Record numbers of the patients of the test set: the `MRN` column of the sheet named by `test_patients`."""
    path = exp.config.get("test_patients")
    if not path:
        raise SystemExit("the config needs `test_patients`: the sheet that lists the patients of the test set")
    return set(pd.read_excel(path)["MRN"].map(_key))


def build(exp: Experiment) -> None:
    lesions, exams = _read_included(exp.config["sheet"])
    ids = _assign_ids(lesions, exp.seed)        # for every segmented LR-3/LR-4 lesion, so that IDs do not depend on exclusions
    # Examinations excluded at consensus review are marked in the examination sheet; their lesions are left out.
    marked = set(exams.loc[exams["Inclusion/Exclusion Reasons"].astype("string").str.strip() == "Include", "accession"])
    included = lesions["accession"].isin(marked)
    excluded = int((~included).sum())
    lesions, ids = lesions[included].reset_index(drop=True), ids[included.to_numpy()].reset_index(drop=True)
    predictors, issues = _predictors(lesions, exams)
    status = _mask_status(lesions)
    outcomes, outcome_issues = _outcomes(lesions)
    issues += outcome_issues

    exam_date = pd.to_datetime(lesions["Imaging Date"], errors="coerce")
    split = np.where(lesions["mrn"].isin(_test_patients(exp)), "test", "development")     # by patient

    other_date = pd.to_datetime(_exam_values(exams, lesions["accession"], "Imaging Date (MM/DD/YYYY)"), errors="coerce")
    for index in lesions.index[(other_date.dt.normalize() != exam_date.dt.normalize()) & other_date.notna()]:
        issues.append((index, "exam date differs between the two sheets", ""))

    inventory, inventory_issues = _inventory(exp, lesions, status)
    issues += inventory_issues

    # --- write ----------------------------------------------------------------------------------------
    table = pd.concat([ids, pd.DataFrame({"lesion_label": lesions["label"], "split": split,
                                          "exam_year": exam_date.dt.year,
                                          "lirads_report": lesions["LI-RADS MRI Report"].astype("string").str.strip(),
                                          "lirads_reader1": lesions["LI-RADS M.Y."].astype("string").str.strip(),
                                          "lirads_reader2": lesions["LI-RADS 2nd Evaluation"].astype("string").str.strip()}),
                       predictors, status], axis=1)
    table.to_parquet(exp.dir("cohort") / "lesions.parquet", index=False)
    pd.concat([ids, pd.DataFrame({"split": split}), outcomes], axis=1).to_parquet(exp.private("outcomes.parquet"), index=False)
    pd.concat([ids, lesions[["mrn", "accession", "label"]], pd.DataFrame({"exam_date": exam_date.dt.date})],
              axis=1).to_csv(exp.private("id_map.csv"), index=False)
    inventory.assign(lesion_id=inventory["row"].map(ids["lesion_id"])).drop(columns="row").to_parquet(
        exp.dir("cohort") / "inventory.parquet", index=False)
    review = pd.DataFrame(issues, columns=["row", "issue", "detail"])
    review = pd.concat([ids.loc[review["row"]].reset_index(drop=True),
                        lesions.loc[review["row"], ["accession", "label"]].reset_index(drop=True),
                        review[["issue", "detail"]]], axis=1).sort_values(["issue", "exam_id"])
    review.to_csv(exp.private("label_review.csv"), index=False)
    # Worklist for the independent second reader: test-set lesions and the sequences the first reader drew on.
    test = split == "test"
    drawn = status[test].apply(lambda row: " ".join(seq for seq in SEQUENCES if row[f"mask_{seq}"] == "manual"), axis=1)
    pd.concat([ids[test], lesions.loc[test, ["accession", "label", "Lesion Location (Liver Segment)", "Lesion Size (mm)"]],
               drawn.rename("sequences_to_segment")], axis=1).sort_values("exam_id").to_csv(
        exp.private("second_reader_worklist.csv"), index=False)

    # --- summary (aggregate counts only) ------------------------------------------------------------
    def counts(mask) -> dict:
        return {"lesions": int(mask.sum()), "patients": int(lesions.loc[mask, "mrn"].nunique()),
                "exams": int(lesions.loc[mask, "accession"].nunique()),
                "malignant": int(outcomes.loc[mask, "malignant"].sum()),
                "pathology_proven": int(outcomes.loc[mask, "pathology_proven"].sum()),
                "followup_ge_36mo": int(outcomes.loc[mask, "followup_ge_36mo"].sum()),
                "history_of_hcc": int(predictors.loc[mask, "history_of_hcc"].sum()),
                "lr4": int(predictors.loc[mask, "lirads"].sum())}

    everything = pd.Series(True, index=lesions.index)
    summary = {
        "all": counts(everything), "development": counts(pd.Series(split == "development", index=lesions.index)),
        "test": counts(pd.Series(split == "test", index=lesions.index)),
        "lesions_per_patient": lesions.groupby("mrn").size().value_counts().sort_index().to_dict(),
        "exams_per_patient": lesions.groupby("mrn")["accession"].nunique().value_counts().sort_index().to_dict(),
        "outcome_basis": outcomes.groupby(["basis", "malignant"], dropna=False).size().rename("n").reset_index().to_dict("records"),
        "upgrade_after_24mo": int(outcomes["upgrade_after_24mo"].sum()),
        "exam_year_range": [int(exam_date.dt.year.min()), int(exam_date.dt.year.max())],
        "mask_status": {seq: status[f"mask_{seq}"].value_counts().to_dict() for seq in SEQUENCES},
        "missing_predictors": predictors.isna().sum()[lambda s: s > 0].to_dict(),
        "review_items": review["issue"].value_counts().to_dict(),
        "lesions_of_examinations_not_marked_for_inclusion": excluded,
    }
    write_json(exp.dir("cohort") / "summary.json", summary)
    exp.log(f"cohort: {summary['all']['lesions']} lesions, {summary['all']['exams']} exams, {summary['all']['patients']} patients, "
            f"{summary['all']['malignant']} malignant | development {summary['development']['lesions']} "
            f"({summary['development']['malignant']} malignant) | test {summary['test']['lesions']} "
            f"({summary['test']['malignant']} malignant) | {len(review)} review items in private/label_review.csv")
