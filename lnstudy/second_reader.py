"""Segmentations of a second reader: agreement of the masks, of the radiomic features and of the model output
between the two readers.

The second reader's masks are read from `second_reader_masks` in the config, one binary mask per lesion and sequence
(`<lesion_id>/<sequence>.nii.gz`), drawn on the sequences on which the first reader drew the lesion. On the other
sequences the second reader's mask is transferred from the sequence the study transferred from, with the stored
transformation, so that the two sets of features differ by the drawing only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from joblib import Parallel, delayed

from livernoduleclf import SEQUENCES, io, preprocess, radiomics
from livernoduleclf import bundle as bundles

from . import extract, modeling, stats
from .common import Experiment, limit_threads
from .register import _overlap, reference_grid

DRAWN, MOVED = "second_reader", "second_reader_transferred"
MIN_LESIONS = 15      # fewest lesions drawn by both readers on a sequence for its feature agreement to be reported
SUFFIX = "|second reader"


def _masks_dir(exp: Experiment) -> Path:
    folder = exp.config.get("second_reader_masks")
    if not folder or not Path(folder).is_dir():
        raise SystemExit("set `second_reader_masks` in the config to the folder of the second reader's masks")
    return Path(folder)


def _exam(rows: list, folder, reader_dir, transform_dir, transfers: dict):
    """The second reader's masks of one exam: features from each of them, and overlap with the first reader's mask
    where both drew the lesion. Returns (feature rows, overlap rows, issues)."""
    limit_threads(1)
    features, overlaps, issues = [], [], []
    note = lambda lesion, seq, issue, detail="": issues.append(  # noqa: E731
        {"lesion_id": lesion, "sequence": seq, "issue": issue, "detail": detail})
    for seq in SEQUENCES:
        wanted = [row for row in rows if row[f"mask_{seq}"] in ("manual", "transfer")]
        path = folder / f"{seq}.nrrd"
        if not wanted or not path.is_file():
            continue
        try:
            image = preprocess.n4(io.read_image(path))
        except Exception as error:
            note(rows[0]["lesion_id"], seq, "image could not be read or bias-corrected", type(error).__name__)
            continue
        for row in wanted:
            lesion, drawn = row["lesion_id"], reader_dir / row["lesion_id"] / f"{seq}.nii.gz"
            try:
                if drawn.is_file():
                    kind, mask = DRAWN, io.on_grid(io.read_mask(drawn), image)
                    first = folder / f"{seq}_Segmentation.seg.nrrd"
                    if row[f"mask_{seq}"] == "manual" and first.is_file():
                        other = io.on_grid(io.read_mask(first, int(row["lesion_label"])), image)
                        distance, dice = _overlap(mask, other)
                        overlaps.append({"lesion_id": lesion, "patient_id": row["patient_id"], "sequence": seq, "dice": dice,
                                         "centroid_mm": distance, "volume_ml_first": io.volume_ml(other),
                                         "volume_ml_second": io.volume_ml(mask)})
                else:       # not drawn by the second reader here: the reader's mask of the source sequence, moved as in the study
                    source, stage = transfers.get((lesion, seq), (None, None))
                    origin = reader_dir / lesion / f"{source}.nii.gz"
                    if source is None or not origin.is_file():
                        note(lesion, seq, "no second-reader mask to transfer", f"source {source}")
                        continue
                    transform = None if stage == "identity" else sitk.ReadTransform(
                        str(transform_dir / f"{lesion}_{source}_to_{seq}.{stage}.tfm"))
                    moved = io.on_grid(io.read_mask(origin), reference_grid(folder / f"{source}.nrrd"))
                    kind, mask = MOVED, io.resample_mask(moved, image, transform)
                voxels = int(io.array(mask).astype(bool).sum())
                if not voxels:
                    note(lesion, seq, f"empty mask ({kind})")
                    continue
                features.append({"lesion_id": lesion, "sequence": seq, "mask": kind, "voxels": voxels, **radiomics.extract(image, mask)})
            except Exception as error:      # unreadable mask or failed extraction: report it and go on
                note(lesion, seq, "mask or extraction failed", type(error).__name__)
    return features, overlaps, issues


def run(exp: Experiment) -> None:
    """Radiomics from the second reader's masks and their overlap with the first reader's, for every lesion with a
    folder under `second_reader_masks`. Writes `second_reader/radiomics.parquet`, `overlap.parquet`, `issues.csv`."""
    reader_dir = _masks_dir(exp)
    lesions = exp.lesions()
    lesions = lesions[lesions["lesion_id"].isin({path.name for path in reader_dir.iterdir() if path.is_dir()})]
    qc = pd.read_parquet(exp.root / "registration" / "qc.parquet")
    transfers = {(row.lesion_id, row.target): (row.source, row.stage) for row in qc[qc["chosen_source"]].itertuples()}
    folders = exp.id_map().drop_duplicates("exam_id").set_index("exam_id")["accession"]
    exams = [(exam_id, group.to_dict("records")) for exam_id, group in lesions.groupby("exam_id", sort=True)]
    exp.log(f"second-reader: {len(lesions)} lesions of {len(exams)} exams, {exp.workers} single-thread processes")
    results = Parallel(n_jobs=exp.workers, verbose=0)(
        delayed(_exam)(rows, exp.images / folders[exam_id], reader_dir, exp.root / "registration" / "transforms", transfers)
        for exam_id, rows in exams)
    folder = exp.dir("second_reader")
    table = pd.DataFrame([row for found, _, _ in results for row in found])
    table.to_parquet(folder / "radiomics.parquet", index=False)
    overlap = pd.DataFrame([row for _, found, _ in results for row in found])
    overlap.to_parquet(folder / "overlap.parquet", index=False)
    issues = pd.DataFrame([row for _, _, found in results for row in found], columns=["lesion_id", "sequence", "issue", "detail"])
    issues.to_csv(folder / "issues.csv", index=False)
    exp.log(f"second-reader: {len(table)} feature rows ({table['mask'].value_counts().to_dict()}), {len(overlap)} masks drawn by "
            f"both readers (median Dice {overlap['dice'].median():.2f}), {len(issues)} issues in second_reader/issues.csv")


def features(exp: Experiment) -> pd.DataFrame:
    """Radiomics from the second reader's masks as one row per lesion with columns `<sequence>_<feature>`: from the
    drawn mask where the reader drew the lesion, from the reader's transferred mask elsewhere."""
    table = pd.read_parquet(exp.root / "second_reader" / "radiomics.parquet")
    return extract.wide(table.sort_values("mask").drop_duplicates(["lesion_id", "sequence"], keep="first"))     # drawn first


# --- report ------------------------------------------------------------------------------------------------------
def overlap_table(overlap: pd.DataFrame) -> pd.DataFrame:
    """Overlap of the two readers' masks by sequence: Dice, distance between mask centres, volumes."""
    rows = []
    for sequence, part in [("all", overlap)] + [(s, overlap[overlap["sequence"] == s]) for s in SEQUENCES if (overlap["sequence"] == s).any()]:
        dice = part["dice"]
        rows.append({"sequence": sequence, "masks": len(part), "lesions": part["lesion_id"].nunique(),
                     "dice_median": dice.median(), "dice_q1": dice.quantile(0.25), "dice_q3": dice.quantile(0.75),
                     "dice_mean": dice.mean(), "dice_ge_0.70_pct": 100 * (dice >= 0.70).mean(),
                     "centroid_mm_median": part["centroid_mm"].median(), "centroid_mm_q3": part["centroid_mm"].quantile(0.75),
                     "volume_ml_first_median": part["volume_ml_first"].median(), "volume_ml_second_median": part["volume_ml_second"].median(),
                     "volume_icc": float(stats.icc_agreement(part[["volume_ml_first", "volume_ml_second"]].to_numpy()))})
    return pd.DataFrame(rows)


def feature_agreement(first: pd.DataFrame, second: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ICC(2,1) of every feature between the two readers' drawn masks, by sequence. `first` and `second` are feature
    rows (one per lesion and sequence). Returns (summary by sequence and image type, one row per feature)."""
    names = [c for c in second.columns if c not in extract.KEYS + ["voxels"]]
    per_feature = pd.DataFrame({"feature": names, "image_type": [name.rsplit("_", 2)[0].split("-")[0] for name in names],
                                "feature_class": [name.rsplit("_", 2)[1] for name in names]})
    rows = []
    for sequence in SEQUENCES:
        a = first[first["sequence"] == sequence].set_index("lesion_id")
        b = second[second["sequence"] == sequence].set_index("lesion_id")
        ids = sorted(set(a.index) & set(b.index))
        if len(ids) < MIN_LESIONS:
            continue
        values = stats.icc_agreement(np.stack([a.loc[ids, names].to_numpy(float), b.loc[ids, names].to_numpy(float)], axis=1))
        per_feature[sequence] = values
        for image_type, index in [("all", np.arange(len(names)))] + [(t, g.index.to_numpy()) for t, g in per_feature.groupby("image_type")]:
            selected = values[index]
            rows.append({"sequence": sequence, "image_type": image_type, "lesions": len(ids), "features": len(index),
                         "median_icc": np.nanmedian(selected), "icc_ge_0.75_pct": 100 * np.nanmean(selected >= 0.75),
                         "icc_ge_0.90_pct": 100 * np.nanmean(selected >= 0.90)})
    return pd.DataFrame(rows), per_feature


def model_agreement(exp: Experiment, pool: str, classifier: str, second: pd.DataFrame, outcomes: pd.DataFrame, refit) -> tuple:
    """One final model scored on the same lesions with the radiomic features of each reader. Returns (measures, one
    row per lesion). `second` holds the second reader's features, `refit` returns the fitted model (`report._refit`)."""
    from sklearn.metrics import cohen_kappa_score

    parts, data, train, test, _ = refit(exp, (pool, classifier))
    names = parts["features"]
    lesions = [lesion for lesion in data.X.index[test] if lesion in second.index]
    X = data.X.loc[lesions, names]
    radiomic = [c for c in names if bundles.feature_entry(c)["kind"] == "radiomic"]
    other = X.copy()
    other[radiomic] = second.loc[lesions, radiomic].to_numpy(float)
    p = modeling.predict(parts, pd.concat([X, other.rename(index=lambda lesion: lesion + SUFFIX)]))     # one call for both
    first, again = p[:len(lesions)], p[len(lesions):]
    y, patients = outcomes.loc[lesions, "malignant"].to_numpy(int), outcomes.loc[lesions, "patient_id"].to_numpy()

    oof = pd.read_parquet(exp.root / "modeling" / "nested_cv" / "predictions.parquet")
    oof = oof[(oof["pool"] == pool) & (oof["classifier"] == classifier)].groupby("lesion_id")["p"].mean()
    truth = pd.Series(data.y[train], index=data.X.index[train])
    cutoffs = modeling.thresholds_from(truth.to_numpy(), oof.reindex(truth.index).to_numpy())
    group = lambda values: np.digitize(values, [cutoffs["rule_out"], cutoffs["rule_in"]])  # noqa: E731
    pair = np.column_stack([first, again])
    difference = again - first
    rows = [{"measure": "auc_first_reader", **stats.auc_ci(y, first, patients)}, {"measure": "auc_second_reader", **stats.auc_ci(y, again, patients)},
            {"measure": "auc_difference", **stats.auc_difference(y, again, first, patients)},
            {"measure": "probability_icc", **stats.estimate(lambda r: float(stats.icc_agreement(pair[r])), patients)},
            {"measure": "probability_mean_absolute_difference", **stats.estimate(lambda r: float(np.abs(difference[r]).mean()), patients)},
            {"measure": "probability_mean_difference", "estimate": float(difference.mean()),
             "low": float(difference.mean() - 1.96 * difference.std(ddof=1)), "high": float(difference.mean() + 1.96 * difference.std(ddof=1))},
            {"measure": "probability_largest_absolute_difference", "estimate": float(np.abs(difference).max())},
            {"measure": "same_risk_group", "estimate": float((group(first) == group(again)).sum())},
            {"measure": "risk_group_kappa", **stats.estimate(
                lambda r: cohen_kappa_score(group(first[r]), group(again[r]), labels=[0, 1, 2], weights="linear"), patients)},
            {"measure": "radiomic_values_missing", "estimate": float(other[radiomic].isna().sum().sum() - X[radiomic].isna().sum().sum())}]
    table = pd.DataFrame(rows).assign(model=pool, classifier=classifier, lesions=len(lesions), malignant=int(y.sum()),
                                      radiomic_features=len(radiomic))
    each = pd.DataFrame({"lesion_id": lesions, "model": pool, "classifier": classifier, "malignant": y, "p_first_reader": first,
                         "p_second_reader": again, "rule_out": cutoffs["rule_out"], "rule_in": cutoffs["rule_in"]})
    return table, each


def report(exp: Experiment) -> None:
    """Agreement between the readers: overlap of the masks, ICC of the radiomic features, and the primary model and its
    radiomics-only counterpart scored with each reader's features. Needs the final models (`final`)."""
    from . import figures
    from .report import _refit

    folder, tables = exp.root / "second_reader", exp.dir("results", "tables")
    overlap, second = pd.read_parquet(folder / "overlap.parquet"), pd.read_parquet(folder / "radiomics.parquet")
    summary = overlap_table(overlap)
    summary.round(3).to_csv(tables / "second_reader_mask_overlap.csv", index=False)

    stored = pd.read_parquet(exp.root / "features" / "radiomics.parquet")
    by_sequence, per_feature = feature_agreement(stored[stored["mask"] == "manual"], second[second["mask"] == DRAWN])
    by_sequence.round(2).to_csv(tables / "second_reader_feature_agreement.csv", index=False)
    per_feature.round(3).to_csv(tables / "second_reader_feature_agreement_per_feature.csv", index=False)

    protocol = json.loads((exp.root / "modeling" / "protocol_frozen.json").read_text())
    pool, classifier = protocol["primary"]["model"], protocol["primary"]["classifier"]
    sets, _ = modeling.feature_sets()
    wide = features(exp)
    used = modeling.predictors(exp, columns=[c for c in sets[pool] if bundles.feature_entry(c)["kind"] == "radiomic"]).loc[wide.index]
    icc = per_feature.set_index("feature")
    rows = []
    for column in used.columns:       # the radiomic features of the primary model
        entry = bundles.feature_entry(column)
        both = used[column].notna() & wide[column].notna()
        rows.append({"sequence": SEQUENCES[entry["sequence"]], "feature": entry["feature"],
                     "icc_drawn_by_both": icc.at[entry["feature"], entry["sequence"]] if entry["sequence"] in icc.columns else np.nan,
                     "lesions_drawn_by_both": int(((second["sequence"] == entry["sequence"]) & (second["mask"] == DRAWN)).sum()),
                     "icc_as_used": float(stats.icc_agreement(np.column_stack([used.loc[both, column], wide.loc[both, column]]))),
                     "lesions_as_used": int(both.sum())})
    primary_features = pd.DataFrame(rows)
    primary_features.round(3).to_csv(tables / "second_reader_primary_model_features.csv", index=False)

    outcomes = exp.outcomes("all", reason="evaluation after the protocol freeze").set_index("lesion_id")
    measures, lesions = zip(*[model_agreement(exp, model, classifier, wide, outcomes, _refit)
                              for model in [pool, modeling.radiomics_only(pool, sets)] if model])
    model = pd.concat(measures, ignore_index=True)
    model.to_csv(tables / "second_reader_model.csv", index=False)
    pd.concat(lesions, ignore_index=True).to_parquet(folder / "predictions.parquet", index=False)
    figures.second_reader(overlap, by_sequence, lesions[0], exp.dir("results", "figures"))

    value = lambda name: model[(model["model"] == pool) & (model["measure"] == name)].iloc[0]  # noqa: E731
    everything = summary.iloc[0]
    exp.log(f"second-reader-report: {int(everything['masks'])} masks of {int(everything['lesions'])} lesions drawn by both readers, "
            f"median Dice {everything['dice_median']:.2f} ({everything['dice_q1']:.2f}-{everything['dice_q3']:.2f}); "
            f"median feature ICC by sequence {by_sequence[by_sequence['image_type'] == 'all'].set_index('sequence')['median_icc'].round(2).to_dict()}; "
            f"{int((primary_features['icc_drawn_by_both'] >= 0.75).sum())} of {len(primary_features)} radiomic features of the primary "
            f"model with ICC >= 0.75; primary model ({classifier}) AUC {value('auc_first_reader')['estimate']:.3f} with the first and "
            f"{value('auc_second_reader')['estimate']:.3f} with the second reader's masks, probability ICC {value('probability_icc')['estimate']:.2f}")
