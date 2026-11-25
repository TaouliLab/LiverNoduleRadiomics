"""3D radiomics for every lesion and sequence, from the reader-drawn mask and from the transferred mask
where each exists."""
from __future__ import annotations

import hashlib

import pandas as pd
import SimpleITK as sitk
from joblib import Parallel, delayed

from livernoduleclf import SEQUENCES, io, preprocess, radiomics

from .common import Experiment, limit_threads

KEYS = ["lesion_id", "sequence", "mask"]


def _masks(row: dict, seq: str, folder, mask_dir, image: sitk.Image) -> dict:
    """Masks of one lesion on one sequence: the reader's ("manual") and the transferred one."""
    masks = {}
    drawn = folder / f"{seq}_Segmentation.seg.nrrd"
    if row[f"mask_{seq}"] == "manual" and drawn.is_file():
        mask = io.on_grid(io.read_mask(drawn, int(row["lesion_label"])), image)
        if io.array(mask).any():
            masks["manual"] = mask
    moved = mask_dir / row["lesion_id"] / f"{seq}.nii.gz"
    if moved.is_file():
        mask = io.on_grid(io.read_mask(moved), image)
        if io.array(mask).any():
            masks["transferred"] = mask
    return masks


def _exam(rows: list, folder, mask_dir):
    limit_threads(1)
    records, issues, digests = [], [], {}
    note = lambda lesion, seq, issue, detail="": issues.append(  # noqa: E731
        {"lesion_id": lesion, "sequence": seq, "issue": issue, "detail": detail})
    for seq in SEQUENCES:
        wanted = [row for row in rows if row[f"mask_{seq}"] in ("manual", "transfer")]
        path = folder / f"{seq}.nrrd"
        if not wanted or not path.is_file():
            continue
        try:
            raw = io.read_image(path)
            digest = hashlib.md5(io.array(raw)[::2, ::4, ::4].tobytes()).hexdigest()
            if digest in digests:
                note(rows[0]["lesion_id"], seq, "image is identical to another sequence of the exam", digests[digest])
            digests[digest] = seq
            image = preprocess.n4(raw)
        except Exception as error:
            note(rows[0]["lesion_id"], seq, "image could not be read or bias-corrected", type(error).__name__)
            continue
        for row in wanted:
            try:
                masks = _masks(row, seq, folder, mask_dir, image)
            except Exception as error:      # unreadable or malformed mask: report it and go on with the other lesions
                note(row["lesion_id"], seq, "mask could not be read", type(error).__name__)
                continue
            for kind, mask in masks.items():
                voxels = int(io.array(mask).astype(bool).sum())
                try:
                    values = radiomics.extract(image, mask)
                except Exception as error:      # e.g. mask too small for texture features
                    note(row["lesion_id"], seq, f"extraction failed ({kind} mask)", f"{type(error).__name__}, {voxels} voxels")
                    continue
                records.append({"lesion_id": row["lesion_id"], "sequence": seq, "mask": kind, "voxels": voxels, **values})
    return records, issues


def run(exp: Experiment) -> None:
    lesions = exp.lesions()
    folders = exp.id_map().drop_duplicates("exam_id").set_index("exam_id")["accession"]
    exams = [(exam_id, group.to_dict("records")) for exam_id, group in lesions.groupby("exam_id", sort=True)]
    exp.log(f"extract: {len(exams)} exams, {exp.workers} single-thread processes")
    results = Parallel(n_jobs=exp.workers, verbose=0)(
        delayed(_exam)(rows, exp.images / folders[exam_id], exp.root / "masks") for exam_id, rows in exams)

    table = pd.DataFrame([record for records, _ in results for record in records])
    table.to_parquet(exp.dir("features") / "radiomics.parquet", index=False)
    issues = pd.DataFrame([issue for _, found in results for issue in found], columns=["lesion_id", "sequence", "issue", "detail"])
    issues.join(exp.id_map().set_index("lesion_id")[["accession", "label"]], on="lesion_id").to_csv(
        exp.private("extraction_issues.csv"), index=False)
    exp.log(f"extract: {len(table)} feature rows ({table['mask'].value_counts().to_dict()}), "
            f"{table.shape[1] - len(KEYS) - 1} features, {len(issues)} issues in private/extraction_issues.csv")


def wide(table: pd.DataFrame) -> pd.DataFrame:
    """Feature rows (one per lesion and sequence) as one row per lesion with columns `<sequence>_<feature>`."""
    out = table.drop(columns=["mask", "voxels"]).set_index(["lesion_id", "sequence"]).unstack("sequence")
    out.columns = [f"{sequence}_{feature}" for feature, sequence in out.columns]
    order = [f"{s}_" for s in SEQUENCES]
    return out[sorted(out.columns, key=lambda c: next(i for i, prefix in enumerate(order) if c.startswith(prefix)))]


def features(exp: Experiment) -> pd.DataFrame:
    """Radiomics as one row per lesion with columns `<sequence>_<feature>`: from the reader's mask where the
    lesion was drawn, from the transferred mask elsewhere."""
    table = pd.read_parquet(exp.root / "features" / "radiomics.parquet")
    table = table[table["mask"].isin(["manual", "transferred"])]
    return wide(table.sort_values("mask").drop_duplicates(["lesion_id", "sequence"], keep="first"))     # manual first
