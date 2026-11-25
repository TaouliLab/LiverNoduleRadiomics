"""Transfer every lesion mask to the sequences it was not drawn on, and measure transfer accuracy wherever
the reader drew the lesion on both sequences. Nothing is written into the image folders."""
from __future__ import annotations

import numpy as np
import pandas as pd
import SimpleITK as sitk
from joblib import Parallel, delayed

from livernoduleclf import SEQUENCES, io, registration

from .common import Experiment, limit_threads, write_json

VALIDATION_SEQUENCES = ("in", "out", "pre", "aphe", "pvp", "tp", "hbp")   # all-pairs validation is run among these
LIVER_KINDS = (("manual", "_LiverSegManual.seg.nrrd"), ("excluded", "_LiverSegExcluded.seg.nrrd"))
THREADS = 2    # ITK threads per worker process


def reference_grid(path) -> sitk.Image:
    """Empty image on the canonical grid of an image file (header only)."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    grid = sitk.Image([int(n) for n in reader.GetSize()], sitk.sitkUInt8)
    grid.SetSpacing(reader.GetSpacing())
    grid.SetOrigin(reader.GetOrigin())
    grid.SetDirection(reader.GetDirection())
    return io.canonical(grid, sitk.sitkNearestNeighbor)


def choose_source(drawn: dict) -> str | None:
    """Sequence to transfer from: the hepatobiliary phase when the lesion was drawn there, else the largest drawing."""
    if not drawn:
        return None
    return "hbp" if "hbp" in drawn else max(drawn, key=lambda s: io.volume_ml(drawn[s]))


def _overlap(a: sitk.Image, b: sitk.Image) -> tuple[float, float]:
    """(centroid distance in mm, Dice) of two masks on the same grid; NaN distance when either is empty."""
    x, y = io.array(a) > 0, io.array(b) > 0
    dice = float(2 * (x & y).sum() / max(1, x.sum() + y.sum()))
    if not x.any() or not y.any():
        return float("nan"), dice
    return float(np.linalg.norm(io.centroid(a) - io.centroid(b))), dice


def _exam(rows: list, folder, mask_dir, transform_dir, threads: int):
    """All transfers of one exam: from the chosen source sequence to every other sequence, and, for validation,
    between every two of VALIDATION_SEQUENCES the reader drew the lesion on. Returns (QC rows, issues); never
    raises, so one bad exam cannot stop the run."""
    limit_threads(threads)
    records, issues = [], []
    note = lambda row, seq, issue, detail="": issues.append(  # noqa: E731
        {"lesion_id": row["lesion_id"], "sequence": seq, "issue": issue, "detail": detail})
    grids, livers, kinds, cache = {}, {}, {}, {}
    for seq in SEQUENCES:
        image = folder / f"{seq}.nrrd"
        if not image.is_file():
            continue
        try:
            grids[seq] = reference_grid(image)
            for kind, suffix in LIVER_KINDS:
                path = folder / f"{seq}{suffix}"
                if path.is_file():
                    liver = io.read_mask(path)
                    if not io.same_grid(liver, grids[seq]):
                        note(rows[0], seq, "liver mask is not on its image grid", kind)
                    livers[seq], kinds[seq] = registration.surface(io.on_grid(liver, grids[seq])), kind
                    if livers[seq].empty:
                        note(rows[0], seq, "liver mask is empty", kind)
                    break
            else:
                note(rows[0], seq, "no liver mask", "")
        except Exception as error:      # unreadable header or mask: report and carry on without this sequence
            note(rows[0], seq, "image or liver mask could not be read", type(error).__name__)
            grids.pop(seq, None)

    for row in rows:
        try:
            drawn = {}
            for seq in grids:
                if row[f"mask_{seq}"] != "manual":
                    continue
                path = folder / f"{seq}_Segmentation.seg.nrrd"
                if not path.is_file():
                    continue
                raw = io.read_mask(path, int(row["lesion_label"]))
                if not io.same_grid(raw, grids[seq]):
                    note(row, seq, "lesion mask is not on its image grid", "resampled")
                mask = io.on_grid(raw, grids[seq])
                if io.array(mask).any():
                    drawn[seq] = mask
                else:
                    note(row, seq, "drawn mask has no voxels with this lesion number", f"lesion number {row['lesion_label']}")
            chosen = choose_source(drawn)
            if chosen is None:
                note(row, "", "no usable drawn mask; lesion cannot be transferred")
                continue
            sources = [chosen] + [s for s in drawn if s != chosen and s in VALIDATION_SEQUENCES]
            for source in sources:
                targets = [s for s in grids if s != source and row[f"mask_{s}"] in ("manual", "transfer")]
                if source != chosen:
                    targets = [s for s in targets if s in drawn and s in VALIDATION_SEQUENCES]
                for target in targets:
                    record = {"lesion_id": row["lesion_id"], "exam_id": row["exam_id"], "patient_id": row["patient_id"],
                              "split": row["split"], "source": source, "target": target, "chosen_source": source == chosen,
                              "target_status": row[f"mask_{target}"], "lesion_size_mm": row["lesion_size"],
                              "liver_source": kinds.get(source, "none"), "liver_target": kinds.get(target, "none"),
                              "slice_mm_source": grids[source].GetSpacing()[2], "slice_mm_target": grids[target].GetSpacing()[2]}
                    empty = registration.surface(grids[target])     # no liver mask: an empty model
                    transfer = registration.transfer_lesion(grids[source], livers.get(source, empty), drawn[source],
                                                            grids[target], livers.get(target, empty), cache=cache)
                    record.update({k: v for k, v in transfer.qc.items() if not isinstance(v, list)})
                    record.update(stage=transfer.stage, flags=" | ".join(transfer.flags),
                                  truncated="".join(sorted(set(transfer.qc.get("truncated_source", [])
                                                               + transfer.qc.get("truncated_target", [])))))
                    if target in drawn:      # the reader drew the lesion here too: measure the transfer against it
                        record["val_centroid_mm"], record["val_dice"] = _overlap(transfer.mask, drawn[target])
                        for stage, transform in transfer.candidates.items():
                            moved = io.resample_mask(drawn[source], grids[target], transform)
                            record[f"val_centroid_mm_{stage}"], record[f"val_dice_{stage}"] = _overlap(moved, drawn[target])
                    if source == chosen:
                        io.write(transfer.mask, mask_dir / row["lesion_id"] / f"{target}.nii.gz")
                        for stage, transform in transfer.candidates.items():     # kept so a stage can be re-applied later
                            if stage != "identity":
                                sitk.WriteTransform(transform, str(transform_dir / f"{row['lesion_id']}_{source}_to_{target}.{stage}.tfm"))
                    records.append(record)
        except Exception as error:
            note(row, "", "transfer failed", type(error).__name__)
    return records, issues


def run(exp: Experiment) -> None:
    lesions = exp.lesions()
    folders = exp.id_map().drop_duplicates("exam_id").set_index("exam_id")["accession"]
    exams = [(exam_id, group.to_dict("records")) for exam_id, group in lesions.groupby("exam_id", sort=True)]
    mask_dir, transform_dir = exp.dir("masks"), exp.dir("registration", "transforms")
    limit_threads(THREADS)
    jobs = max(1, exp.workers // THREADS)
    exp.log(f"register: {len(exams)} exams, {jobs} processes x {THREADS} threads")
    results = Parallel(n_jobs=jobs, verbose=0)(
        delayed(_exam)(rows, exp.images / folders[exam_id], mask_dir, transform_dir, THREADS) for exam_id, rows in exams)

    qc = pd.DataFrame([record for records, _ in results for record in records])
    issues = pd.DataFrame([issue for _, found in results for issue in found], columns=["lesion_id", "sequence", "issue", "detail"])
    qc.to_parquet(exp.dir("registration") / "qc.parquet", index=False)
    ids = exp.id_map().set_index("lesion_id")[["accession", "label"]]
    issues.join(ids, on="lesion_id").to_csv(exp.private("case_issues.csv"), index=False)

    done = qc[qc["chosen_source"]]
    validated = done.dropna(subset=["val_centroid_mm"]) if "val_centroid_mm" in done else done.iloc[:0]
    exp.log(f"register: {len(done)} transfers for {done['lesion_id'].nunique()} lesions "
            f"(stages {done['stage'].value_counts().to_dict()}), {int((done['flags'] != '').sum())} flagged; "
            f"{len(issues)} case issues in private/case_issues.csv")
    if len(validated):
        exp.log(f"register: against reader-drawn masks (n={len(validated)}): median centroid error "
                f"{validated['val_centroid_mm_identity'].median():.1f} mm by scanner coordinates, "
                f"{validated['val_centroid_mm'].median():.1f} mm after transfer; median Dice "
                f"{validated['val_dice_identity'].median():.2f} -> {validated['val_dice'].median():.2f}")


# --- validation report -----------------------------------------------------------------------------------------------
DYNAMIC = ["pre", "aphe", "pvp", "tp"]          # the T1-weighted dynamic sequences
T1 = DYNAMIC + ["hbp"]
METHODS = {"scanner coordinates": "_identity", "rigid": "_rigid", "rigid + local (used)": ""}


def _accuracy(pairs: pd.DataFrame) -> pd.DataFrame:
    """Centroid error and overlap against the reader's mask, per method."""
    rows = []
    for method, suffix in METHODS.items():
        error, dice = pairs[f"val_centroid_mm{suffix}"], pairs[f"val_dice{suffix}"]
        known = error.notna() | (dice == 0)
        rows.append({"method": method, "pairs": int(known.sum()), "lesions": pairs.loc[known, "lesion_id"].nunique(),
                     "median_mm": error.median(), "q1_mm": error.quantile(0.25), "q3_mm": error.quantile(0.75),
                     "p90_mm": error.quantile(0.9), "within_5mm_pct": 100 * (error[known].fillna(np.inf) <= 5).mean(),
                     "within_radius_pct": 100 * (error[known].fillna(np.inf) <= pairs.loc[known, "lesion_size_mm"] / 2).mean(),
                     "median_dice": dice.median(), "no_overlap_pct": 100 * (dice[known] == 0).mean()})
    return pd.DataFrame(rows)


def _misplaced(pairs: pd.DataFrame) -> pd.Series:
    """Transferred mask clearly off the reader's: centre further than max(lesion radius, 5 mm), or no overlap."""
    return (pairs["val_centroid_mm"] > np.maximum(pairs["lesion_size_mm"] / 2, 5)) | (pairs["val_dice"] == 0)


def report(exp: Experiment) -> None:
    """Tables for the registration validation, warnings recomputed from the measurements, and the list of
    transfers for visual review. Accuracy is measured where the reader drew the lesion on both sequences, for
    transfers to any sequence and for transfers to the T1-weighted dynamic sequences."""
    path = exp.root / "registration" / "qc.parquet"
    qc = pd.read_parquet(path)
    qc["flags"] = [" | ".join((["transferred mask is empty"] if pd.isna(row["volume_ratio"]) else []) + registration.warnings(row))
                   for row in qc.to_dict("records")]
    qc.to_parquet(path, index=False)
    split = exp.lesions().set_index("lesion_id")["split"]                     # the lesions and sets of this cohort
    qc = qc[qc["lesion_id"].isin(split.index)].assign(split=lambda frame: frame["lesion_id"].map(split))
    chosen = qc[qc["chosen_source"]]
    pairs = chosen[chosen["val_dice"].notna()]
    tables = exp.dir("results", "tables")

    parts = []
    for split in ("all", "development", "test"):
        of_set = lambda frame: frame if split == "all" else frame[frame["split"] == split]  # noqa: E731
        for group, subset in (("all sequences", pairs), ("T1 dynamic", pairs[pairs["target"].isin(DYNAMIC)])):
            parts.append(_accuracy(of_set(subset)).assign(split=split, targets=group))
        for target, subset in of_set(pairs).groupby("target"):
            parts.append(_accuracy(subset).assign(split=split, targets=target))
    accuracy = pd.concat(parts)[["split", "targets", "method", "pairs", "lesions", "median_mm", "q1_mm", "q3_mm", "p90_mm",
                                 "within_5mm_pct", "within_radius_pct", "median_dice", "no_overlap_pct"]]
    accuracy.round(2).to_csv(tables / "registration_accuracy.csv", index=False)

    used = pairs.assign(size=pd.cut(pairs["lesion_size_mm"], [0, 10, 15, 20, 1000], labels=["<=10 mm", "10-15 mm", "15-20 mm", ">20 mm"]),
                        slices=np.where(pairs["slice_mm_target"] > 4, "target slices > 4 mm", "target slices <= 4 mm"),
                        misplaced=_misplaced(pairs), warned=pairs["flags"] != "")
    used = pd.concat([used.assign(split="all"), used])
    strata, warning_rows = [], []
    for group, subset in (("all sequences", used), ("T1 dynamic", used[used["target"].isin(DYNAMIC)])):
        strata += [subset.groupby(["split", key], observed=True).agg(
            pairs=("val_dice", "size"), median_mm=("val_centroid_mm", "median"), median_dice=("val_dice", "median"),
            misplaced_pct=("misplaced", lambda s: 100 * s.mean())).reset_index().rename(columns={key: "stratum"}).assign(targets=group)
            for key in ("size", "slices")]
        for split, part in subset.groupby("split"):
            warned, bad = part["warned"], part["misplaced"]
            warning_rows.append({"split": split, "targets": group, "pairs": len(part), "misplaced_pct": 100 * bad.mean(),
                                 "warned_pct": 100 * warned.mean(), "misplaced_among_warned_pct": 100 * bad[warned].mean(),
                                 "misplaced_among_not_warned_pct": 100 * bad[~warned].mean(),
                                 "misplaced_caught_pct": 100 * warned[bad].mean()})
    pd.concat(strata).round(2).to_csv(tables / "registration_accuracy_by_lesion_size_and_slice.csv", index=False)
    pd.DataFrame(warning_rows).round(1).to_csv(tables / "registration_warnings.csv", index=False)

    produced = chosen[chosen["target_status"] == "transfer"]          # masks that feed the study's features
    summary = {"transfers": len(chosen), "lesions": int(chosen["lesion_id"].nunique()),
               "source_sequence": chosen.drop_duplicates("lesion_id")["source"].value_counts().to_dict(),
               "stage": chosen["stage"].value_counts().to_dict(),
               "masks_used_for_features": len(produced), "of_those_warned": int((produced["flags"] != "").sum()),
               "warned_by_target_pct": (100 * (produced["flags"] != "").groupby(produced["target"]).mean()).round(1).to_dict()}
    write_json(exp.dir("registration") / "summary.json", summary)

    # Transfers for visual review: large disagreement with the reader's own mask, or a warning on a T1 sequence
    # where the lesion was not drawn.
    review = pd.concat([
        pairs[pairs["val_centroid_mm"].fillna(np.inf) > 10].assign(reason="over 10 mm from the reader's mask on this sequence"),
        produced[(produced["flags"] != "") & produced["target"].isin(T1)].assign(reason="warning on a sequence without a drawn mask")])
    review = review[["lesion_id", "source", "target", "reason", "val_centroid_mm", "flags", "surface_mm_final", "inverse_error_mm",
                     "lesion_shift_mm"]].join(exp.id_map().set_index("lesion_id")[["accession", "label"]], on="lesion_id")
    review.sort_values(["lesion_id", "target"]).round(1).to_csv(exp.private("registration_review.csv"), index=False)

    development = accuracy[(accuracy["split"] == "development") & (accuracy["targets"] == "all sequences")].set_index("method")
    exp.log(f"register-report: development pairs {int(development['pairs'].max())}: median error "
            + ", ".join(f"{method} {row['median_mm']:.1f} mm" for method, row in development.iterrows())
            + f" | masks feeding features {len(produced)}, warned {summary['of_those_warned']} "
            f"| {review['lesion_id'].nunique()} lesions listed in private/registration_review.csv")


def contact_sheets(exp: Experiment, random_extra: int = 50) -> None:
    """One image per lesion for visual review: the drawn lesion on its source sequence and the transferred contour on
    each T1 sequence (reader's contour in yellow, transferred in cyan). Written under private/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    limit_threads(2)
    qc = pd.read_parquet(exp.root / "registration" / "qc.parquet")
    qc = qc[qc["chosen_source"]]
    listed = pd.read_csv(exp.private("registration_review.csv"))["lesion_id"].unique().tolist()
    others = sorted(set(qc["lesion_id"]) - set(listed))
    extra = list(np.random.default_rng(exp.seed).choice(others, size=min(random_extra, len(others)), replace=False))
    lesions = exp.lesions().set_index("lesion_id")
    folders = exp.id_map().set_index("lesion_id")["accession"]
    out = exp.dir("private", "registration_review")
    half = 55.0                                                        # mm shown on each side of the lesion

    def panel(ax, folder, sequence, contours, centre, title):
        image = io.read_image(folder / f"{sequence}.nrrd")
        index = image.TransformPhysicalPointToIndex([float(v) for v in centre])
        z = int(np.clip(index[2], 0, image.GetSize()[2] - 1))
        sx, sy = image.GetSpacing()[0], image.GetSpacing()[1]
        x0, x1 = int(max(0, index[0] - half / sx)), int(min(image.GetSize()[0], index[0] + half / sx))
        y0, y1 = int(max(0, index[1] - half / sy)), int(min(image.GetSize()[1], index[1] + half / sy))
        picture = io.array(image)[z, y0:y1, x0:x1]
        low, high = np.percentile(picture, [1, 99.5])
        ax.imshow(picture, cmap="gray", vmin=low, vmax=max(high, low + 1), aspect=sy / sx)
        for mask, colour in contours:
            layer = io.array(io.on_grid(mask, image))[z, y0:y1, x0:x1]
            if layer.any():
                ax.contour(layer, levels=[0.5], colors=colour, linewidths=1.2)
        ax.set_title(title, fontsize=7)
        ax.axis("off")

    for kind, group in (("listed", listed), ("random", extra)):
        for lesion_id in group:
            try:
                row, rows = lesions.loc[lesion_id], qc[qc["lesion_id"] == lesion_id].set_index("target")
                folder, source, label = exp.images / folders[lesion_id], rows["source"].iloc[0], int(lesions.at[lesion_id, "lesion_label"])
                drawn = io.read_mask(folder / f"{source}_Segmentation.seg.nrrd", label)
                targets = [t for t in T1 if t in rows.index]
                figure, axes = plt.subplots(1, len(targets) + 1, figsize=(3.1 * (len(targets) + 1), 3.5))
                panel(axes[0], folder, source, [(drawn, "yellow")], io.centroid(drawn), f"{source} (drawn; source)")
                for ax, target in zip(axes[1:], targets):
                    moved = io.read_mask(exp.root / "masks" / lesion_id / f"{target}.nii.gz")
                    contours, record = [(moved, "cyan")], rows.loc[target]
                    title = f"{target}: transferred"
                    manual = folder / f"{target}_Segmentation.seg.nrrd"
                    if row[f"mask_{target}"] == "manual" and manual.is_file():
                        contours.append((io.read_mask(manual, label), "yellow"))
                        title = f"{target}: {record['val_centroid_mm']:.1f} mm from reader"
                    if record["flags"]:
                        title += "\nwarning: " + record["flags"].split(" | ")[0][:44]
                    centre = io.centroid(moved) if io.array(moved).any() else io.centroid(drawn)
                    panel(ax, folder, target, contours, centre, title)
                figure.suptitle(f"{lesion_id}   {row['lesion_size']:.0f} mm   yellow = reader, cyan = transferred", fontsize=9, y=0.995)
                figure.tight_layout(rect=(0, 0, 1, 0.93))
                figure.savefig(out / f"{kind}_{lesion_id}.png", dpi=110)
                plt.close(figure)
            except Exception as error:
                exp.log(f"contact sheet for {lesion_id} failed: {type(error).__name__}")
    exp.log(f"contact sheets: {len(listed)} listed + {len(extra)} random lesions in private/registration_review/")
