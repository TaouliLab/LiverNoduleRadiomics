"""One case from images to prediction: liver segmentation, lesion transfer, radiomics, model, report.

The same functions run in the app and on the command line.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import SEQUENCES, __version__, io, liverseg, plots, preprocess, radiomics, registration
from .bundle import Bundle, Prediction


@dataclass
class Case:
    folder: Path          # working folder of the case; every output is written inside it
    volumes: dict         # sequence -> image file (NIfTI or NRRD)
    source: str           # sequence the lesion was drawn on
    lesion_mask: Path     # binary lesion mask on the grid of the source image


def _noop(fraction: float, message: str) -> None:
    pass


def process(case: Case, bundle: Bundle, device: str = "auto", folds=None, liver_masks: dict | None = None,
            progress=_noop, cancel=None) -> dict:
    """Segment the liver, transfer the lesion to every sequence the model needs, and extract its features.

    `liver_masks` (sequence -> mask file) skips liver segmentation for the sequences it covers. `progress` is
    called with (fraction, message); `cancel` (a threading.Event) stops a running liver segmentation.
    Returns a JSON-serialisable summary, also written to `<case>/processing.json`.
    """
    folder = Path(case.folder)
    sequences = bundle.sequences
    needed = [s for s in dict.fromkeys([case.source] + sequences)]
    missing = [s for s in needed if s not in case.volumes]
    if missing:
        raise ValueError(f"missing image for: {', '.join(missing)}")

    liver = {s: Path(p) for s, p in (liver_masks or {}).items() if s in needed}
    to_segment = {s: case.volumes[s] for s in needed if s not in liver}
    if to_segment:
        progress(0.02, f"Segmenting the liver on {len(to_segment)} sequence(s)")
        liver.update(liverseg.segment(to_segment, folder / "liver", device, folds, cancel=cancel,
                                      progress=lambda fraction, message: progress(0.02 + 0.4 * fraction, message)))

    source_image = io.read_image(case.volumes[case.source])
    source_lesion = io.on_grid(io.read_mask(case.lesion_mask), source_image)
    source_liver = io.on_grid(io.read_mask(liver[case.source]), source_image)

    summary = {"source": case.source, "liver": {s: str(p) for s, p in liver.items()}, "masks": {}, "features": {}}
    for number, sequence in enumerate(sequences):
        label = SEQUENCES.get(sequence, sequence)
        step = lambda part, text: progress(0.45 + 0.5 * (number + part) / max(1, len(sequences)), f"{label}: {text}")  # noqa: E731
        image = io.read_image(case.volumes[sequence])
        if sequence == case.source:
            mask, entry = source_lesion, {"origin": "drawn"}
        else:
            step(0.0, "transferring the lesion")
            target_liver = io.on_grid(io.read_mask(liver[sequence]), image)
            transfer = registration.transfer_lesion(source_image, source_liver, source_lesion, image, target_liver)
            mask, entry = transfer.mask, {"origin": "transferred", "stage": transfer.stage, "qc": transfer.qc,
                                          "flags": transfer.flags}
        entry["path"] = str(io.write(mask, folder / "masks" / f"{sequence}_lesion.nii.gz"))
        summary["masks"][sequence] = entry
        step(0.4, "correcting the bias field")
        corrected = preprocess.n4(image)
        step(0.8, "extracting radiomic features")
        summary["features"][sequence] = radiomics.extract(corrected, mask, bundle.radiomic_features[sequence])
    (folder / "processing.json").write_text(json.dumps(summary, indent=1))
    progress(1.0, "Done")
    return summary


def predict(bundle: Bundle, tabular: dict | None = None, features: dict | None = None) -> Prediction:
    """Model prediction from entered clinical/semantic values and extracted radiomic features."""
    return bundle.predict(bundle.assemble(tabular, features))


def save(folder, bundle: Bundle, tabular: dict, prediction: Prediction, processing: dict | None = None) -> dict:
    """Write `result.json`, the two figures, and a one-page `report.pdf`. Returns the file paths."""
    import matplotlib.pyplot as plt

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    thresholds = bundle.manifest.get("thresholds")
    result = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "software": f"livernoduleclf {__version__}",
        "model": {"name": bundle.name, "title": bundle.title, "status": bundle.manifest.get("status", "")},
        "probability": prediction.probability,
        "risk_group": bundle.risk_group(prediction.probability),
        "thresholds": thresholds,
        "base_probability": prediction.base_probability,
        "inputs": tabular,
        "model_values": prediction.values,
        "imputed": prediction.imputed,
        "contributions": prediction.contributions,
        "contribution_scale": prediction.scale,
        "masks": (processing or {}).get("masks", {}),
        "notice": "Research use only. Not a medical device; not for clinical decision making.",
    }
    paths = {"result": folder / "result.json", "probability": folder / "probability.png",
             "waterfall": folder / "waterfall.png", "report": folder / "report.pdf"}
    paths["result"].write_text(json.dumps(result, indent=1, default=str))
    bar = plots.probability_bar(prediction.probability, thresholds)
    fall = plots.waterfall(prediction)
    bar.savefig(paths["probability"], dpi=200)
    fall.savefig(paths["waterfall"], dpi=200)
    plots.report(paths["report"], f"{bundle.label} ({bundle.classifier})" if bundle.classifier else bundle.label, result, bar, fall)
    plt.close(bar)
    plt.close(fall)
    return {name: str(path) for name, path in paths.items()}
