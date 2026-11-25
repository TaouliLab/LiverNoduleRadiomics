"""Shared fixtures: synthetic model bundles, a folder of synthetic volumes, and fast stand-ins for the slow steps."""
import json
from pathlib import Path

import pytest
import SimpleITK as sitk

from livernoduleclf import io, liverseg, pipeline
from synthetic import blob_image, tiny_bundle

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)       # ITK would otherwise use every core of the machine

BLOB_CENTRE, BLOB_RADIUS = (12.0, -20.0, 12.0), 9.0         # mm, LPS: the same physical sphere in every volume


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("models")
    tiny_bundle(folder / "imaging", "imaging", ["pre_original_firstorder_Mean", "aphe_original_firstorder_Median",
                                                "age", "fib4", "lirads", "etiology=HBV"])
    tiny_bundle(folder / "tabular", "tabular", ["age", "meld", "lirads", "alcohol=Present"], status="released")
    return folder


@pytest.fixture(scope="session")
def study(tmp_path_factory) -> Path:
    """Already-converted volumes on different grids. `pre` has anisotropic pixels and a flipped x axis."""
    folder = tmp_path_factory.mktemp("study")
    pre = blob_image((64, 48, 12), (1.0, 2.0, 3.0), origin=(32.0, -48.0, 0.0), direction=(-1, 0, 0, 0, 1, 0, 0, 0, 1),
                     centre=BLOB_CENTRE, radius=BLOB_RADIUS)
    aphe = blob_image((48, 64, 20), (1.5, 1.5, 2.0), origin=(-36.0, -48.0, -4.0), centre=BLOB_CENTRE,
                      radius=BLOB_RADIUS, seed=1)
    sitk.WriteImage(pre, str(folder / "pre.nii.gz"))
    sitk.WriteImage(aphe, str(folder / "aphe.nii.gz"))
    sitk.WriteImage(sitk.Cast(aphe, sitk.sitkFloat32) * 0.37, str(folder / "hbp.nrrd"))
    return folder


@pytest.fixture
def fast_pipeline(monkeypatch):
    """Replace liver segmentation and lesion processing by stand-ins that write the same kinds of files."""
    def segment(images, out_dir, device="auto", folds=None, on_line=None, cancel=None, progress=None):
        masks = {}
        for name, path in images.items():
            image = sitk.ReadImage(str(path))
            liver = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
            liver.CopyInformation(image)
            masks[name] = io.write(liver, Path(out_dir) / f"{name}_liver.nii.gz")
        return masks

    def process(case, bundle, device="auto", folds=None, liver_masks=None, progress=lambda fraction, message: None,
                cancel=None):
        progress(0.1, "Stand-in processing")
        lesion = io.read_mask(case.lesion_mask)
        summary = {"source": case.source, "liver": {s: str(p) for s, p in (liver_masks or {}).items()},
                   "masks": {}, "features": {}}
        for sequence in bundle.sequences:
            mask = io.on_grid(lesion, io.read_image(case.volumes[sequence]))
            entry = ({"origin": "drawn"} if sequence == case.source else
                     {"origin": "transferred", "stage": "rigid", "qc": {}, "flags": ["liver truncated by the field of view"]})
            entry["path"] = str(io.write(mask, Path(case.folder) / "masks" / f"{sequence}_lesion.nii.gz"))
            summary["masks"][sequence] = entry
            summary["features"][sequence] = {name: 1.0 for name in bundle.radiomic_features[sequence]}
        (Path(case.folder) / "processing.json").write_text(json.dumps(summary))
        progress(1.0, "Done")
        return summary

    monkeypatch.setattr(liverseg, "segment", segment)
    monkeypatch.setattr(pipeline, "process", process)
