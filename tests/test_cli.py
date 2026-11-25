"""The command line: listing models and predicting one case from files."""
import json

import pytest
import SimpleITK as sitk

from livernoduleclf import cli
from synthetic import blob_image, write_dicom_series


def test_models(models_dir, capsys):
    cli.main(["models", "--models-dir", str(models_dir)])
    printed = capsys.readouterr().out
    assert "imaging [provisional]\n  MRI radiomics" in printed and "sequences: pre, aphe" in printed
    assert "tabular\n  Clinical variables and imaging findings" in printed and "sequences: none (no images needed)" in printed


def test_predict_without_images(models_dir, tmp_path, capsys):
    values = tmp_path / "values.json"
    values.write_text(json.dumps({"age": 70, "lirads": "LR-4", "meld": 12}))
    cli.main(["predict", "--bundle", "tabular", "--models-dir", str(models_dir), "--clinical", str(values),
              "--out", str(tmp_path / "out"), "--threads", "2"])
    printed = capsys.readouterr().out
    assert "Probability of malignancy:" in printed and "Risk group:" in printed and "Research use only" in printed
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert result["inputs"] == {"age": 70, "lirads": "LR-4", "meld": 12} and 0 < result["probability"] < 1
    assert all((tmp_path / "out" / name).is_file() for name in ("probability.png", "waterfall.png", "report.pdf"))


def test_predict_with_images(models_dir, study, tmp_path, fast_pipeline, capsys):
    """`pre` comes from a DICOM series folder, `aphe` from a volume file, and a liver mask is passed through."""
    phantom = blob_image((48, 40, 12), (1.5, 1.25, 3.0), (-30.0, -20.0, 10.0), centre=(0.0, 0.0, 25.0), radius=8)
    write_dicom_series(tmp_path / "series", sitk.GetArrayFromImage(phantom)[None], phantom.GetSpacing(), phantom.GetOrigin(),
                       "t1_vibe_fs_tra_pre", 5, ["101500"])
    sitk.WriteImage(sitk.Cast(phantom > 500, sitk.sitkUInt8), str(tmp_path / "lesion.nii.gz"))
    sitk.WriteImage(sitk.Cast(phantom > 0, sitk.sitkUInt8), str(tmp_path / "liver.nii.gz"))
    (tmp_path / "values.json").write_text(json.dumps({"age": 58, "lirads": "LR-3"}))
    bundle_dir, out = models_dir / "imaging", tmp_path / "out"
    arguments = ["predict", "--bundle", str(bundle_dir), "--clinical", str(tmp_path / "values.json"), "--out", str(out),
                 "--image", f"pre={tmp_path / 'series'}", "--image", f"aphe={study / 'aphe.nii.gz'}", "--device", "cpu", "--threads", "2"]
    with pytest.raises(SystemExit, match="--source and --mask"):
        cli.main(arguments)
    cli.main(arguments + ["--source", "pre", "--mask", str(tmp_path / "lesion.nii.gz"), "--liver", f"pre={tmp_path / 'liver.nii.gz'}"])

    assert "Probability of malignancy:" in capsys.readouterr().out
    processing = json.loads((out / "processing.json").read_text())
    assert processing["liver"] == {"pre": str(tmp_path / "liver.nii.gz")} and set(processing["masks"]) == {"pre", "aphe"}
    converted = sitk.ReadImage(str(out / "volumes" / "pre.nii.gz"))
    assert converted.GetSize() == phantom.GetSize() and sorted(p.name for p in (out / "volumes").iterdir()) == ["pre.nii.gz"]
    assert (out / "result.json").is_file()
    with pytest.raises(SystemExit, match="SEQUENCE=PATH"):
        cli.main(arguments + ["--source", "pre", "--mask", "x", "--liver", "pre"])
