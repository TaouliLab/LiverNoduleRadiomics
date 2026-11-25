"""The app backend through its HTTP API, with synthetic models and volumes and stand-ins for the slow steps."""
import gzip
import threading
import time

import numpy as np
import pytest
import SimpleITK as sitk
from fastapi.testclient import TestClient

from conftest import BLOB_CENTRE
from livernoduleclf import clinical, io
from livernoduleclf.app.jobs import Runner, describe
from livernoduleclf.app.server import create_app
from synthetic import blob_image, write_dicom_series

TOKEN = "test-token"


@pytest.fixture
def client(models_dir, tmp_path, fast_pipeline):
    app = create_app(models_dir, tmp_path / "cases", token=TOKEN, device="cpu", threads=2)
    with TestClient(app, headers={"X-Token": TOKEN}) as client:
        client.work_dir = tmp_path / "cases"
        yield client


def finish(client, job: dict) -> dict:
    """Poll a job until it leaves the queue and stops running."""
    for _ in range(600):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def open_case(client, study, model="imaging") -> dict:
    """A case with the study's volumes listed and its sequences assigned; the lesion is drawn on `pre`."""
    client.post("/api/case", json={"model": model})
    assert finish(client, client.post("/api/case/scan", json={"folder": str(study)}).json())["state"] == "done"
    case = client.get("/api/case").json()
    mapping = {sequence: case["suggested"][sequence] for sequence in ("pre", "aphe")}
    response = client.post("/api/case/mapping", json={"mapping": mapping, "source": "pre"})
    assert response.status_code == 200
    assert finish(client, response.json()["jobs"]["liver"])["state"] == "done"
    return client.get("/api/case").json()


def blob_mask(study) -> tuple[sitk.Image, np.ndarray]:
    image = sitk.ReadImage(str(study / "pre.nii.gz"))
    return image, (sitk.GetArrayFromImage(image) > 500).astype(np.uint8)


def test_token_is_required(client):
    assert client.get("/").status_code == 200                                   # the page itself holds no data
    for headers in ({"X-Token": ""}, {"X-Token": "wrong"}):
        response = client.get("/api/models", headers=headers)
        assert response.status_code == 401 and "token" in response.json()["detail"]
    assert client.get("/api/session", headers={"X-Token": ""}).status_code == 401
    assert client.put("/api/case/mask", headers={"X-Token": ""}, content=b"x").status_code == 401
    assert client.get(f"/api/models?token={TOKEN}", headers={"X-Token": ""}).status_code == 200


def test_models(client):
    models = {model["name"]: model for model in client.get("/api/models").json()}
    assert set(models) == {"imaging", "tabular"}
    assert models["imaging"]["sequences"] == ["pre", "aphe"] and models["imaging"]["provisional"]
    assert models["tabular"]["sequences"] == [] and not models["tabular"]["provisional"]
    assert list(models) == ["imaging", "tabular"]                    # models that read images are listed first
    assert models["imaging"]["label"] == "MRI radiomics, clinical variables and imaging findings"
    assert models["tabular"]["label"] == "Clinical variables and imaging findings"
    assert models["tabular"]["inputs"] == {"clinical": 3, "semantic": 1}
    fields = {field["name"]: field for field in models["imaging"]["form"]}
    assert fields["fib4"]["derived_from"] == ["age", "ast", "alt", "platelets"] and fields["ast"]["needed_for"] == "FIB-4"
    assert client.get("/api/session").json()["sequences"]["hbp"] == "T1W hepatobiliary phase"


def test_browse(client, study):
    listing = client.get("/api/browse", params={"path": str(study.parent)}).json()
    assert study.name in listing["folders"] and listing["parent"] == str(study.parent.parent)
    assert client.get("/api/browse", params={"path": str(study)}).json()["files"] == 3
    missing = client.get("/api/browse", params={"path": str(study / "secret-name")})
    assert missing.status_code == 400 and "secret-name" not in missing.text


def test_volumes_and_voxels(client, study, tmp_path):
    case = open_case(client, study)
    assert [(v["id"], v["name"]) for v in case["volumes"]] == [("vol_001", "aphe"), ("vol_002", "hbp"), ("vol_003", "pre")]
    assert case["suggested"] == {"pre": "vol_003", "aphe": "vol_001", "hbp": "vol_002"}
    assert all("path" not in volume for volume in case["volumes"])
    assert client.get("/api/case/volumes/vol_003/thumbnail").content[:4] == b"\x89PNG"
    assert client.get("/api/case/volumes/vol_999").status_code == 404

    image = sitk.ReadImage(str(study / "pre.nii.gz"))
    header = client.get("/api/case/volumes/vol_003").json()
    assert header["size"] == [64, 48, 12] and header["spacing"] == [1.0, 2.0, 3.0] and header["dtype"] == "int16"
    assert header["origin"] == [32.0, -48.0, 0.0] and header["direction"] == [-1, 0, 0, 0, 1, 0, 0, 0, 1]
    assert header["window"][0] < header["window"][1] <= header["range"][1]
    response = client.get("/api/case/volumes/vol_003/voxels")
    assert response.headers["content-encoding"] == "gzip"
    voxels = np.frombuffer(response.content, "<i2").reshape(12, 48, 64)
    assert np.array_equal(voxels, sitk.GetArrayFromImage(image))

    scaled = sitk.GetArrayFromImage(sitk.ReadImage(str(study / "hbp.nrrd")))        # not whole numbers: sent as float32
    assert client.get("/api/case/volumes/vol_002").json()["dtype"] == "float32"
    assert np.array_equal(np.frombuffer(client.get("/api/case/volumes/vol_002/voxels").content, "<f4").reshape(scaled.shape), scaled)


def test_dicom_study_is_converted(client, tmp_path):
    phantom = blob_image((48, 40, 12), (1.5, 1.25, 3.0), (-30.0, -20.0, 10.0), centre=(0.0, 0.0, 25.0), radius=8)
    frame = sitk.GetArrayFromImage(phantom)[None]
    write_dicom_series(tmp_path / "study" / "1", frame, phantom.GetSpacing(), phantom.GetOrigin(), "Ax LAVA Pre", 4, ["091500"])
    write_dicom_series(tmp_path / "study" / "2", np.concatenate([frame, frame, frame]), phantom.GetSpacing(), phantom.GetOrigin(),
                       "Ax LAVA Multiphase", 5, ["091700", "091745", "092000"], manufacturer="GE MEDICAL SYSTEMS")
    client.post("/api/case", json={"model": "imaging"})
    done = finish(client, client.post("/api/case/scan", json={"folder": str(tmp_path / "study")}).json())
    assert done["state"] == "done"
    case = client.get("/api/case").json()
    assert [(v["name"], v["part"], v["time"]) for v in case["volumes"]] == [
        ("Ax LAVA Pre", "", "09:15:00"), ("Ax LAVA Multiphase", "1/3", "09:17:00"),
        ("Ax LAVA Multiphase", "2/3", "09:17:45"), ("Ax LAVA Multiphase", "3/3", "09:20:00")]
    assert case["suggested"] == {"pre": "vol_001", "aphe": "vol_002", "pvp": "vol_003", "tp": "vol_004"}
    assert case["step"] == "sequences" and client.get("/api/case/volumes/vol_002/thumbnail").content[:4] == b"\x89PNG"
    assert client.get("/api/case/volumes/vol_004").json()["size"] == [48, 40, 12]
    stored = sorted(p.name for p in (client.work_dir / case["id"] / "volumes").iterdir())
    assert stored == ["vol_001.nii.gz", "vol_002.nii.gz", "vol_003.nii.gz", "vol_004.nii.gz"]


def test_wide_integer_range_is_shifted(tmp_path):
    from livernoduleclf.app.case import encoded
    values = np.zeros((2, 3, 4), np.uint16)
    values[0, 0, 0], values[1, 2, 3] = 60000, 12
    sitk.WriteImage(sitk.GetImageFromArray(values), str(tmp_path / "wide.nrrd"))
    header, data = encoded(str(tmp_path / "wide.nrrd"))
    stored = np.frombuffer(gzip.decompress(data), "<i2").reshape(values.shape)
    assert header["dtype"] == "int16" and np.array_equal(stored + header["intercept"], values)


def test_mask_round_trip(client, study):
    case = open_case(client, study)
    assert not case["has_mask"] and client.get("/api/case/mask").status_code == 204
    image, labels = blob_mask(study)
    saved = client.put("/api/case/mask", content=gzip.compress(labels.tobytes()))
    assert saved.status_code == 200 and saved.json()["voxels"] == int(labels.sum())
    assert saved.json()["volume_ml"] == pytest.approx(labels.sum() * 6.0 / 1000)

    returned = np.frombuffer(client.get("/api/case/mask").content, np.uint8).reshape(labels.shape)
    assert np.array_equal(returned, labels)
    written = sitk.ReadImage(str(client.work_dir / case["id"] / "lesion.nii.gz"))
    assert written.GetSize() == image.GetSize() and written.GetPixelID() == sitk.sitkUInt8
    assert np.allclose(written.GetSpacing(), image.GetSpacing()) and np.allclose(written.GetOrigin(), image.GetOrigin())
    assert np.allclose(written.GetDirection(), image.GetDirection())
    assert np.array_equal(sitk.GetArrayFromImage(written), labels)
    assert np.allclose(io.centroid(io.read_mask(client.work_dir / case["id"] / "lesion.nii.gz")), BLOB_CENTRE, atol=1.5)

    wrong = client.put("/api/case/mask", content=gzip.compress(labels[:-1].tobytes()))
    assert wrong.status_code == 400 and "does not match" in wrong.json()["detail"]
    assert client.put("/api/case/mask", content=b"not gzip").status_code == 400


def test_process_job(client, study):
    case = open_case(client, study)
    assert client.post("/api/case/process").status_code == 400                   # nothing drawn yet
    _, labels = blob_mask(study)
    client.put("/api/case/mask", content=gzip.compress(labels.tobytes()))
    job = client.post("/api/case/process").json()
    assert job["kind"] == "process" and job["state"] in ("queued", "running", "done")
    done = finish(client, job)
    assert done["state"] == "done" and done["progress"] == 1.0 and done["message"] == "Done"
    assert client.get("/api/jobs/unknown").status_code == 404

    summary = client.get("/api/case/processing").json()
    assert summary["source"] == "pre" and summary["sequences"]["pre"] == {"origin": "drawn", "stage": "drawn by you", "flags": []}
    assert summary["sequences"]["aphe"]["stage"] == "aligned on the whole liver"
    assert summary["sequences"]["aphe"]["flags"] == ["liver truncated by the field of view"]
    assert client.get("/api/case").json()["processed"]

    drawn = np.frombuffer(client.get("/api/case/overlay/lesion/pre").content, np.uint8).reshape(labels.shape)
    assert np.array_equal(drawn, labels)                                         # back on the flipped native grid
    transferred = np.frombuffer(client.get("/api/case/overlay/lesion/aphe").content, np.uint8).reshape(20, 64, 48)
    aphe = sitk.ReadImage(str(study / "aphe.nii.gz"))
    centre = np.argwhere(transferred).mean(axis=0)[::-1]
    assert np.allclose(aphe.TransformContinuousIndexToPhysicalPoint(centre.tolist()), BLOB_CENTRE, atol=1.5)
    assert np.frombuffer(client.get("/api/case/overlay/liver/aphe").content, np.uint8).all()
    assert client.get("/api/case/overlay/lesion/hbp").status_code == 404

    client.put("/api/case/mask", content=gzip.compress(labels.tobytes()))        # a new mask invalidates the processing
    assert not client.get("/api/case").json()["processed"]


def test_drawing_on_an_additional_sequence(client, study):
    case = open_case(client, study)
    mapping = {**case["mapping"], "hbp": case["suggested"]["hbp"]}
    assigned = client.post("/api/case/mapping", json={"mapping": mapping, "source": "hbp"}).json()
    assert assigned["source"] == "hbp" and set(assigned["mapping"]) == {"pre", "aphe", "hbp"}
    assert finish(client, assigned["jobs"]["liver"])["state"] == "done"
    labels = (sitk.GetArrayFromImage(sitk.ReadImage(str(study / "hbp.nrrd"))) > 200).astype(np.uint8)
    assert client.put("/api/case/mask", content=gzip.compress(labels.tobytes())).json()["voxels"] == int(labels.sum())
    assert finish(client, client.post("/api/case/process").json())["state"] == "done"
    assert set(client.get("/api/case/processing").json()["sequences"]) == {"pre", "aphe"}       # both transferred
    for sequence, shape in (("pre", (12, 48, 64)), ("aphe", (20, 64, 48))):
        transferred = np.frombuffer(client.get(f"/api/case/overlay/lesion/{sequence}").content, np.uint8).reshape(shape)
        assert transferred.sum() > 0
    assert np.frombuffer(client.get("/api/case/overlay/liver/hbp").content, np.uint8).all()
    assert np.array_equal(np.frombuffer(client.get("/api/case/mask").content, np.uint8).reshape(labels.shape), labels)


def test_scan_errors_are_clean(client, tmp_path):
    empty = tmp_path / "patient-folder-name"
    empty.mkdir()
    client.post("/api/case", json={"model": "imaging"})
    failed = finish(client, client.post("/api/case/scan", json={"folder": str(empty)}).json())
    assert failed["state"] == "error" and failed["error"].startswith("No DICOM image series")
    missing = client.post("/api/case/scan", json={"folder": str(empty / "nowhere")})
    assert missing.status_code == 400 and "patient-folder-name" not in missing.text
    assert client.post("/api/case/mapping", json={"mapping": {}, "source": "pre"}).status_code == 400


def test_form_predict_result_export_new_case(client, study, tmp_path):
    case = open_case(client, study)
    _, labels = blob_mask(study)
    client.put("/api/case/mask", content=gzip.compress(labels.tobytes()))
    assert client.post("/api/case/predict", json={"values": {}}).status_code == 409        # not processed yet
    finish(client, client.post("/api/case/process").json())

    values = {"age": 61, "ast": 48, "alt": 36, "platelets": 140, "lirads": "LR-4", "etiology": None, "fib4": None}
    scores = client.post("/api/case/derive", json={"values": values}).json()
    assert scores["fib4"] == pytest.approx(clinical.fib4(61, 48, 36, 140)) and scores["meld"] is None

    result = client.post("/api/case/predict", json={"values": values}).json()
    assert 0.0 < result["probability"] < 1.0 and result["risk_group"] in ("low", "intermediate", "high")
    assert result["model"]["status"] == "provisional" and result["thresholds"] == {"rule_out": 0.2, "rule_in": 0.8}
    assert result["not_provided"] == [{"label": "Liver disease etiology", "handling": "missing"}]
    assert result["masks"]["aphe"]["flags"] == ["liver truncated by the field of view"]
    assert client.get("/api/case/result").json() == result
    assert client.get("/api/case/files/probability.png").content[:4] == b"\x89PNG"
    assert client.get("/api/case/files/waterfall.png").content[:4] == b"\x89PNG"
    assert client.get("/api/case/files/report.pdf").content[:4] == b"%PDF"
    assert client.get("/api/case/files/case.json").status_code == 404
    state = client.get("/api/case").json()
    assert state["step"] == "result" and state["has_result"] and state["values"]["age"] == 61

    exported = client.post("/api/case/export", json={"folder": str(tmp_path / "exports")}).json()["folder"]
    assert exported == str(tmp_path / "exports" / f"livernoduleclf_{case['id']}")
    names = {p.relative_to(exported).as_posix() for p in (tmp_path / "exports").rglob("*") if p.is_file()}
    assert {"result.json", "probability.png", "waterfall.png", "report.pdf", "lesion.nii.gz",
            "masks/pre_lesion.nii.gz", "masks/aphe_lesion.nii.gz"} <= names

    assert client.delete("/api/case").status_code == 200 and client.get("/api/case").json() is None
    assert (client.work_dir / case["id"] / "result.json").is_file()                  # the previous case stays on disk
    assert client.get("/api/case/result").status_code == 409


def test_model_without_images_and_resume(models_dir, tmp_path, fast_pipeline):
    app = create_app(models_dir, tmp_path / "cases", token=TOKEN, threads=2)
    with TestClient(app, headers={"X-Token": TOKEN}) as client:
        case = client.post("/api/case", json={"model": "tabular"}).json()
        assert client.post("/api/case", json={"model": "nonexistent"}).status_code == 400
        client.post("/api/case/step", json={"step": "form"})
        result = client.post("/api/case/predict", json={"values": {"age": 70, "lirads": "LR-3"}}).json()
        assert 0.0 < result["probability"] < 1.0
        assert {entry["label"] for entry in result["not_provided"]} == {"MELD 3.0", "Alcohol use"}
    restarted = create_app(models_dir, tmp_path / "cases", token=TOKEN, threads=2)       # e.g. the server was restarted
    with TestClient(restarted, headers={"X-Token": TOKEN}) as client:
        resumed = client.get("/api/case").json()
        assert resumed["id"] == case["id"] and resumed["step"] == "result" and resumed["has_result"]


def test_runner_serialises_heavy_jobs_and_cancels():
    runner, running, overlap, release = Runner(), [], [], threading.Event()

    def heavy(job):
        running.append(job.id)
        overlap.append(len(running))
        release.wait(5)
        job.report(0.5, "half way")
        running.remove(job.id)
        return "finished"

    first, second, third = (runner.start("heavy", heavy, heavy=True) for _ in range(3))
    third.cancel()
    release.set()
    for job in (first, second, third):
        assert job.finished.wait(5)
    assert (first.state, first.result, first.progress) == ("done", "finished", 1.0)
    assert second.state == "done" and third.state == "cancelled" and max(overlap) == 1

    failed = runner.start("light", lambda job: 1 / 0)
    assert failed.finished.wait(5) and failed.state == "error" and failed.error == "division by zero"
    waited = runner.start("light", lambda job: failed.state, after=failed)
    assert waited.finished.wait(5) and waited.result == "error"


def test_errors_are_described_without_paths():
    error = RuntimeError("liver segmentation failed:\nloading /data/studies/A1234567/pre.nii.gz\nCUDA out of memory")
    assert describe(error) == "liver segmentation failed: CUDA out of memory"
    assert describe(OSError("cannot read /data/studies/A1234567/pre.nii.gz")) == "cannot read [path]"
    assert describe(ValueError(r"bad file C:\Users\me\A1234567\x.dcm here")) == "bad file [path] here"
