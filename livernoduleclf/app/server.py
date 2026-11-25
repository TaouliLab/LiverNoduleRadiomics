"""FastAPI backend of the local app: a token-protected API over one open case, and the static front end.

The server binds to 127.0.0.1 and every `/api` route needs the session token, so other users of a shared
machine cannot reach the data. Slow work runs as background jobs that the page polls.
"""
from __future__ import annotations

import logging
import math
import os
import secrets
import shutil
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .. import SEQUENCES, __version__, clinical, dicom, liverseg, pipeline
from ..bundle import CLASSIFIERS, MODELS_DIR, Bundle, available
from . import limit_threads
from .case import STATE, STEPS, CaseFolder, encoded
from .jobs import Cancelled, Job, Runner, describe

log = logging.getLogger(__name__)
STATIC = Path(__file__).with_name("static")
DOWNLOADS = {"probability.png": "image/png", "waterfall.png": "image/png", "report.pdf": "application/pdf"}
STAGES = {"local": "aligned on the liver around the lesion", "rigid": "aligned on the whole liver",
          "identity": "placed by scanner coordinates only"}


class NewCase(BaseModel):
    model: str


class Step(BaseModel):
    step: str


class Folder(BaseModel):
    folder: str


class Mapping(BaseModel):
    mapping: dict[str, str]
    source: str


class Values(BaseModel):
    values: dict


def binary(data: bytes) -> Response:
    """Raw voxels that were gzip-compressed in a worker thread; the browser inflates them transparently."""
    return Response(data, media_type="application/octet-stream", headers={"Content-Encoding": "gzip"})


class Session:
    """What a running app holds: the model bundles, the open case and its background jobs."""

    def __init__(self, models_dir, work_dir, device: str, folds):
        self.models_dir, self.work_dir = Path(models_dir), Path(work_dir)
        self.device, self.folds = device, folds
        self.compute = liverseg.compute(device)                 # shown to the user: what liver segmentation runs on
        self.runner = Runner()
        self.jobs: dict[str, Job] = {}
        self.bundles: dict[str, Bundle] = {}
        self.case: CaseFolder | None = None
        self.work_dir.mkdir(parents=True, exist_ok=True)
        pointer = self.work_dir / "current"
        if pointer.is_file() and (self.work_dir / pointer.read_text().strip() / STATE).is_file():
            self.case = CaseFolder(self.work_dir / pointer.read_text().strip())      # resume after a restart

    # --- models -------------------------------------------------------------------------------------------
    def bundle(self, name: str) -> Bundle:
        if name not in self.bundles:
            self.bundles[name] = Bundle(self.models_dir / name)
        return self.bundles[name]

    def models(self) -> list[dict]:
        listed = []
        for name in available(self.models_dir):
            try:
                model = self.bundle(name)
            except (ValueError, KeyError, OSError):
                log.warning("skipping unreadable model bundle %s", name)
                continue
            status = str(model.manifest.get("status", ""))
            listed.append({"name": name, "title": model.title, "label": model.label, "classifier": model.classifier,
                           "inputs": model.inputs, "status": status, "provisional": "provisional" in status.lower(),
                           "sequences": model.sequences, "form": model.form()})
        # Models that read images first, then those with more kinds of input; classifiers of one input set stay together.
        return sorted(listed, key=lambda entry: (not entry["sequences"], -len(entry["inputs"]), entry["label"],
                                                 list(CLASSIFIERS.values()).index(entry["classifier"])
                                                 if entry["classifier"] in CLASSIFIERS.values() else 99))

    # --- the open case ------------------------------------------------------------------------------------
    def current(self) -> CaseFolder:
        if self.case is None:
            raise HTTPException(409, "No case is open.")
        return self.case

    def open(self, model: str) -> None:
        if model not in available(self.models_dir):
            raise HTTPException(400, "Unknown model.")
        self.close()
        self.case = CaseFolder.create(self.work_dir, model)
        (self.work_dir / "current").write_text(self.case.state["id"])

    def close(self) -> None:
        """Leave the open case on disk and forget it; its unfinished jobs are cancelled."""
        for job in self.jobs.values():
            job.cancel()
        self.jobs, self.case = {}, None
        (self.work_dir / "current").unlink(missing_ok=True)

    def summary(self) -> dict | None:
        if self.case is None:
            return None
        case, state = self.case, self.case.state
        return {"id": state["id"], "model": state["model"], "step": state["step"],
                "volumes": [{key: value for key, value in volume.items() if key != "path"} for volume in state["volumes"]],
                "suggested": state["suggested"], "mapping": state["mapping"], "source": state["source"],
                "has_mask": case.has_mask(), "processed": (case.folder / "processing.json").is_file(),
                "has_result": (case.folder / "result.json").is_file(), "values": state["values"],
                "jobs": {kind: job.snapshot() for kind, job in self.jobs.items()}}

    def scan(self, folder: str) -> Job:
        """Background job: list or convert the volumes of a study folder and propose the sequence assignment."""
        case, source = self.current(), Path(folder).expanduser()
        if not source.is_dir():
            raise HTTPException(400, "That folder does not exist.")
        for job in self.jobs.values():
            job.cancel()

        def work(job: Job) -> None:
            for name in ("volumes", "thumbnails", "liver"):
                shutil.rmtree(case.folder / name, ignore_errors=True)
            volumes = dicom.load(source, case.folder / "volumes", lambda fraction, message: job.report(0.9 * fraction, message))
            if not volumes:
                raise ValueError("No DICOM image series or volume files (.nii, .nii.gz, .nrrd) were found in that folder.")
            (case.folder / "thumbnails").mkdir()
            for count, volume in enumerate(volumes):
                job.report(0.9 + 0.1 * count / len(volumes), "Preparing previews")
                try:
                    (case.folder / "thumbnails" / f"{volume.id}.png").write_bytes(dicom.thumbnail(volume.path))
                except (RuntimeError, ValueError):          # the volume stays selectable without a preview
                    log.warning("no preview for %s", volume.id)
            case.clear_results()
            case.update(volumes=[{**asdict(volume), "path": str(volume.path)} for volume in volumes],
                        suggested=dicom.suggest(volumes), mapping={}, source=None, liver={}, mask=None, step="sequences")

        self.jobs = {"scan": self.runner.start("scan", work, after=self.jobs.get("scan"))}
        return self.jobs["scan"]

    def assign(self, mapping: dict, source: str) -> None:
        """Fix which volume is which sequence and start segmenting the liver on them in the background."""
        case = self.current()
        needed = list(dict.fromkeys(self.bundle(case.state["model"]).sequences + [source]))
        known = {volume["id"] for volume in case.state["volumes"]}
        if source not in SEQUENCES or any(mapping.get(sequence) not in known for sequence in needed):
            raise HTTPException(400, "Assign a volume to every required sequence and to the sequence to draw on.")
        mapping = {sequence: mapping[sequence] for sequence in needed}
        if mapping != case.state["mapping"] or source != case.state["source"]:
            self._stop_processing()
            case.clear_results()
        case.update(mapping=mapping, source=source)

        def work(job: Job) -> None:
            missing = {v: case.volume(v)["path"] for v in dict.fromkeys(mapping.values()) if v not in case.state["liver"]}
            if not missing:
                return
            job.report(0.05, f"Segmenting the liver on {len(missing)} volume(s)")
            try:
                masks = liverseg.segment(missing, case.folder / "liver", self.device, self.folds, cancel=job.cancel_event,
                                         progress=job.show)
            except liverseg.Stopped:
                raise Cancelled() from None
            job.report(0.95, "Liver segmentation finished")          # a cancelled job stops here, before its result is kept
            case.update(liver={**case.state["liver"], **{v: str(path) for v, path in masks.items()}})

        self.jobs["liver"] = self.runner.start("liver", work, heavy=True, after=self.jobs.get("liver"))

    def _stop_processing(self) -> None:
        if "process" in self.jobs:
            self.jobs["process"].cancel()

    def draw(self, body: bytes) -> dict:
        """Store a new lesion mask; whatever was computed from the previous one no longer applies."""
        case = self.current()
        if not case.state["mapping"]:
            raise HTTPException(409, "Assign the sequences before drawing.")
        self._stop_processing()
        try:
            return case.write_mask(body)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None

    def process(self) -> Job:
        """Background job: transfer the lesion to every required sequence and extract its features."""
        case = self.current()
        if not case.has_mask():
            raise HTTPException(400, "Draw the lesion before processing.")
        running = self.jobs.get("process")
        if running and not running.finished.is_set() and not running.cancelled:
            return running
        model = self.bundle(case.state["model"])

        def work(job: Job) -> None:
            case.clear_results()
            liver = {s: case.state["liver"][v] for s, v in case.state["mapping"].items() if v in case.state["liver"]}
            try:
                pipeline.process(case.pipeline_case(), model, self.device, self.folds, liver, progress=job.report,
                                 cancel=job.cancel_event)
            except liverseg.Stopped:
                case.clear_results()
                raise Cancelled() from None
            except Cancelled:
                case.clear_results()
                raise

        # Heavy jobs run one at a time, so this also waits for a cancelled run that is still winding down.
        self.jobs["process"] = self.runner.start("process", work, heavy=True, after=self.jobs.get("liver"))
        return self.jobs["process"]

    def processing(self) -> dict:
        """What the review screen shows for each sequence: how its mask was obtained and any warnings."""
        summary = self.current().processing()
        if summary is None:
            raise HTTPException(409, "The images have not been processed yet.")
        return {"source": summary["source"], "sequences": {
            sequence: {"origin": entry["origin"], "stage": STAGES.get(entry.get("stage"), "drawn by you"),
                       "flags": entry.get("flags", [])} for sequence, entry in summary["masks"].items()}}

    def predict(self, values: dict) -> dict:
        case = self.current()
        model, processing = self.bundle(case.state["model"]), case.processing()
        if model.sequences and processing is None:
            raise HTTPException(409, "Process the images before calculating the risk.")
        prediction = pipeline.predict(model, values, (processing or {}).get("features"))
        pipeline.save(case.folder, model, values, prediction, processing)
        case.update(values=values, step="result")
        return self.result()

    def result(self) -> dict:
        case = self.current()
        stored = case.result()
        if stored is None:
            raise HTTPException(409, "There is no result yet.")
        not_provided = {}
        for column in self.bundle(case.state["model"]).tabular_columns:
            value = stored["model_values"].get(column)
            if column in stored["imputed"] or value is None or math.isnan(value):
                label = clinical.BY_NAME[column.split("=")[0]].label
                not_provided[label] = "estimated" if column in stored["imputed"] else "missing"
        model = self.bundle(case.state["model"])
        return {"probability": stored["probability"], "risk_group": stored["risk_group"],
                "thresholds": stored["thresholds"] or {}, "created": stored["created"],
                "model": {**stored["model"], "label": model.label, "classifier": model.classifier},
                "not_provided": [{"label": label, "handling": handling} for label, handling in not_provided.items()],
                "masks": {s: {"origin": m["origin"], "flags": m.get("flags", [])} for s, m in stored["masks"].items()},
                "folder": str(case.folder)}


def derived_scores(values: dict) -> dict:
    """Scores computed from their component inputs alone, for the live preview in the form."""
    coded = {v.name: clinical.to_code(v, values.get(v.name)) for v in clinical.VARIABLES if v.name not in clinical.DERIVATIONS}
    table = clinical.derive(pd.DataFrame([coded]))
    return {name: None if pd.isna(table[name][0]) else float(table[name][0]) for name in clinical.DERIVATIONS}


def browse(path: str | None) -> dict:
    """Sub-folders of a folder on this machine, for the folder chooser."""
    folder = Path(path).expanduser() if path else Path.home()
    try:
        with os.scandir(folder) as entries:
            entries = [entry for entry in entries if not entry.name.startswith(".")]
            folders = sorted((entry.name for entry in entries if entry.is_dir()), key=str.lower)
            files = sum(entry.is_file() for entry in entries)
    except OSError:
        raise HTTPException(400, "That folder cannot be opened.") from None
    folder = folder.resolve()
    return {"path": str(folder), "parent": None if folder.parent == folder else str(folder.parent),
            "folders": folders, "files": files}


def create_app(models_dir=MODELS_DIR, work_dir=None, token: str | None = None, device: str = "auto", folds=None,
               threads: int | None = None) -> FastAPI:
    """The app. `folds` selects LiverSegMRI ensemble members (default: all five on a GPU, one on a CPU)."""
    limit_threads(threads)
    session = Session(models_dir, work_dir or Path.home() / "livernoduleclf_cases", device, folds)
    app = FastAPI(title="livernoduleclf", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = token or secrets.token_urlsafe(16)
    app.state.session = session

    def authorised(request: Request) -> None:
        given = request.headers.get("x-token") or request.query_params.get("token") or ""
        if not secrets.compare_digest(given.encode(), app.state.token.encode()):
            raise HTTPException(401, "Missing or wrong session token. Open the address printed in the terminal.")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        try:
            response = await call_next(request)
        except Exception as error:                      # never a stack trace in the page
            log.exception("request failed")
            return JSONResponse({"detail": describe(error)}, status_code=500)
        response.headers["Cache-Control"] = "no-store"
        return response

    api = APIRouter(prefix="/api", dependencies=[Depends(authorised)])

    @api.get("/session")
    def get_session():
        return {"version": __version__, "sequences": SEQUENCES, "models": session.models(), "case": session.summary(),
                "compute": session.compute}

    @api.get("/models")
    def get_models():
        return session.models()

    @api.get("/browse")
    def get_browse(path: str | None = None):
        return browse(path)

    @api.get("/case")
    def get_case():
        return session.summary()

    @api.post("/case")
    def new_case(body: NewCase):
        session.open(body.model)
        return session.summary()

    @api.delete("/case")
    def close_case():
        session.close()

    @api.post("/case/step")
    def set_step(body: Step):
        if body.step not in STEPS:
            raise HTTPException(400, "Unknown step.")
        session.current().update(step=body.step)

    @api.post("/case/scan")
    def scan(body: Folder):
        return session.scan(body.folder).snapshot()

    @api.get("/jobs/{identifier}")
    def get_job(identifier: str):
        if identifier not in session.runner.jobs:
            raise HTTPException(404, "Unknown job.")
        return session.runner.jobs[identifier].snapshot()

    @api.post("/jobs/{identifier}/cancel")
    def cancel_job(identifier: str):
        if identifier not in session.runner.jobs:
            raise HTTPException(404, "Unknown job.")
        session.runner.jobs[identifier].cancel()

    def volume_path(identifier: str) -> str:
        try:
            return session.current().volume(identifier)["path"]
        except StopIteration:
            raise HTTPException(404, "Unknown volume.") from None

    @api.get("/case/volumes/{identifier}/thumbnail")
    def get_thumbnail(identifier: str):
        volume_path(identifier)
        file = session.current().folder / "thumbnails" / f"{identifier}.png"
        if not file.is_file():
            raise HTTPException(404, "No preview for this volume.")
        return FileResponse(file, media_type="image/png")

    @api.get("/case/volumes/{identifier}")
    def get_volume(identifier: str):
        return encoded(volume_path(identifier))[0]

    @api.get("/case/volumes/{identifier}/voxels")
    def get_voxels(identifier: str):
        return binary(encoded(volume_path(identifier))[1])

    @api.post("/case/mapping")
    def set_mapping(body: Mapping):
        session.assign(body.mapping, body.source)
        return session.summary()

    @api.get("/case/mask")
    def get_mask():
        data = session.current().mask_bytes()
        return Response(status_code=204) if data is None else binary(data)

    @api.put("/case/mask")
    async def put_mask(request: Request):
        return await run_in_threadpool(session.draw, await request.body())

    @api.post("/case/process")
    def process():
        return session.process().snapshot()

    @api.get("/case/processing")
    def get_processing():
        return session.processing()

    @api.get("/case/overlay/{kind}/{sequence}")
    def get_overlay(kind: str, sequence: str):
        processing = session.current().processing() or {}
        if kind not in ("lesion", "liver") or sequence not in processing.get("masks" if kind == "lesion" else "liver", {}):
            raise HTTPException(404, "No such mask.")
        return binary(session.current().overlay_bytes(kind, sequence))

    @api.post("/case/derive")
    def derive(body: Values):
        return derived_scores(body.values)

    @api.post("/case/predict")
    def predict(body: Values):
        return session.predict(body.values)

    @api.get("/case/result")
    def get_result():
        return session.result()

    @api.get("/case/files/{name}")
    def get_file(name: str):
        file = session.current().folder / name
        if name not in DOWNLOADS or not file.is_file():
            raise HTTPException(404, "No such file.")
        return FileResponse(file, media_type=DOWNLOADS[name])

    @api.post("/case/export")
    def export(body: Folder):
        try:
            return {"folder": str(session.current().export(body.folder))}
        except OSError:
            raise HTTPException(400, "The results could not be written to that folder.") from None

    app.include_router(api)
    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
