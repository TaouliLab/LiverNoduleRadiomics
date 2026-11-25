"""One case on disk: a folder with a neutral generated name that holds the state file, converted volumes,
masks and results. The viewer's data transport (voxels out, label maps in and out) is here too."""
from __future__ import annotations

import gzip
import json
import secrets
import shutil
import threading
import zlib
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .. import io, pipeline

STATE = "case.json"
STEPS = ("case", "sequences", "segment", "process", "form", "result")
RESULT_FILES = ("result.json", "probability.png", "waterfall.png", "report.pdf", "processing.json")


def native(path) -> sitk.Image:
    """A volume on the grid the viewer draws on: the file's own voxel grid, or the canonical LPS grid
    when the file's slices are not axial."""
    image = sitk.ReadImage(str(path))
    slice_axis = np.abs(np.array(image.GetDirection()).reshape(3, 3)[:, 2])
    return image if slice_axis.argmax() == 2 else io.canonical(image)


@lru_cache(maxsize=8)
def encoded(path: str) -> tuple[dict, bytes]:
    """Geometry header and gzip-compressed voxels of a volume, as the viewer receives them.

    Voxels are little-endian in (z, y, x) order: int16 when the values are whole numbers spanning at most
    16 bits (shifted by `intercept` when they do not fit as they are), float32 otherwise."""
    image = native(path)
    values = sitk.GetArrayFromImage(image)
    low, high = float(values.min()), float(values.max())
    whole = np.issubdtype(values.dtype, np.integer) or bool(np.all(values == np.rint(values)))
    if whole and high - low <= 65535:
        intercept = 0.0 if low >= -32768 and high <= 32767 else low + 32768.0
        stored = (values - intercept).astype("<i2")
    else:
        intercept, stored = 0.0, values.astype("<f4")
    window = np.percentile(values[::2, ::2, ::2], (0.5, 99.5))
    header = {"size": image.GetSize(), "spacing": image.GetSpacing(), "origin": image.GetOrigin(),
              "direction": image.GetDirection(), "dtype": "int16" if stored.dtype.itemsize == 2 else "float32",
              "intercept": intercept, "window": [float(window[0]), float(window[1])], "range": [low, high]}
    return header, gzip.compress(stored.tobytes(), compresslevel=1)


class CaseFolder:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.state = json.loads((self.folder / STATE).read_text())
        self._lock = threading.Lock()

    @classmethod
    def create(cls, work_dir, model: str) -> CaseFolder:
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        folder = Path(work_dir) / name
        folder.mkdir(parents=True)
        state = {"id": name, "created": datetime.now().isoformat(timespec="seconds"), "model": model, "step": "case",
                 "volumes": [], "suggested": {}, "mapping": {}, "source": None, "liver": {}, "mask": None, "values": {}}
        (folder / STATE).write_text(json.dumps(state, indent=1))
        return cls(folder)

    def update(self, **changes) -> None:
        with self._lock:
            self.state.update(changes)
            draft = self.folder / (STATE + ".tmp")
            draft.write_text(json.dumps(self.state, indent=1))
            draft.replace(self.folder / STATE)

    # --- volumes ------------------------------------------------------------------------------------------
    def volume(self, identifier: str) -> dict:
        return next(v for v in self.state["volumes"] if v["id"] == identifier)

    def drawn_on(self) -> dict:
        """The volume of the sequence the lesion is drawn on."""
        return self.volume(self.state["mapping"][self.state["source"]])

    def pipeline_case(self) -> pipeline.Case:
        volumes = {sequence: Path(self.volume(v)["path"]) for sequence, v in self.state["mapping"].items()}
        return pipeline.Case(self.folder, volumes, self.state["source"], self.folder / "lesion.nii.gz")

    # --- masks --------------------------------------------------------------------------------------------
    def write_mask(self, body: bytes) -> dict:
        """Store the drawn label map (gzip of uint8 voxels in z, y, x order) as NIfTI on the volume's grid."""
        volume = self.drawn_on()
        reference = native(volume["path"])
        count = int(np.prod(reference.GetSize()))
        try:
            data = zlib.decompressobj(wbits=31).decompress(body, count + 1)
        except zlib.error:
            data = b""
        if len(data) != count:
            raise ValueError("The mask does not match the volume it was drawn on.")
        labels = (np.frombuffer(data, np.uint8).reshape(reference.GetSize()[::-1]) > 0).astype(np.uint8)
        mask = io.like(labels, reference)
        io.write(mask, self.folder / "lesion.nii.gz")
        self.clear_results()
        self.update(mask={"volume": volume["id"], "voxels": int(labels.sum())})
        return {"voxels": int(labels.sum()), "volume_ml": io.volume_ml(mask)}

    def has_mask(self) -> bool:
        mask, state = self.state.get("mask"), self.state
        return bool(mask and mask["voxels"] and mask["volume"] == state["mapping"].get(state["source"]))

    def mask_bytes(self) -> bytes | None:
        """The drawn label map, gzip-compressed, if there is one for the current drawing volume."""
        if not self.has_mask():
            return None
        return gzip.compress(sitk.GetArrayFromImage(sitk.ReadImage(str(self.folder / "lesion.nii.gz"))).tobytes(), 1)

    def overlay_bytes(self, kind: str, sequence: str) -> bytes:
        """A processed mask ("lesion" or "liver") of one sequence on the grid of the volume shown for it."""
        processing = self.processing()
        path = processing["masks"][sequence]["path"] if kind == "lesion" else processing["liver"][sequence]
        reference = native(self.volume(self.state["mapping"][sequence])["path"])
        return gzip.compress(io.array(io.on_grid(io.read_mask(path), reference)).tobytes(), 1)

    # --- results ------------------------------------------------------------------------------------------
    def processing(self) -> dict | None:
        file = self.folder / "processing.json"
        return json.loads(file.read_text()) if file.is_file() else None

    def result(self) -> dict | None:
        file = self.folder / "result.json"
        return json.loads(file.read_text()) if file.is_file() else None

    def clear_results(self) -> None:
        """Drop what was computed from the previous mask or sequence assignment."""
        for name in RESULT_FILES:
            (self.folder / name).unlink(missing_ok=True)
        shutil.rmtree(self.folder / "masks", ignore_errors=True)

    def export(self, destination) -> Path:
        """Copy result files, report and masks into `<destination>/livernoduleclf_<case id>`."""
        target = Path(destination).expanduser() / f"livernoduleclf_{self.state['id']}"
        target.mkdir(parents=True, exist_ok=True)
        files = [self.folder / name for name in RESULT_FILES + ("lesion.nii.gz",)]
        files += sorted(self.folder.glob("masks/*.nii.gz")) + sorted(self.folder.glob("liver/*.nii.gz"))
        for file in files:
            if file.is_file():
                (target / file.relative_to(self.folder)).parent.mkdir(exist_ok=True)
                shutil.copy2(file, target / file.relative_to(self.folder))
        return target
