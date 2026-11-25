"""DICOM study folders as selectable 3D volumes.

`scan` groups the image files of a folder into series from their headers, `convert` turns series into
NIfTI volumes with dcm2niix, and `suggest` proposes which volume is which MRI sequence. Only technical
header fields are read and converted files get neutral names, so no patient identifier is carried over.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import SEQUENCES, io

VOLUME_EXTENSIONS = (".nii.gz", ".nii", ".nrrd")
HEADER_TAGS = ["SOPClassUID", "SeriesInstanceUID", "Modality", "SeriesDescription", "ProtocolName", "SeriesNumber",
               "SeriesTime", "AcquisitionTime", "ImageType", "Rows", "Columns", "SliceThickness", "RepetitionTime",
               "EchoTime", "FlipAngle", "ContrastBolusAgent", "ContrastBolusRoute", "ContrastBolusVolume",
               "ContrastBolusStartTime"]
NOT_IMAGES = {"SR", "PR", "KO", "SEG", "DOC", "RTSTRUCT", "RTPLAN", "RTDOSE"}
SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"      # also the prefix of its multi-frame variants
LOCALIZER = re.compile(r"\b(locali[sz]er|scout|survey|loc|(3|tri) ?plane)\b")


@dataclass
class Series:
    """One DICOM series as found on disk."""
    uid: str
    description: str = ""
    modality: str = ""
    number: int | None = None
    time: str = ""                  # earliest acquisition time (series time if absent), HH:MM:SS
    times: list = field(default_factory=list)      # distinct acquisition times, sorted
    rows: int = 0
    columns: int = 0
    slice_thickness: float | None = None
    repetition_time: float | None = None           # ms
    echo_time: float | None = None                 # ms
    flip_angle: float | None = None
    contrast: dict = field(default_factory=dict)   # contrast agent fields that are filled in
    image_type: tuple = ()
    files: list = field(default_factory=list)


@dataclass
class Volume:
    """One 3D image the user can assign to a sequence."""
    id: str                         # neutral identifier, e.g. "vol_001"
    path: Path
    name: str                       # series description, or the file stem of an already-converted volume
    part: str = ""                  # what tells it apart within its series: "2/3" (phase), "b800", "e2"
    size: tuple = ()                # voxels (x, y, z)
    spacing: tuple = ()             # mm
    time: str = ""                  # acquisition time HH:MM:SS, "" when unknown
    meta: dict = field(default_factory=dict)       # series_number, echo_time and repetition_time (ms), flip_angle,
                                                   # b_value, image_type, contrast


def _quiet(fraction: float, message: str) -> None:
    pass


def _number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clock(value) -> str:
    """DICOM (HHMMSS.ffffff) or BIDS (HH:MM:SS.ffffff) time as HH:MM:SS; "" when absent or malformed."""
    digits = re.sub(r"\D", "", str(value or "").split(".")[0])
    return f"{digits[:2]}:{digits[2:4]}:{digits[4:6]}" if len(digits) >= 6 else ""


def _seconds(clock: str) -> int | None:
    if not clock:
        return None
    hours, minutes, seconds = map(int, clock.split(":"))
    return hours * 3600 + minutes * 60 + seconds


def _later(clock: str, seconds: float) -> str:
    total = _seconds(clock) + int(round(seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _words(text) -> str:
    """Lower-case text with punctuation turned into spaces, so keywords can be matched as whole words."""
    return re.sub(r"[^a-z0-9*]+", " ", str(text).lower()).strip()


# --- scanning --------------------------------------------------------------------------------------------
def scan(folder, progress=_quiet) -> list[Series]:
    """Image series under `folder` (searched recursively, any file extension), in series-number order.

    Reports, structured objects, secondary captures and localizers are left out."""
    import pydicom

    paths = sorted(os.path.join(root, name) for root, _, names in os.walk(folder) for name in names)
    found: dict[str, Series] = {}
    for count, path in enumerate(paths):
        if count % 100 == 0:
            progress(count / len(paths), f"Reading headers: {count} of {len(paths)} files")
        try:
            header = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=HEADER_TAGS)
        except Exception:                               # not DICOM, truncated or unreadable
            continue
        uid = header.get("SeriesInstanceUID")
        if (not uid or "Rows" not in header or header.get("Modality") in NOT_IMAGES
                or str(header.get("SOPClassUID", "")).startswith(SECONDARY_CAPTURE)):
            continue
        if uid not in found:
            kinds = header.get("ImageType") or []
            agent = {name[13:].lower(): str(header.get(name)) for name in HEADER_TAGS
                     if name.startswith("ContrastBolus") and header.get(name) not in (None, "")}
            number = _number(header.get("SeriesNumber"))
            found[uid] = Series(
                uid=str(uid), description=str(header.get("SeriesDescription") or header.get("ProtocolName") or ""),
                modality=str(header.get("Modality") or ""), number=None if number is None else int(number),
                time=_clock(header.get("SeriesTime")), rows=int(header.Rows), columns=int(header.get("Columns") or 0),
                slice_thickness=_number(header.get("SliceThickness")),
                repetition_time=_number(header.get("RepetitionTime")), echo_time=_number(header.get("EchoTime")),
                flip_angle=_number(header.get("FlipAngle")), contrast=agent,
                image_type=tuple([kinds] if isinstance(kinds, str) else map(str, kinds)))
        series = found[uid]
        series.files.append(Path(path))
        time = _clock(header.get("AcquisitionTime"))
        if time and time not in series.times:
            series.times.append(time)

    kept = [s for s in found.values()
            if "LOCALIZER" not in s.image_type and not LOCALIZER.search(_words(s.description))]
    for series in kept:
        series.times.sort()
        series.time = series.times[0] if series.times else series.time
    progress(1.0, f"Found {len(kept)} image series")
    return sorted(kept, key=lambda s: (s.number is None, s.number or 0, s.time))


# --- conversion ------------------------------------------------------------------------------------------
def _link(source: Path, target: Path) -> None:
    try:
        os.symlink(source.resolve(), target)
    except OSError:                                     # e.g. Windows without the symlink privilege
        shutil.copyfile(source, target)


def _dcm2niix(links: Path, out: Path) -> list[tuple]:
    """(image, sidecar fields, b-values, file suffix) for every file dcm2niix makes of one series; [] if it fails."""
    import dcm2niix

    done = subprocess.run([dcm2niix.bin, "-b", "y", "-ba", "y", "-z", "n", "-f", "v", "-o", str(out), str(links)],
                          capture_output=True, text=True)
    results = []
    for file in sorted(out.glob("*.nii")) if done.returncode == 0 else []:
        sidecar, b_values = file.with_suffix(".json"), file.with_suffix(".bval")
        try:
            image = sitk.ReadImage(str(file))
        except RuntimeError:        # e.g. a sheared grid that ITK refuses; the SimpleITK reader gets a chance instead
            continue
        results.append((image, json.loads(sidecar.read_text()) if sidecar.is_file() else {},
                        [float(b) for b in b_values.read_text().split()] if b_values.is_file() else [],
                        file.stem[1:].strip("_")))
    return results


def _simpleitk(links: Path) -> list[tuple]:
    """The series as one volume with SimpleITK's reader: the fallback when dcm2niix cannot convert it."""
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(links))
    try:
        image = sitk.ReadImage(files[0] if len(files) == 1 else list(files))
    except (RuntimeError, IndexError):
        return []
    for key in image.GetMetaDataKeys():                 # a single-file read carries every DICOM tag along
        image.EraseMetaData(key)
    return [(image, {}, [], "")]


def convert(series_list, out_dir, progress=_quiet) -> list[Volume]:
    """Convert series to `<out_dir>/vol_NNN.nii.gz` on canonical LPS grids.

    One series can give several volumes (dynamic phases, echoes, b-values); a 4D result is split into its
    3D frames. Series that cannot be read as 3D images are skipped."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    volumes = []
    for position, series in enumerate(series_list):
        progress(position / len(series_list), f"Converting series {position + 1} of {len(series_list)}")
        with tempfile.TemporaryDirectory(dir=out_dir) as work:
            links, raw = Path(work, "in"), Path(work, "out")
            links.mkdir()
            raw.mkdir()
            for index, file in enumerate(series.files):
                _link(Path(file), links / f"{index:06d}.dcm")
            for image, sidecar, b_values, suffix in _dcm2niix(links, raw) or _simpleitk(links):
                if image.GetDimension() not in (3, 4) or image.GetNumberOfComponentsPerPixel() != 1:
                    continue                            # single slices and colour images are not volumes to choose
                frames = image.GetSize()[3] if image.GetDimension() == 4 else 1
                start = _clock(sidecar.get("AcquisitionTime")) or series.time
                echo = _number(sidecar.get("EchoTime"))
                repetition = _number(sidecar.get("RepetitionTimeExcitation", sidecar.get("RepetitionTime")))
                for frame in range(frames):
                    b_value = b_values[frame] if len(b_values) == frames else None
                    if len(series.times) == frames:
                        time = series.times[frame]
                    elif frames > 1 and start:          # frame spacing of a 4D file is the time between volumes
                        time = _later(start, frame * image.GetSpacing()[3])
                    else:
                        time = start
                    part = [suffix] if suffix else []
                    if b_value is not None or frames > 1:
                        part.append(f"{frame + 1}/{frames}" if b_value is None else f"b{b_value:g}")
                    meta = {"series_number": series.number, "modality": series.modality,
                            "echo_time": series.echo_time if echo is None else echo * 1000.0,
                            "repetition_time": series.repetition_time if repetition is None else repetition * 1000.0,
                            "flip_angle": series.flip_angle, "b_value": b_value,
                            "image_type": list(sidecar.get("ImageType") or series.image_type),
                            "contrast": series.contrast}
                    canonical = io.canonical(image[:, :, :, frame] if image.GetDimension() == 4 else image)
                    identifier = f"vol_{len(volumes) + 1:03d}"
                    volumes.append(Volume(
                        id=identifier, path=io.write(canonical, out_dir / f"{identifier}.nii.gz"),
                        name=series.description, part=" ".join(part), size=canonical.GetSize(),
                        spacing=canonical.GetSpacing(), time=time,
                        meta={key: value for key, value in meta.items() if value not in (None, [], {}, "")}))
    progress(1.0, f"Converted {len(volumes)} volume(s)")
    return volumes


def volume_files(folder) -> list[Volume]:
    """Already-converted volumes: the .nii, .nii.gz and .nrrd files directly in `folder`, named by file stem.

    Segmentations (.seg.nrrd) and files that are not scalar 3D images are left out."""
    volumes = []
    for file in sorted(Path(folder).iterdir()):
        extension = next((e for e in VOLUME_EXTENSIONS if file.name.lower().endswith(e)), None)
        if not extension or not file.is_file() or file.name.lower().endswith(".seg.nrrd"):
            continue
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(file))
        try:
            reader.ReadImageInformation()
        except RuntimeError:
            continue
        if reader.GetDimension() == 3 and reader.GetNumberOfComponents() == 1:
            volumes.append(Volume(id=f"vol_{len(volumes) + 1:03d}", path=file, name=file.name[:-len(extension)],
                                  size=reader.GetSize(), spacing=reader.GetSpacing()))
    return volumes


def load(folder, out_dir, progress=_quiet) -> list[Volume]:
    """Volumes of a study folder: its already-converted volume files if it has any directly inside,
    otherwise its DICOM series converted into `out_dir`."""
    volumes = volume_files(folder)
    if volumes:
        progress(1.0, f"Found {len(volumes)} volume file(s)")
        return volumes
    series = scan(folder, lambda fraction, message: progress(0.5 * fraction, message))
    return convert(series, out_dir, lambda fraction, message: progress(0.5 + 0.5 * fraction, message))


def thumbnail(path, size: int = 160) -> bytes:
    """PNG of the middle axial slice, windowed between robust percentiles, at most `size` pixels on a side."""
    from PIL import Image

    image = io.read_image(path)
    middle = io.array(image)[image.GetSize()[2] // 2]
    low, high = np.percentile(middle, (1, 99.5))
    gray = np.clip((middle - low) / max(high - low, 1e-6), 0, 1) * 255
    width, height = middle.shape[1] * image.GetSpacing()[0], middle.shape[0] * image.GetSpacing()[1]   # mm
    scale = size / max(width, height)
    picture = Image.fromarray(gray.astype(np.uint8)).resize(
        (max(1, round(width * scale)), max(1, round(height * scale))), Image.BILINEAR)
    buffer = BytesIO()
    picture.save(buffer, "PNG")
    return buffer.getvalue()


# --- which volume is which sequence ------------------------------------------------------------------
DYNAMIC = ("pre", "aphe", "pvp", "tp", "hbp")
PHASE_NAMES = {     # checked in this order, so that "late arterial" is arterial
    "hbp": r"\b(hbp|hepatobiliary|hepatocyte|(hb|hep) phase)\b",
    "aphe": r"\b(art|arterial|aphe)\b",
    "pvp": r"\b(pv|pvp|portal|portovenous|venous|ven)\b",
    "tp": r"\b(transitional|delay|delayed|late|equilibrium)\b",
    "pre": r"\b(pre|precontrast|unenhanced|non ?contrast|native?|without)\b",
}
T1_GRADIENT_ECHO = r"\b(lava|e?thrive|vibe|starvibe|m?dixon|disco|flash|fl3d|l?spgr|fspgr|twist|quick3d|dyn|dynamic)\b"
UNSUITABLE = r"\b(sub|subtraction|mip|mpr|map|t1map|pdff|ff|r2|cor|coronal|sag|sagittal|mrcp)\b"


def _phase(text: str) -> str | None:
    """Dynamic phase named in a series description: a delay such as "70s" or "20 min", or a keyword."""
    delay = re.search(r"\b(\d+) ?(s|sec|secs|seconds|m|min|mins|minutes)\b", text)
    if delay:
        seconds = float(delay[1]) * (60 if delay[2].startswith("m") else 1)
        return "aphe" if seconds <= 45 else "pvp" if seconds <= 120 else "tp" if seconds < 600 else "hbp"
    return next((phase for phase, pattern in PHASE_NAMES.items() if re.search(pattern, text)), None)


def _traits(volume: Volume) -> set:
    """Coarse content labels of a volume, from its description and DICOM image type."""
    text, kinds = _words(volume.name), {str(kind).upper() for kind in volume.meta.get("image_type", [])}
    traits = set()
    if re.search(r"\b(in ?phase|ip)\b|\bin$", text) or kinds & {"IN_PHASE", "IP"}:
        traits.add("in")
    if re.search(r"\b(opp(osed)?( ?phase)?|out ?(of ?)?phase|oop|op)\b", text) or kinds & {"OUT_PHASE", "OPP_PHASE", "OP"}:
        traits.add("out")
    if re.search(r"\b(dual( echo)?|in (and )?(opp|out)|(opp|out) (and )?in)\b", text):
        traits |= {"in", "out"}
    if re.search(r"^fat\b|\b(f|fat)$", text) or kinds & {"FAT", "F"}:        # Dixon fat image, not "fat sat"
        traits.add("fat")
    if re.search(r"\b([de]?adc|apparent)\b", text) or "ADC" in kinds:
        traits.add("adc")
    if re.search(r"\b(dwi|dw|diff|diffusion|ediff|tracew?|ep2d|dwibs)\b", text) or "b_value" in volume.meta:
        traits.add("dwi")
    if re.search(r"\bt2(w|wi)?\b(?! ?\*| star)|\b(haste|ssfse|sshtse|ssh)\b", text):
        traits.add("t2")
    if re.search(UNSUITABLE, text) or kinds & {"SUB", "SUBTRACTION", "MIP", "MPR", "PROJECTION IMAGE"}:
        traits.add("unsuitable")
    return traits


def _b_value(volume: Volume) -> float | None:
    if "b_value" in volume.meta:
        return float(volume.meta["b_value"])
    named = set(re.findall(r"\bb ?(\d{2,4})\b", _words(f"{volume.name} {volume.part}")))
    return float(named.pop()) if len(named) == 1 else None


def _dynamic(candidates: list) -> dict:
    """pre/aphe/pvp/tp/hbp among T1 gradient-echo volumes: by name where a phase is named, otherwise by
    acquisition order within the largest set of volumes that share one grid."""
    def clock(volume):
        return _seconds(volume.time)

    order = sorted(candidates, key=lambda v: (clock(v) is None, clock(v) or 0))   # stable: frames keep their order
    place = {volume.id: position for position, volume in enumerate(order)}
    named: dict[str, list] = {}
    for volume in order:
        phase = _phase(_words(volume.name))
        if phase:
            named.setdefault(phase, []).append(volume)
    # Several volumes with one phase name: the last arterial (late arterial) and the longest delay are used.
    chosen = {phase: found[-1] if phase in ("aphe", "hbp") else found[0] for phase, found in named.items()}

    def fits(volume, phase) -> bool:
        """An unnamed volume may take a phase only if that keeps the chosen phases in acquisition order."""
        for other, picked in chosen.items():
            if picked.id == volume.id:
                return False
            if clock(picked) is not None and ((place[picked.id] > place[volume.id])
                                              != (DYNAMIC.index(other) > DYNAMIC.index(phase))):
                return False
        return True

    grids: dict[tuple, list] = {}
    for volume in order:
        grids.setdefault((tuple(volume.size), tuple(round(s, 1) for s in volume.spacing)), []).append(volume)
    series = max(grids.values(), key=len, default=[])
    labelled = {volume.id for found in named.values() for volume in found}
    free = [v for v in series if clock(v) is not None and v.id not in labelled]
    if len(series) < 3 or not free:
        return chosen

    if "pre" not in chosen and fits(free[0], "pre"):
        chosen["pre"] = free[0]
    pre = chosen.get("pre")
    post = [v for v in free if pre is None or clock(pre) is None or place[v.id] > place[pre.id]]
    if "aphe" not in chosen and post:
        pick = 0
        while pick + 1 < len(post) and 0 < clock(post[pick + 1]) - clock(post[pick]) < 20:   # multi-arterial: the last
            pick += 1
        if fits(post[pick], "aphe"):
            chosen["aphe"] = post[pick]
    arterial = chosen.get("aphe")
    if arterial is None or clock(arterial) is None:
        return chosen

    def since(volume) -> int:
        return clock(volume) - clock(arterial)

    # Seconds after the arterial phase: portal venous at about 1 min and transitional at 2-5 min after injection.
    # Frames of one series whose times are not recorded (a gap of 0) are taken in order.
    later = [v for v in post if place[v.id] > place[arterial.id]]
    for phase, (earliest, latest) in (("pvp", (20, 120)), ("tp", (90, 480))):
        if phase not in chosen:
            pick = next((v for v in later if (since(v) == 0 or earliest <= since(v) <= latest) and fits(v, phase)), None)
            if pick is not None:
                chosen[phase] = pick
    if "hbp" not in chosen and later and fits(later[-1], "hbp"):
        last = later[-1]
        if since(last) >= 480 and clock(last) - clock(order[place[last.id] - 1]) >= 300:   # minutes after the rest
            chosen["hbp"] = last
    return chosen


def suggest(volumes, sequences=tuple(SEQUENCES)) -> dict:
    """Proposed volume id for each of `sequences`, from series descriptions and, for the dynamic phases,
    acquisition order. A sequence without a convincing candidate is left out; the user confirms the rest."""
    chosen: dict[str, Volume] = {}
    remaining = []
    for volume in volumes:
        exact = next((s for s in SEQUENCES if _words(volume.name) == _words(s) and s not in chosen), None)
        if exact and not volume.part:                  # e.g. a folder of pre.nrrd, aphe.nrrd, ...
            chosen[exact] = volume
        else:
            remaining.append(volume)
    traits = {volume.id: _traits(volume) for volume in remaining}

    def earliest(found):
        return min(found, key=lambda v: (_seconds(v.time) is None, _seconds(v.time) or 0), default=None)

    # In- and opposed-phase: named images, or the two echoes of a dual-echo series (shorter echo = opposed).
    chemical = [v for v in remaining if traits[v.id] & {"in", "out"} and not traits[v.id] & {"fat", "dwi", "adc", "unsuitable"}]
    for sequence in ("in", "out"):
        found = [v for v in chemical if traits[v.id] & {"in", "out"} == {sequence}]
        if found:
            chosen.setdefault(sequence, earliest(found))
    echoes = sorted((v for v in chemical if traits[v.id] >= {"in", "out"} and "echo_time" in v.meta),
                    key=lambda v: v.meta["echo_time"])
    if len(echoes) == 2 and echoes[0].meta["echo_time"] < echoes[1].meta["echo_time"]:
        chosen.setdefault("out", echoes[0])
        chosen.setdefault("in", echoes[1])

    t2 = [v for v in remaining if "t2" in traits[v.id] and not traits[v.id] & {"dwi", "adc", "unsuitable", "in", "out"}]
    single_shot = [v for v in t2 if re.search(r"\b(haste|ssfse|sshtse|ssh)\b", _words(v.name))]
    if t2:
        chosen.setdefault("t2", earliest(single_shot or t2))

    diffusion = [v for v in remaining if "dwi" in traits[v.id] and not traits[v.id] & {"adc", "unsuitable"}
                 and 700 <= (_b_value(v) or 0) <= 1000]
    if diffusion:
        chosen.setdefault("diff_800", min(diffusion, key=lambda v: abs(_b_value(v) - 800)))

    def gradient_echo(volume) -> bool:
        text, meta = _words(volume.name), volume.meta
        fast = (meta.get("repetition_time") or 99) < 10 and (meta.get("echo_time") or 99) < 5
        return bool(re.search(T1_GRADIENT_ECHO, text)) or fast or _phase(text) is not None

    candidates = [v for v in remaining if gradient_echo(v)
                  and not traits[v.id] & {"in", "out", "fat", "dwi", "adc", "t2", "unsuitable"}]
    for phase, volume in _dynamic(candidates).items():
        chosen.setdefault(phase, volume)
    return {sequence: chosen[sequence].id for sequence in sequences if sequence in chosen}
