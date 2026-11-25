"""Synthetic volumes, DICOM series and model bundles for the tests. Nothing here derives from patient data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk

from livernoduleclf import bundle

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def blob_image(size, spacing, origin=(0.0, 0.0, 0.0), direction=IDENTITY, centre=(0.0, 0.0, 0.0), radius=10.0,
               background=100, bright=1000, seed=0) -> sitk.Image:
    """Noisy int16 volume with a bright sphere of `radius` mm at the physical point `centre` (LPS, mm)."""
    image = sitk.Image([int(n) for n in size], sitk.sitkInt16)
    image.SetSpacing([float(s) for s in spacing])
    image.SetOrigin([float(o) for o in origin])
    image.SetDirection([float(d) for d in direction])
    index = np.stack(np.meshgrid(*[np.arange(n) for n in size], indexing="ij"), axis=-1).reshape(-1, 3)
    matrix = np.array(direction).reshape(3, 3) * np.array(spacing)[None, :]
    points = np.array(origin) + index @ matrix.T
    inside = (np.linalg.norm(points - np.array(centre), axis=1) <= radius).reshape(size).transpose(2, 1, 0)
    values = np.random.default_rng(seed).normal(background, 8, inside.shape)
    values[inside] = bright
    filled = sitk.GetImageFromArray(values.astype(np.int16))
    filled.CopyInformation(image)
    return filled


def write_dicom_series(folder, frames, spacing, origin, description, number, times, uid=None,
                       manufacturer="SIEMENS", **tags) -> str:
    """Axial MR series, one file per slice, with made-up patient tags. Returns the SeriesInstanceUID.

    `frames` is an int16 array (phases, z, y, x); with more than one phase all of them share the series UID
    and are told apart by acquisition time, trigger time and temporal position, as in a multi-phase scan.
    `times` gives one acquisition time (HHMMSS) per phase."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    uid = uid or generate_uid()
    frames = np.asarray(frames)
    instance = 0
    for phase in range(frames.shape[0]):
        for z in range(frames.shape[1]):
            instance += 1
            ds = Dataset()
            ds.file_meta = FileMetaDataset()
            ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
            ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
            ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, ds.file_meta.MediaStorageSOPInstanceUID
            ds.PatientName, ds.PatientID, ds.PatientBirthDate = "TEST^CASE", "TEST0001", "19000101"
            ds.StudyInstanceUID, ds.SeriesInstanceUID = "1.2.826.0.1.3680043.8.498.1", uid
            ds.Modality, ds.Manufacturer = "MR", manufacturer
            ds.SeriesDescription, ds.SeriesNumber, ds.InstanceNumber, ds.AcquisitionNumber = description, number, instance, 1
            ds.StudyDate = ds.SeriesDate = ds.AcquisitionDate = "20200101"
            ds.StudyTime, ds.SeriesTime = "100000", times[0]
            ds.AcquisitionTime = ds.ContentTime = times[phase]
            ds.ImageType = ["ORIGINAL", "PRIMARY", "M", "ND"]
            ds.ImagePositionPatient = [origin[0], origin[1], origin[2] + z * spacing[2]]
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.PixelSpacing = [spacing[1], spacing[0]]
            ds.SliceThickness = ds.SpacingBetweenSlices = spacing[2]
            ds.SliceLocation = origin[2] + z * spacing[2]
            ds.Rows, ds.Columns = frames.shape[2], frames.shape[3]
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
            ds.RepetitionTime, ds.EchoTime, ds.FlipAngle = 4.2, 1.9, 12
            ds.MRAcquisitionType, ds.ScanningSequence, ds.MagneticFieldStrength = "3D", "GR", 1.5
            if frames.shape[0] > 1:
                ds.NumberOfTemporalPositions, ds.TemporalPositionIdentifier = frames.shape[0], phase + 1
                ds.TriggerTime = 30000.0 * phase
            for keyword, value in tags.items():
                setattr(ds, keyword, value)
            ds.PixelData = frames[phase, z].astype("<i2").tobytes()
            ds.save_as(folder / f"IM{instance:05d}", enforce_file_format=True)
    return uid


def tiny_bundle(folder, name: str, columns: list, status: str = "provisional") -> Path:
    """A model bundle with the given columns, fitted on random numbers."""
    import xgboost

    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, len(columns)))
    y = (x[:, 0] + rng.normal(size=80) > 0).astype(int)
    model = xgboost.XGBClassifier(n_estimators=5, max_depth=2, n_jobs=1).fit(x, y)
    model.get_booster().feature_names = list(columns)
    manifest = {"name": name, "title": bundle.model_title(columns), "status": status,
                "description": "Synthetic model for the test suite.", "created": "2026-01-01",
                "features": [bundle.feature_entry(c) for c in columns], "impute": None, "scale": None,
                "calibration": {"slope": 1.0, "intercept": 0.0}, "thresholds": {"rule_out": 0.2, "rule_in": 0.8},
                "training": {"lesions": 80, "malignant": int(y.sum())}, "classifier": "xgboost"}
    return bundle.write(folder, manifest, model.get_booster())
