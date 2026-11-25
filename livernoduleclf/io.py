"""Volume and mask input/output. Every image is brought to an axis-aligned, orthonormal LPS grid on load,
and masks are always written on the grid of the image they belong to."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ORTHONORMAL_TOLERANCE = 1e-4


def link_or_copy(source, target) -> None:
    """Make `target` stand for the file `source`: a symbolic link, or a copy where links are not allowed (Windows
    grants them only to administrators and in developer mode)."""
    try:
        os.symlink(Path(source).resolve(), target)
    except OSError:
        shutil.copyfile(source, target)


def canonical(image: sitk.Image, interpolator=sitk.sitkLinear) -> sitk.Image:
    """LPS orientation with an orthonormal direction matrix. Sheared headers (seen on some DWI) are resampled."""
    if image.GetDimension() != 3:
        raise ValueError(f"expected a 3D volume, got {image.GetDimension()}D")
    direction = np.array(image.GetDirection()).reshape(3, 3)
    if np.abs(direction.T @ direction - np.eye(3)).max() > ORTHONORMAL_TOLERANCE:
        u, _, vt = np.linalg.svd(direction)
        reference = sitk.Image(image.GetSize(), image.GetPixelID())
        reference.SetSpacing(image.GetSpacing())
        reference.SetOrigin(image.GetOrigin())
        reference.SetDirection((u @ vt).ravel().tolist())
        image = sitk.Resample(image, reference, sitk.Transform(), interpolator, 0.0, image.GetPixelID())
    return sitk.DICOMOrient(image, "LPS")


def read_image(path, pixel_type=sitk.sitkFloat32) -> sitk.Image:
    return canonical(sitk.ReadImage(str(path), pixel_type))


def read_mask(path, label: int | None = None) -> sitk.Image:
    """Binary uint8 mask. `label` selects one value of a multi-label mask; None keeps every non-zero voxel.

    3D Slicer segmentations with several layers are collapsed across layers first."""
    mask = sitk.ReadImage(str(path))
    if mask.GetNumberOfComponentsPerPixel() > 1:
        layers = [sitk.VectorIndexSelectionCast(mask, i) for i in range(mask.GetNumberOfComponentsPerPixel())]
        hit = [(layer == label) if label is not None else (layer != 0) for layer in layers]
        binary = hit[0]
        for other in hit[1:]:
            binary = sitk.Or(binary, other)
    else:
        binary = (mask == label) if label is not None else (mask != 0)
    return canonical(sitk.Cast(binary, sitk.sitkUInt8), sitk.sitkNearestNeighbor)


def same_grid(a: sitk.Image, b: sitk.Image, tolerance: float = 1e-3) -> bool:
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=tolerance)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=tolerance * 10)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=tolerance))


def resample_mask(mask: sitk.Image, reference: sitk.Image, transform: sitk.Transform | None = None) -> sitk.Image:
    """Binary mask resampled onto `reference`, optionally through `transform` (reference -> mask coordinates).

    The mask is interpolated linearly as a 0-1 image and cut at the level that preserves its volume, which
    keeps small lesions intact when the target has thick slices (nearest neighbour can lose or halve them).
    """
    soft = sitk.Resample(sitk.Cast(mask, sitk.sitkFloat32), reference, transform or sitk.Transform(),
                         sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    values = sitk.GetArrayFromImage(soft)
    target_voxels = array(mask).astype(bool).sum() * np.prod(mask.GetSpacing()) / np.prod(reference.GetSpacing())
    inside = np.sort(values[values > 0.05])[::-1]
    level = 0.5
    if len(inside) and target_voxels >= 1:
        level = float(np.clip(inside[min(len(inside) - 1, int(round(target_voxels)) - 1)], 0.25, 0.75))
    return like((values >= level).astype(np.uint8), reference)


def on_grid(mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Mask on the grid of `reference`; a no-op when the grids already match."""
    if same_grid(mask, reference):
        out = sitk.Cast(mask, sitk.sitkUInt8)
        out.CopyInformation(reference)
        return out
    return resample_mask(mask, reference)


def write(image: sitk.Image, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path), useCompression=True)
    return path


def array(image: sitk.Image) -> np.ndarray:
    """Voxel array indexed [z, y, x]."""
    return sitk.GetArrayFromImage(image)


def like(values: np.ndarray, reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(values)
    image.CopyInformation(reference)
    return image


def volume_ml(mask: sitk.Image) -> float:
    return float(array(mask).astype(bool).sum() * np.prod(mask.GetSpacing()) / 1000.0)


def centroid(mask: sitk.Image) -> np.ndarray:
    """Physical centre of mass of a binary mask (mm, LPS)."""
    index = np.argwhere(array(mask) > 0)
    if not len(index):
        raise ValueError("mask is empty")
    return np.array(mask.TransformContinuousIndexToPhysicalPoint(index.mean(axis=0)[::-1].tolist()))
