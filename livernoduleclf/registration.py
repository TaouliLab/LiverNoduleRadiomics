"""Transfer a lesion mask from the sequence it was drawn on to another sequence of the same exam.

The two liver masks drive the registration, so it does not depend on image contrast:
  1. start from scanner coordinates (same exam), with the liver centroids as a second start;
  2. rigid alignment of the liver surfaces (signed distance maps);
  3. local translation that aligns the liver surface around the lesion.
The lesion is moved as a rigid body and resampled onto the target grid with its volume preserved.
Each stage is kept only if it does not make the surface agreement worse, and every transfer returns the
measurements needed to judge it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

from . import io

GRID = 2.0            # mm, working resolution of the distance maps
BAND = 15.0           # mm, distance maps are clamped to +-BAND around the liver surface
EDGE = 10.0           # mm, liver surface this close to a truncating image face is ignored
MARGIN = 30.0         # mm kept around the liver in the working volume
LOCAL_RADIUS = 40.0   # mm, minimum radius of the region used for the local stage
SECOND_START_ABOVE = 2.5   # mm, surface distance after the rigid stage that triggers the second start
RIGID_LEVELS = ((4, 4.0), (2, 1.0))   # (shrink factor, smoothing in mm) per level: the distance maps are smooth, 4 mm sampling suffices


@dataclass
class Surface:
    """Liver surface model on an isotropic working grid."""
    distance: sitk.Image        # signed distance to the liver surface (negative inside), clamped to +-BAND
    valid: sitk.Image           # 0 where the surface is an artefact of the field of view
    truncated: list             # image faces the liver runs into
    empty: bool = False


@dataclass
class Transfer:
    mask: sitk.Image                 # lesion mask on the target grid
    transform: sitk.Transform        # target point -> source point
    stage: str                       # "local", "rigid" or "identity": the last stage that was accepted
    qc: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    candidates: dict = field(default_factory=dict)   # stage -> transform, including stages that were not accepted


def surface(liver) -> Surface:
    """Surface model of a liver mask. Build it once per image and reuse it across transfers."""
    if isinstance(liver, Surface):
        return liver
    size = [int(np.ceil(n * s / GRID)) for n, s in zip(liver.GetSize(), liver.GetSpacing())]
    reference = sitk.Image(size, sitk.sitkFloat32)
    reference.SetSpacing([GRID] * 3)
    reference.SetDirection(liver.GetDirection())
    # First working voxel sits so that the outer faces of the two grids coincide.
    reference.SetOrigin(liver.TransformContinuousIndexToPhysicalPoint([(GRID - s) / (2 * s) for s in liver.GetSpacing()]))
    soft = sitk.Resample(sitk.Cast(liver, sitk.sitkFloat32), reference, sitk.Transform(), sitk.sitkLinear, 0.0)
    binary = sitk.Cast(soft >= 0.5, sitk.sitkUInt8)
    mask = sitk.GetArrayFromImage(binary).astype(bool)
    if not mask.any():
        return Surface(sitk.Cast(binary, sitk.sitkFloat32) + BAND, binary + 1, [], empty=True)
    edge = max(1, int(round(EDGE / GRID)))
    valid = np.ones_like(mask)
    truncated = []
    for axis in range(3):
        for side, face in (("low", 0), ("high", -1)):
            if np.take(mask, face, axis=axis).any():            # the liver runs out of the field of view here
                index = [slice(None)] * 3
                index[axis] = slice(0, edge) if side == "low" else slice(-edge, None)
                valid[tuple(index)] = False
                truncated.append("zyx"[axis] + "-" + side)
    # Keep only the liver and a margin around it: everything further away is at the clamp value anyway.
    margin = int(np.ceil(MARGIN / GRID))
    where = np.argwhere(mask)
    low = np.maximum(where.min(axis=0) - margin, 0)
    high = np.minimum(where.max(axis=0) + margin + 1, mask.shape)
    crop = lambda image: image[int(low[2]):int(high[2]), int(low[1]):int(high[1]), int(low[0]):int(high[0])]  # noqa: E731
    binary = crop(binary)
    distance = sitk.Clamp(sitk.SignedMaurerDistanceMap(binary, insideIsPositive=False, squaredDistance=False,
                                                       useImageSpacing=True), sitk.sitkFloat32, -BAND, BAND)
    return Surface(distance, crop(io.like(valid.astype(np.uint8), soft)), truncated)


def _register(fixed: Surface, moving: Surface, fixed_mask, transform, moving_initial=None, levels=None, step=2.0,
              iterations=200):
    levels = levels or RIGID_LEVELS
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMeanSquares()
    method.SetMetricSamplingStrategy(method.NONE)               # every voxel of the mask: deterministic
    method.SetMetricFixedMask(fixed_mask)
    method.SetMetricMovingMask(moving.valid)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=step, minStep=0.01, numberOfIterations=iterations,
                                                    relaxationFactor=0.5, gradientMagnitudeTolerance=1e-8)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([s for s, _ in levels])
    method.SetSmoothingSigmasPerLevel([sigma for _, sigma in levels])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    if moving_initial is not None:
        method.SetMovingInitialTransform(moving_initial)
    method.SetInitialTransform(transform, inPlace=True)
    try:
        method.Execute(fixed.distance, moving.distance)
    except RuntimeError:
        return None
    return transform


def _agreement(fixed: Surface, moving: Surface, transform, region=None) -> tuple[float, float]:
    """(mean symmetric surface distance in mm, Dice) of the two livers under `transform`, optionally within a region.

    Surface that is cut off by the field of view on either image is left out of the distance."""
    warped = sitk.GetArrayFromImage(sitk.Resample(moving.distance, fixed.distance, transform, sitk.sitkLinear, BAND))
    usable = sitk.GetArrayFromImage(sitk.Resample(moving.valid, fixed.distance, transform, sitk.sitkNearestNeighbor, 0))
    usable = usable.astype(bool) & sitk.GetArrayFromImage(fixed.valid).astype(bool)
    reference = sitk.GetArrayFromImage(fixed.distance)
    if region is not None:
        usable &= region
    on_fixed = (np.abs(reference) < GRID / 2) & usable
    on_moving = (np.abs(warped) < GRID / 2) & usable
    a, b = (reference < 0) & usable, (warped < 0) & usable
    dice = float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))
    if on_fixed.sum() < 20 or on_moving.sum() < 20:
        return float("nan"), dice
    return float((np.abs(warped[on_fixed]).mean() + np.abs(reference[on_moving]).mean()) / 2), dice


def _sphere(reference: sitk.Image, centre, radius: float) -> np.ndarray:
    index = np.array(reference.TransformPhysicalPointToContinuousIndex([float(c) for c in centre]))[::-1]
    grid = np.ogrid[tuple(slice(0, n) for n in sitk.GetArrayViewFromImage(reference).shape)]
    return sum((g - i) ** 2 for g, i in zip(grid, index)) * GRID ** 2 <= radius ** 2


def _inverse_point(transform: sitk.Transform, point) -> np.ndarray:
    return np.array(transform.GetInverse().TransformPoint([float(v) for v in point]))


def _depth(model: Surface, point) -> float:
    """Distance (mm) from a point to the liver surface, positive inside the liver; capped at the band width."""
    index = model.distance.TransformPhysicalPointToIndex([float(v) for v in point])
    if any(i < 0 or i >= n for i, n in zip(index, model.distance.GetSize())):
        return float("nan")
    return float(-model.distance[index])


def _rigid(fixed: Surface, moving: Surface):
    """Liver-to-liver rigid stage. Returns (transform, stage, measurements, flags, stage transforms, surface band)."""
    identity = sitk.Euler3DTransform()
    qc = {"truncated_target": fixed.truncated, "truncated_source": moving.truncated}
    if fixed.empty or moving.empty:
        return identity, "identity", qc, ["liver mask is empty; lesion placed by scanner coordinates only"], {"identity": identity}, None
    flags = []
    band = sitk.Cast(sitk.Abs(fixed.distance) < BAND - 0.5, sitk.sitkUInt8) * fixed.valid
    qc["surface_mm_identity"], qc["liver_dice_identity"] = _agreement(fixed, moving, identity)
    best, stage = identity, "identity"

    # From scanner coordinates; from the liver centroids as well if that leaves the surfaces apart.
    centre_fixed = io.centroid(sitk.Cast(fixed.distance < 0, sitk.sitkUInt8))
    centre_moving = io.centroid(sitk.Cast(moving.distance < 0, sitk.sitkUInt8))
    candidates = []
    for offset in (np.zeros(3), centre_moving - centre_fixed):
        start = sitk.Euler3DTransform()
        start.SetCenter(centre_fixed.tolist())
        start.SetTranslation(offset.tolist())
        result = _register(fixed, moving, band, start)
        if result is not None:
            candidates.append((_agreement(fixed, moving, result)[0], result))
        if candidates and candidates[-1][0] <= SECOND_START_ABOVE:
            break
    candidates = [c for c in candidates if not np.isnan(c[0])]
    stages = {"identity": identity}
    if candidates:
        distance, rigid = min(candidates, key=lambda c: c[0])
        qc["surface_mm_rigid"] = distance
        stages["rigid"] = rigid
        if not distance > qc["surface_mm_identity"]:               # also accepted when the identity value is NaN
            best, stage = rigid, "rigid"
    qc["rigid_rejected"] = stage == "identity"
    qc["liver_dice_rigid"] = _agreement(fixed, moving, best)[1]
    qc["rotation_deg"] = float(np.degrees(np.linalg.norm([best.GetAngleX(), best.GetAngleY(), best.GetAngleZ()])))
    return best, stage, qc, flags, stages, band


def align(source_liver, target_liver, lesion_centre=None, lesion_diameter: float = 15.0, cache: dict | None = None):
    """Rigid transform (target point -> source point) from the two liver masks, with its quality measurements.

    `lesion_centre` (source coordinates) enables the local stage around the lesion. `cache` (any dict) keeps the
    liver-to-liver stage, which does not depend on the lesion, for reuse across lesions and directions.
    Returns (transform, accepted stage, measurements, flags, transform of every computed stage)."""
    fixed, moving = surface(target_liver), surface(source_liver)
    key = (id(moving), id(fixed))
    if cache is None or key not in cache:
        result = _rigid(fixed, moving)
        if cache is not None:
            cache[key] = result
    else:
        result = cache[key]
    best, stage, qc, flags, stages, band = result
    qc, flags, stages = dict(qc), list(flags), dict(stages)
    if band is None:
        return best, stage, qc, flags, stages

    # --- local translation around the lesion ----------------------------------------------------------
    if lesion_centre is not None:
        centre = _inverse_point(best, lesion_centre)               # lesion position in target coordinates
        radius = max(LOCAL_RADIUS, 3.0 * lesion_diameter)
        band_array = sitk.GetArrayFromImage(band).astype(bool)
        while (band_array & _sphere(fixed.distance, centre, radius)).sum() < 2000 and radius < 2.5 * LOCAL_RADIUS:
            radius += 10.0
        region = _sphere(fixed.distance, centre, radius)
        qc["local_radius_mm"] = radius
        qc["surface_mm_local_before"] = _agreement(fixed, moving, best, region)[0]
        if (band_array & region).sum() >= 500:
            local_band = io.like((band_array & region).astype(np.uint8), band)
            shift = _register(fixed, moving, local_band, sitk.TranslationTransform(3), moving_initial=best,
                              levels=((2, 2.0), (1, 0.0)), step=1.0, iterations=100)
            if shift is not None:
                composite = sitk.CompositeTransform(3)
                composite.AddTransform(best)
                composite.AddTransform(shift)                       # applied first
                after = _agreement(fixed, moving, composite, region)[0]
                qc["surface_mm_local_after"] = after
                qc["local_shift_mm"] = float(np.linalg.norm(shift.GetOffset()))
                stages["local"] = composite
                if not after > qc["surface_mm_local_before"] and qc["local_shift_mm"] <= 15.0:
                    best, stage = composite, "local"
        else:
            flags.append("no liver surface near the lesion; local stage skipped")
    qc["surface_mm_final"] = _agreement(fixed, moving, best)[0]
    return best, stage, qc, flags, stages


def warnings(qc: dict) -> list:
    """Plain-language warnings for a transfer, from its measurements.

    The limits were set on lesions that the reader drew on both sequences: these measurements were the ones that
    predicted a misplaced mask (how far the mask is inside the liver, and its depth, did not)."""
    value = lambda key: qc.get(key) if qc.get(key) is not None and qc.get(key) == qc.get(key) else 0.0  # noqa: E731
    found = []
    if value("surface_mm_final") > 2.5:
        found.append("liver outlines of the two sequences still differ after alignment")
    if value("local_shift_mm") > 5:
        found.append("large local correction was needed near the lesion")
    if value("inverse_error_mm") > 3:
        found.append("forward and backward alignment disagree")
    if value("lesion_shift_mm") > 40 or value("rotation_deg") > 10:
        found.append("unusually large motion between the sequences")
    if qc.get("truncated_target") or qc.get("truncated_source") or qc.get("truncated"):
        found.append("liver is cut off by the field of view")
    if value("volume_ratio") and not 0.67 <= value("volume_ratio") <= 1.5:
        found.append("lesion volume changed on the target grid")
    return found


def transfer_lesion(source_image: sitk.Image, source_liver, source_lesion: sitk.Image, target_image: sitk.Image,
                    target_liver, check_inverse: bool = True, local: bool = True, cache: dict | None = None) -> Transfer:
    """Lesion mask on the target grid.

    The images are used for their grids only. `source_liver` and `target_liver` are liver masks on those grids,
    or `Surface` models built from them with `surface()`. Pass the same `cache` dict for transfers that share
    `Surface` objects to avoid repeating the liver-to-liver stage."""
    source_model, target_model = surface(source_liver), surface(target_liver)
    centre = io.centroid(source_lesion)
    volume = io.volume_ml(source_lesion) * 1000.0
    diameter = float((6.0 * volume / np.pi) ** (1 / 3))
    transform, stage, qc, flags, stages = align(source_model, target_model, centre if local else None, diameter, cache)

    mask = io.resample_mask(source_lesion, target_image, transform)
    qc["lesion_shift_mm"] = float(np.linalg.norm(_inverse_point(transform, centre) - centre))   # vs scanner coordinates
    qc["source_volume_mm3"] = volume
    voxels = io.array(mask).astype(bool)
    if not voxels.any():
        flags.append("transferred mask is empty (lesion outside the target field of view?)")
        return Transfer(mask, transform, stage, qc, flags, stages)
    moved = io.centroid(mask)
    qc["volume_ratio"] = float(io.volume_ml(mask) * 1000.0 / volume)
    qc["inside_liver"] = float(np.mean([_depth(target_model, mask.TransformIndexToPhysicalPoint(tuple(int(i) for i in idx[::-1]))) > -GRID
                                        for idx in np.argwhere(voxels)[:: max(1, int(voxels.sum()) // 400)]]))
    qc["depth_change_mm"] = float(_depth(target_model, moved) - _depth(source_model, centre))  # depth below the surface should not change

    if check_inverse and not (source_model.empty or target_model.empty):
        # Register in the opposite direction; a consistent pair returns the lesion to where it started.
        back = align(target_model, source_model, moved if local else None, diameter, cache)[0]
        qc["inverse_error_mm"] = float(np.linalg.norm(_inverse_point(back, moved) - centre))

    flags += warnings(qc)
    return Transfer(mask, transform, stage, qc, flags, stages)
