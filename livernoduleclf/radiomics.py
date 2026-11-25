"""3D radiomic feature extraction with the study's PyRadiomics settings."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import yaml

PARAMS = Path(__file__).with_name("radiomics_params.yaml")


def _settings(features=None) -> dict:
    """Study settings, optionally narrowed to the image types and feature classes that `features` needs."""
    params = yaml.safe_load(PARAMS.read_text())
    if features is None:
        return params
    filters = {"original": "Original", "log": "LoG", "wavelet": "Wavelet", "square": "Square",
               "squareroot": "SquareRoot", "logarithm": "Logarithm", "exponential": "Exponential",
               "gradient": "Gradient", "lbp-2D": "LBP2D", "lbp-3D": "LBP3D"}
    wanted_types, wanted_classes = set(), set()
    for name in features:
        image_type, feature_class, _ = name.rsplit("_", 2)
        prefix = next(p for p in sorted(filters, key=len, reverse=True) if image_type.startswith(p))
        wanted_types.add(filters[prefix])
        wanted_classes.add(feature_class)
    params["imageType"] = {k: v for k, v in params["imageType"].items() if k in wanted_types}
    params["featureClass"] = {k: v for k, v in params["featureClass"].items() if k in wanted_classes}
    return params


def extract(image: sitk.Image, mask: sitk.Image, features=None) -> dict:
    """Feature name -> value for one lesion on one sequence.

    `image` should already be bias-corrected; `mask` is binary and on the image grid. `features` limits the
    work to the image types and classes those features need and returns only them (all 1,874 when None).
    """
    import radiomics as pyradiomics
    from radiomics import featureextractor

    pyradiomics.setVerbosity(logging.ERROR)
    extractor = featureextractor.RadiomicsFeatureExtractor(_settings(features))
    result = extractor.execute(sitk.Cast(image, sitk.sitkFloat32), sitk.Cast(mask, sitk.sitkUInt8), label=1)
    values = {}
    for name, value in result.items():
        if name.startswith("diagnostics_"):
            continue
        try:
            values[name] = float(value)
        except (TypeError, ValueError):
            values[name] = np.nan
    if features is not None:
        values = {name: values.get(name, np.nan) for name in features}
    return values
