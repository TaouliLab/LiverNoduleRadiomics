"""Image preprocessing applied before radiomic feature extraction."""
from __future__ import annotations

import SimpleITK as sitk

N4_WORKING_SPACING = 6.0   # mm; the bias field is smooth, so it is estimated on a coarse copy


def n4(image: sitk.Image, iterations=(50, 50, 50, 50)) -> sitk.Image:
    """N4 bias-field correction.

    The field is estimated inside an Otsu foreground mask on a copy shrunk to about 6 mm voxels, then
    applied at full resolution. The foreground mask keeps the result independent of any liver mask.
    """
    image = sitk.Cast(image, sitk.sitkFloat32)
    foreground = sitk.OtsuThreshold(image, 0, 1, 200)
    shrink = [max(1, int(round(N4_WORKING_SPACING / s))) for s in image.GetSpacing()]
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(list(iterations))
    corrector.Execute(sitk.Shrink(image, shrink), sitk.Shrink(foreground, shrink))
    corrected = image / sitk.Exp(corrector.GetLogBiasFieldAsImage(image))
    corrected.CopyInformation(image)
    return corrected
