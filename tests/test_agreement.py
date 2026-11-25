"""Agreement statistics of the second-reader analysis."""
import numpy as np
import pandas as pd
import pytest

from lnstudy import second_reader, stats


def test_icc_counts_a_constant_shift_between_raters_as_disagreement():
    first = np.arange(1.0, 6.0)
    assert stats.icc_agreement(np.column_stack([first, first])) == pytest.approx(1.0)
    assert stats.icc_agreement(np.column_stack([first, first + 1])) == pytest.approx(5 / 6)       # worked by hand
    both = np.stack([np.column_stack([first, first]), np.column_stack([first, first + 1])], axis=-1)   # [lesions, raters, features]
    assert stats.icc_agreement(both) == pytest.approx([1.0, 5 / 6])


def test_feature_agreement_uses_the_lesions_both_readers_drew():
    rng = np.random.default_rng(0)
    lesions = [f"E{i:03d}-L1" for i in range(second_reader.MIN_LESIONS + 3)]
    truth = rng.normal(size=len(lesions))
    rows = lambda noise, kept: pd.DataFrame({  # noqa: E731
        "lesion_id": kept, "sequence": "aphe", "mask": "x", "voxels": 100,
        "original_firstorder_Mean": truth[:len(kept)] + noise * rng.normal(size=len(kept)),
        "wavelet-LLH_glcm_Contrast": rng.normal(size=len(kept))})
    summary, per_feature = second_reader.feature_agreement(rows(0.0, lesions), rows(0.05, lesions[:-3]))
    everything = summary[summary["image_type"] == "all"].iloc[0]
    assert everything["lesions"] == second_reader.MIN_LESIONS and list(per_feature.columns[-1:]) == ["aphe"]
    agreement = per_feature.set_index("feature")["aphe"]
    assert agreement["original_firstorder_Mean"] > 0.95 > 0.6 > agreement["wavelet-LLH_glcm_Contrast"]
    assert second_reader.feature_agreement(rows(0.0, lesions[:5]), rows(0.0, lesions[:5]))[0].empty       # too few lesions: no row
