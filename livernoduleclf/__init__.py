"""Malignancy risk of LI-RADS 3/4 liver observations from MRI radiomics, clinical and semantic features."""

__version__ = "0.1.0"

# MRI sequences the pipeline knows about, in acquisition order.
SEQUENCES = {
    "in": "T1W in-phase",
    "out": "T1W opposed-phase",
    "t2": "T2W",
    "diff_800": "DWI (b800)",
    "pre": "T1W pre-contrast",
    "aphe": "T1W arterial phase",
    "pvp": "T1W portal venous phase",
    "tp": "T1W transitional phase",
    "hbp": "T1W hepatobiliary phase",
}
