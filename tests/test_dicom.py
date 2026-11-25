"""DICOM ingestion: series grouping, conversion geometry, and the sequence suggestions."""
import gzip

import numpy as np
import pytest
import SimpleITK as sitk

from livernoduleclf import dicom
from livernoduleclf.dicom import Volume
from synthetic import blob_image, write_dicom_series

SPACING, ORIGIN = (1.5, 1.25, 3.0), (-30.0, -20.0, 10.0)


@pytest.fixture(scope="module")
def phantom():
    return blob_image((48, 40, 12), SPACING, ORIGIN, centre=(0.0, 0.0, 25.0), radius=8)


@pytest.fixture(scope="module")
def study(tmp_path_factory, phantom):
    """Two single-phase series, one two-phase series under a single UID, a localizer and non-DICOM files."""
    root = tmp_path_factory.mktemp("study")
    frame = sitk.GetArrayFromImage(phantom)[None]
    write_dicom_series(root / "a" / "deep", frame, SPACING, ORIGIN, "t1_vibe_fs_tra_pre", 5, ["101500"])
    write_dicom_series(root / "b", frame + 20, SPACING, ORIGIN, "t2_haste_tra", 3, ["100500"],
                       ContrastBolusAgent="Gadoxetate")
    write_dicom_series(root / "c", np.concatenate([frame, frame + 50]), SPACING, ORIGIN, "Ax LAVA Multiphase", 6,
                       ["101700", "101745"], manufacturer="GE MEDICAL SYSTEMS")
    write_dicom_series(root / "loc", frame[:, :3], SPACING, ORIGIN, "3-Plane Loc", 1, ["100000"],
                       ImageType=["ORIGINAL", "PRIMARY", "LOCALIZER"])
    (root / "notes.txt").write_text("not a DICOM file")
    (root / "a" / "junk.bin").write_bytes(b"\0" * 4096)
    return root


def test_scan_groups_series(study):
    messages = []
    series = dicom.scan(study, lambda fraction, message: messages.append((fraction, message)))
    assert [(s.number, s.description, len(s.files)) for s in series] == [
        (3, "t2_haste_tra", 12), (5, "t1_vibe_fs_tra_pre", 12), (6, "Ax LAVA Multiphase", 24)]
    first, _, multiphase = series
    assert (first.modality, first.rows, first.columns, first.slice_thickness) == ("MR", 40, 48, 3.0)
    assert (first.repetition_time, first.echo_time, first.flip_angle) == (4.2, 1.9, 12.0)
    assert first.time == "10:05:00" and first.contrast == {"agent": "Gadoxetate"}
    assert first.image_type == ("ORIGINAL", "PRIMARY", "M", "ND")
    assert multiphase.times == ["10:17:00", "10:17:45"]
    assert messages[0][0] == 0.0 and messages[-1][0] == 1.0


def test_convert_round_trip(study, phantom, tmp_path):
    volumes = dicom.convert(dicom.scan(study), tmp_path / "out")
    assert [v.id for v in volumes] == ["vol_001", "vol_002", "vol_003", "vol_004"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [f"{v.id}.nii.gz" for v in volumes]
    assert [(v.name, v.part, v.time) for v in volumes] == [
        ("t2_haste_tra", "", "10:05:00"), ("t1_vibe_fs_tra_pre", "", "10:15:00"),
        ("Ax LAVA Multiphase", "1/2", "10:17:00"), ("Ax LAVA Multiphase", "2/2", "10:17:45")]
    expected = sitk.GetArrayFromImage(phantom)
    for volume, offset in zip(volumes, (20, 0, 0, 50)):
        image = sitk.ReadImage(str(volume.path))
        assert image.GetSize() == phantom.GetSize() == tuple(volume.size)
        assert np.allclose(image.GetSpacing(), SPACING, atol=1e-4) and np.allclose(volume.spacing, SPACING, atol=1e-4)
        assert np.allclose(image.GetOrigin(), ORIGIN, atol=1e-3)
        assert np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-5)
        assert np.array_equal(sitk.GetArrayFromImage(image), expected + offset)
        assert b"TEST" not in gzip.open(volume.path).read()          # no patient tag in the converted file
    assert volumes[1].meta["echo_time"] == pytest.approx(1.9) and volumes[1].meta["series_number"] == 5


def test_frames_without_times_keep_their_order(tmp_path, phantom):
    frame = sitk.GetArrayFromImage(phantom)[None]
    write_dicom_series(tmp_path / "dicom", np.concatenate([frame, frame + 50, frame + 70]), SPACING, ORIGIN,
                       "Ax LAVA Multiphase", 7, ["101900"] * 3, manufacturer="GE MEDICAL SYSTEMS")
    volumes = dicom.convert(dicom.scan(tmp_path / "dicom"), tmp_path / "out")
    assert [v.part for v in volumes] == ["1/3", "2/3", "3/3"]
    means = [sitk.GetArrayFromImage(sitk.ReadImage(str(v.path))).mean() for v in volumes]
    assert means[0] < means[1] < means[2]


def test_simpleitk_fallback(study, phantom, tmp_path, monkeypatch):
    monkeypatch.setattr(dicom, "_dcm2niix", lambda links, out: [])
    series = [s for s in dicom.scan(study) if s.number == 5]
    volume, = dicom.convert(series, tmp_path / "out")
    image = sitk.ReadImage(str(volume.path))
    assert image.GetSize() == phantom.GetSize() and np.allclose(image.GetOrigin(), ORIGIN, atol=1e-3)
    assert np.array_equal(sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(phantom))
    assert b"TEST" not in gzip.open(volume.path).read()


def test_volume_files_and_thumbnail(tmp_path, phantom):
    sitk.WriteImage(phantom, str(tmp_path / "pre.nii.gz"))
    sitk.WriteImage(phantom, str(tmp_path / "Ax LAVA ART.nrrd"))
    sitk.WriteImage(sitk.Cast(phantom > 500, sitk.sitkUInt8), str(tmp_path / "pre_Segmentation.seg.nrrd"))
    (tmp_path / "readme.txt").write_text("x")
    volumes = dicom.volume_files(tmp_path)
    assert [(v.id, v.name) for v in volumes] == [("vol_001", "Ax LAVA ART"), ("vol_002", "pre")]
    assert volumes[0].size == (48, 40, 12) and np.allclose(volumes[0].spacing, SPACING)
    assert dicom.load(tmp_path, tmp_path / "unused") == volumes and not (tmp_path / "unused").exists()
    assert dicom.suggest(volumes) == {"pre": "vol_002", "aphe": "vol_001"}
    png = dicom.thumbnail(volumes[1].path, size=64)
    picture = sitk.ReadImage(_as_file(tmp_path / "thumb.png", png))
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and picture.GetSize() == (64, 44)      # 72 x 50 mm field of view


def _as_file(path, data: bytes) -> str:
    path.write_bytes(data)
    return str(path)


# --- suggestions ---------------------------------------------------------------------------------------
DYN, FINE, T2, DWI = ((320, 260, 72), (1.2, 1.2, 3.0)), ((384, 312, 96), (1.0, 1.0, 2.5)), ((256, 208, 30), (1.5, 1.5, 6.0)), \
                     ((192, 156, 30), (2.0, 2.0, 6.0))


def volumes_of(rows) -> list:
    """Volumes from (name, time, grid[, part[, meta]]) rows; ids are v1, v2, ... in row order."""
    return [Volume(id=f"v{n}", path=None, name=row[0], time=row[1], size=row[2][0], spacing=row[2][1],
                   part=row[3] if len(row) > 3 else "", meta=row[4] if len(row) > 4 else {})
            for n, row in enumerate(rows, start=1)]


SUGGESTIONS = {
    "siemens, phases named": ([
        ("t2_haste_tra_mbh", "10:02:00", T2),
        ("t1_vibe_dixon_tra_bh_in", "10:05:00", DYN, "", {"image_type": ["DERIVED", "PRIMARY", "DIXON", "IN_PHASE"]}),
        ("t1_vibe_dixon_tra_bh_opp", "10:05:00", DYN, "", {"image_type": ["DERIVED", "PRIMARY", "DIXON", "OPP_PHASE"]}),
        ("t1_vibe_dixon_tra_bh_F", "10:05:00", DYN, "", {"image_type": ["DERIVED", "PRIMARY", "DIXON", "FAT"]}),
        ("ep2d_diff_b50_400_800_tra_TRACEW", "10:08:00", DWI, "b50", {"b_value": 50.0}),
        ("ep2d_diff_b50_400_800_tra_TRACEW", "10:08:00", DWI, "b400", {"b_value": 400.0}),
        ("ep2d_diff_b50_400_800_tra_TRACEW", "10:08:00", DWI, "b800", {"b_value": 800.0}),
        ("ep2d_diff_b50_400_800_tra_ADC", "10:08:00", DWI),
        ("t1_vibe_fs_tra_bh_pre", "10:20:00", DYN),
        ("t1_vibe_fs_tra_bh_art", "10:22:00", DYN),
        ("t1_vibe_fs_tra_bh_pv", "10:22:45", DYN),
        ("t1_vibe_fs_cor_bh_post", "10:24:00", DYN),
        ("t1_vibe_fs_tra_bh_3min", "10:25:00", DYN),
        ("t1_vibe_fs_tra_bh_20min", "10:42:00", FINE),
    ], {"t2": "v1", "in": "v2", "out": "v3", "diff_800": "v7", "pre": "v9", "aphe": "v10", "pvp": "v11", "tp": "v13",
        "hbp": "v14"}),
    "siemens, one protocol name repeated": ([
        ("t1_vibe_fs_tra_bh", "10:20:00", DYN),
        ("t1_vibe_fs_tra_bh", "10:22:00", DYN),
        ("t1_vibe_fs_tra_bh_SUB", "10:22:30", DYN),
        ("t1_vibe_fs_tra_bh", "10:22:50", DYN),
        ("t1_vibe_fs_tra_bh", "10:25:10", DYN),
        ("t1_vibe_fs_tra_bh", "10:41:30", DYN),
    ], {"pre": "v1", "aphe": "v2", "pvp": "v4", "tp": "v5", "hbp": "v6"}),
    "ge, multiphase series with unrecorded frame times": ([
        ("Ax T2 SSFSE", "09:02:00", T2),
        ("Ax T1 Dual Echo", "09:04:00", T2, "e1", {"echo_time": 2.2}),
        ("Ax T1 Dual Echo", "09:04:00", T2, "e2", {"echo_time": 4.4}),
        ("Ax DWI b800", "09:07:00", DWI, "b800", {"b_value": 800.0}),
        ("ADC", "09:07:00", DWI),
        ("Ax LAVA Pre", "09:15:00", DYN),
        ("Ax LAVA Multiphase", "09:17:00", DYN, "1/3"),
        ("Ax LAVA Multiphase", "09:17:00", DYN, "2/3"),
        ("Ax LAVA Multiphase", "09:17:00", DYN, "3/3"),
        ("Ax LAVA 5 MIN", "09:22:00", DYN),
        ("Ax LAVA 20 MIN", "09:37:00", DYN),
    ], {"t2": "v1", "out": "v2", "in": "v3", "diff_800": "v4", "pre": "v6", "aphe": "v7", "pvp": "v8", "tp": "v10",
        "hbp": "v11"}),
    "ge, lava-flex images and multiple arterial phases": ([
        ("InPhase: Ax LAVA-Flex", "09:03:00", DYN),
        ("OutPhase: Ax LAVA-Flex", "09:03:00", DYN),
        ("FAT: Ax LAVA-Flex", "09:03:00", DYN),
        ("WATER: Ax LAVA-Flex", "09:10:00", DYN),
        ("WATER: Ax DISCO", "09:12:00", DYN),
        ("WATER: Ax DISCO", "09:12:08", DYN),
        ("WATER: Ax DISCO", "09:12:16", DYN),
        ("WATER: Ax LAVA-Flex +C", "09:13:00", DYN),
        ("WATER: Ax LAVA-Flex +C", "09:15:00", DYN),
    ], {"in": "v1", "out": "v2", "pre": "v4", "aphe": "v7", "pvp": "v8", "tp": "v9"}),
    "philips, dynamic scan with the pre-contrast frame first": ([
        ("T2W_SSH_BH", "14:01:00", T2),
        ("T2W_SPAIR_cor", "14:03:00", T2),
        ("DWI_3b", "14:06:00", DWI, "b0", {"b_value": 0.0}),
        ("DWI_3b", "14:06:00", DWI, "b100", {"b_value": 100.0}),
        ("DWI_3b", "14:06:00", DWI, "b800", {"b_value": 800.0}),
        ("dADC", "14:06:00", DWI),
        ("mDIXON_dyn_W", "14:10:00", DYN, "1/4"),
        ("mDIXON_dyn_W", "14:11:10", DYN, "2/4"),
        ("mDIXON_dyn_W", "14:11:55", DYN, "3/4"),
        ("mDIXON_dyn_W", "14:14:00", DYN, "4/4"),
        ("mDIXON_dyn_IP", "14:10:00", DYN, "", {"image_type": ["ORIGINAL", "PRIMARY", "IP", "IP", "DERIVED"]}),
        ("eTHRIVE HBP", "14:31:00", FINE),
    ], {"t2": "v1", "diff_800": "v5", "pre": "v7", "aphe": "v8", "pvp": "v9", "tp": "v10", "in": "v11", "hbp": "v12"}),
    "converted files named by sequence": ([
        (name, "", DYN) for name in ("adc", "aphe", "diff_50", "diff_800", "hbp", "in", "out", "pre", "pvp", "t2", "tp")
    ], {"aphe": "v2", "diff_800": "v4", "hbp": "v5", "in": "v6", "out": "v7", "pre": "v8", "pvp": "v9", "t2": "v10",
        "tp": "v11"}),
    "two unnamed volumes are not guessed": ([
        ("t1_vibe_fs_tra_bh", "10:20:00", DYN),
        ("t1_vibe_fs_tra_bh", "10:22:00", DYN),
        ("t2_tse_fs_tra", "10:10:00", T2),
        ("ep2d_diff_tra", "10:12:00", DWI),
    ], {"t2": "v3"}),
    "no hepatobiliary phase without a long gap": ([
        ("Ax LAVA", "09:15:00", DYN),
        ("Ax LAVA", "09:17:00", DYN),
        ("Ax LAVA", "09:17:50", DYN),
        ("Ax LAVA", "09:20:00", DYN),
        ("Ax LAVA", "09:22:00", DYN),
    ], {"pre": "v1", "aphe": "v2", "pvp": "v3", "tp": "v4"}),
}


@pytest.mark.parametrize("case", SUGGESTIONS)
def test_suggest(case):
    rows, expected = SUGGESTIONS[case]
    assert dicom.suggest(volumes_of(rows)) == expected


def test_suggest_only_requested_sequences():
    rows, _ = SUGGESTIONS["siemens, phases named"]
    assert dicom.suggest(volumes_of(rows), ["pre", "hbp", "in"]) == {"pre": "v9", "hbp": "v14", "in": "v2"}
