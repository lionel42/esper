"""esper gcwerks-chromatograms: the m/z windows of the GCwerks peakid, summed in the h5 file."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import peaxart as px
import pytest
import twutils
from conftest import CAL, RT_APEX
from masscal import tof_to_mass

from esper.cli.main import main
from esper.gcwerks_chromatograms import (
    GCWerksChromatogramsConfig,
    chromatogram_windows,
    config_from,
    gcwerks_chromatograms,
    merge_windows,
    peakid_file,
    read_config,
    read_gcwerks_file,
    run_start,
    write_gcwerks_file,
)

# The synthetic run (conftest): 241007.0423.air.1, rt 0.2 to 80 s, peaks of m/z 69 and 100 at 40 s
PEAKID = """\
# Species  Retention  Window   Target   Qualifier  Qualifier
CF4        40.0       5.0      69.0000  100.0000   0.0
late       500.0      5.0      131.0000 0.0        0.0
"""
CONFIG = GCWerksChromatogramsConfig(min_half_window=10.0)


@pytest.fixture
def peakid_dir(tmp_path):
    directory = tmp_path / "peakid"
    directory.mkdir()
    (directory / "240101.0000").write_text(PEAKID)
    (directory / "241008.0000").write_text(
        "other 40.0 5.0 50.0 0.0 0.0\n"
    )  # after the run
    (directory / "initial").write_text("not a version\n")
    return directory


def test_peakid_version_of_the_run(h5_file, peakid_dir):
    start = run_start(twutils.TofFile(h5_file))
    assert start == pd.Timestamp(2024, 10, 7, 4, 23)
    assert peakid_file(peakid_dir, start).name == "240101.0000"
    assert peakid_file(peakid_dir, pd.Timestamp(2024, 10, 8)).name == "241008.0000"
    assert (
        peakid_file(peakid_dir / "241008.0000", start).name == "241008.0000"
    )  # one file: always
    with pytest.raises(ValueError, match="No version"):
        peakid_file(peakid_dir, pd.Timestamp(2023, 1, 1))


def test_merge_windows():
    assert merge_windows([(100, 200), (0, 50), (60, 70), (190, 250)], gap=30) == [
        (0, 70),
        (100, 250),
    ]
    assert merge_windows([(0, 50), (80, 90)], gap=30) == [(0, 50), (80, 90)]


def test_windows():
    peakid = pd.DataFrame(
        {
            "rt": [300.0, 340.0, 1000.0, 50.0, np.nan],
            "window": [10.0, 10.0, 200.0, 10.0, 10.0],
            "target_ion": [69.0, 69.0, 18.0100, 100.00001, 50.0],
            "qualifier_ion_1": [np.nan, 50.0, np.nan, np.nan, 1.0],
            "qualifier_ion_2": [np.nan] * 5,
        }
    )
    w = chromatogram_windows(peakid, GCWerksChromatogramsConfig())
    assert list(w["name"]) == ["18.0100", "50.0000", "69.0000", "100.0000"]
    rows = w.set_index("name")
    assert tuple(rows.loc["69.0000", ["rt_min", "rt_max"]]) == (
        220.0,
        420.0,
    )  # ± 80 s, merged
    assert tuple(rows.loc["18.0100", ["rt_min", "rt_max"]]) == (
        800.0,
        1200.0,
    )  # ± its window
    assert tuple(rows.loc["100.0000", ["rt_min", "rt_max"]]) == (
        0.0,
        130.0,
    )  # not before 0
    assert tuple(rows.loc["18.0100", ["mz_low", "mz_high"]]) == (
        17.5,
        18.5,
    )  # fixed interval
    assert rows.loc["69.0000", "mz_low"] == pytest.approx(68.95)
    assert rows.loc["69.0000", "mz_high"] == pytest.approx(69.05)


def test_chromatograms(h5_file, peakid_dir):
    result = gcwerks_chromatograms(h5_file, CONFIG, peakid=peakid_dir, block=37)
    c = result.chromatograms
    assert result.peakid.name == "240101.0000"
    assert list(c) == ["0", "69.0000", "100.0000", "131.0000"]
    run = twutils.TofFile(h5_file)
    intensity, rt = run.read()
    np.testing.assert_allclose(
        c["0"].to_numpy(), intensity.sum(axis=1, dtype=float), rtol=1e-9
    )
    assert len(c["0"]) == run.n_scans
    window = (rt >= 30.0) & (rt <= 50.0)  # 40 ± max(5, 10)
    np.testing.assert_array_equal(c["69.0000"].index, rt[window])
    # the calibration is the same at every rt: the points with 68.95 < m/z < 69.05
    mz = tof_to_mass(np.arange(run.n_points), CAL, "power")
    for name in ("69.0000", "100.0000"):
        m = float(name)
        inside = np.flatnonzero((mz > m - 0.05) & (mz < m + 0.05))
        expected = px.unit_mass_sums(
            intensity, np.array([[inside[0], inside[-1] + 1]])
        )[:, 0]
        np.testing.assert_allclose(c[name].to_numpy(), expected[window], rtol=1e-6)
    assert c["69.0000"].index[np.argmax(c["69.0000"].to_numpy())] == pytest.approx(
        RT_APEX, abs=0.5
    )
    assert c["131.0000"].empty  # its window is after the end of the run


def test_file_format(h5_file, peakid_dir, tmp_path):
    result = gcwerks_chromatograms(h5_file, CONFIG, peakid=peakid_dir)
    path = result.write(tmp_path / "out")
    assert path == tmp_path / "out" / "241007.0423.air.1"
    lines = path.read_text().splitlines()
    assert lines[0] == "mass 0"
    blocks = [line for line in lines if line.startswith("mass ")]
    assert blocks == ["mass 0", "mass 69.0000", "mass 100.0000", "mass 131.0000"]
    assert lines[-1] == "mass 131.0000"  # empty block
    values = [line for line in lines if not line.startswith("mass ")]
    assert all(re.fullmatch(r"-?\d+\.\d{2} -?\d+\.\d", line) for line in values)
    assert not list(path.parent.glob(".*"))  # no temporary file left
    back = read_gcwerks_file(path)
    for name, serie in result.chromatograms.items():
        np.testing.assert_allclose(back[name].index, serie.index, atol=0.005)
        np.testing.assert_allclose(back[name].to_numpy(), serie.to_numpy(), atol=0.05)


def test_write_rejects_nan(tmp_path):
    with pytest.raises(ValueError, match="not finite"):
        write_gcwerks_file(
            tmp_path / "x", {"0": pd.Series([1.0, np.nan], index=[0.0, 1.0])}
        )
    assert not (tmp_path / "x").exists()


def test_config(tmp_path):
    (tmp_path / "esper.yaml").write_text(
        "gcwerks_chromatograms:\n  peakid: peakid\n  output_dir: /out\n  min_half_window: 60\n"
        "  fixed_mz_windows:\n    95: [94.6, 95.4]\n"
    )
    config = read_config(tmp_path)
    assert config.peakid == tmp_path / "peakid" and str(config.output_dir) == "/out"
    assert config.min_half_window == 60.0 and config.fixed_mz_windows == {
        "95.0000": (94.6, 95.4)
    }
    assert read_config(tmp_path / "none") == GCWerksChromatogramsConfig()
    with pytest.raises(ValueError, match="unknown"):
        config_from({"peak_id": "x"})
    with pytest.raises(ValueError, match="low must be below high"):
        config_from({"fixed_mz_windows": {95: [95.4, 94.6]}})


def test_cli(h5_file, peakid_dir, tmp_path, capsys):
    out = tmp_path / "gcwerks"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "esper.yaml").write_text(
        f"gcwerks_chromatograms:\n  peakid: {peakid_dir}\n  output_dir: {out}\n  min_half_window: 10\n"
    )
    assert (
        main(["gcwerks-chromatograms", str(h5_file), "--data-dir", str(data_dir)]) == 0
    )
    path = out / "241007.0423.air.1"
    assert path.is_file()
    assert len(read_gcwerks_file(path)["69.0000"]) == 101  # 30 to 50 s, 0.2 s per scan
    path.write_text("old")
    assert (
        main(["gcwerks-chromatograms", str(h5_file), "--data-dir", str(data_dir)]) == 0
    )
    assert "exists, skipped" in capsys.readouterr().out and path.read_text() == "old"
    assert (
        main(["gcwerks-chromatograms", str(h5_file), "--data-dir", str(data_dir), "-f"])
        == 0
    )
    assert path.read_text().startswith("mass 0\n")
    assert (
        main(["gcwerks-chromatograms", str(h5_file)]) == 2
    )  # no peakid, no output directory
