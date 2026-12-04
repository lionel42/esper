"""The GUI maps the masses as measured (GCwerks scans: 69.2 ... 69.6) to unit masses as the
processing does (``esper.target_index.unit_mass``): spectra, main ion, search."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from esper import db
from esper.gui.data import EsperData
from esper.gui.settings import Intensity

RT = 300.0
# compound 0 of a scan run: two peaks on m/z 69 (measured 69.4 and 69.6), one on 85
PEAKS = [(0, 69.4, 30.0), (1, 69.6, 10.0), (2, 85.0, 20.0)]  # peak_idx, mass, height


def scan_data(tmp_path) -> EsperData:
    """A data directory with one scan run: compound 0 at ``RT`` with ``PEAKS``."""
    con = db.connect(tmp_path, create=True)
    t = np.arange(250.0, 350.0, 0.5)
    shape = np.exp(-0.5 * ((t - RT) / 2.0) ** 2)
    frame = pd.DataFrame(
        {f"{m:g}": h * shape for _, m, h in PEAKS} | {"tic": 60 * shape}, index=t
    )
    frame.index.name = "rt"
    db.chromatograms_dir(tmp_path).mkdir()
    frame.to_parquet(db.chromatograms_dir(tmp_path) / "scan.parquet")
    con.execute(
        "INSERT INTO measurement (measurement_id, name, acq_datetime, chromatogram_file,"
        " source_dir, source_mtime, source_size, imported_at)"
        " VALUES (1, '260112.2224.std.9.scan', '2026-01-12T22:24:00',"
        " 'chromatograms/scan.parquet', '', 0, 0, '')"
    )
    con.execute(
        "INSERT INTO compound (measurement_id, compound_idx, rt_mean_s, prominence_sum)"
        " VALUES (1, 0, ?, 1)",
        (RT,),
    )
    for idx, mass, height in PEAKS:
        con.execute(
            "INSERT INTO peak (measurement_id, peak_idx, compound_idx, mass, rt_s, height,"
            " prominence, start_s, stop_s, left_base_s, right_base_s, fit_area)"
            " VALUES (1, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                idx,
                mass,
                RT,
                height,
                height,
                RT - 2.4,
                RT + 2.4,
                RT - 10,
                RT + 10,
                height,
            ),
        )
    con.commit()
    con.close()
    return EsperData(tmp_path)


@pytest.fixture
def data(tmp_path):
    data = scan_data(tmp_path)
    yield data
    data.close()


@pytest.mark.parametrize("intensity", list(Intensity))
def test_compound_spectrum_on_unit_masses(data, intensity):
    """69.4 and 69.6 are m/z 69 (69.6 not rounded to 70), and the area is read in the
    chromatograms of the masses as measured (none left out)."""
    spectrum = data.compound_spectrum(1, 0, intensity)
    assert spectrum.mz.tolist() == [69, 85]
    on_69, on_85 = spectrum.intensities
    assert on_69 == pytest.approx(2 * on_85, rel=1e-6)  # 30 + 10 against 20


def test_main_ion_is_a_unit_mass(data):
    assert data.main_ion(1, 0) == 69
    assert data.main_ions(1).tolist() == [69]


def test_search_finds_the_masses_measured(data):
    """A unit mass finds its masses measured, given as the unit mass."""
    found = data.search([69], "rt", RT - 5, RT + 5)
    assert sorted(found["peak_idx"]) == [0, 1]
    assert found["mass"].tolist() == [69, 69]
    assert data.search([70], "rt", RT - 5, RT + 5).empty
    assert data.search([], "rt", RT - 5, RT + 5).empty


def test_search_masses_parsed_as_unit_masses():
    pytest.importorskip("PySide6.QtWidgets")
    from esper.gui.views.search import parse_masses

    assert parse_masses("85, 87 101-103") == [85, 87, 101, 102, 103]
    assert parse_masses("69.4 69.6, 85") == [69, 85]
