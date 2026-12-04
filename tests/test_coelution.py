"""Co-elution step of suspect screening (esper.processing.coelution) and the split of the
ions the two compounds share by the fit (esper.fitting.split_shared_ions)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from peaxart.shapes import peak_shape

from esper import db
from esper.fitting import (
    CONVENTION,
    SOURCE_EXTRACTION,
    SOURCE_FIT,
    read_coelutions,
    split_compound,
    split_shared_ions,
    store_coelutions,
)
from esper.libraries import Library, LibraryCollection, Processing, Spectrum
from esper.processing.coelution import (
    Coelution,
    CoelutionConfig,
    SpectrumMatrix,
    find_coelutions,
    split,
    with_shared,
)
from esper.processing.config import processing_config

# Two targets 1 RI apart (as CH3Br and 1-butene), both with ion 39; a target far away;
# a spectrum of two ions without RI (as Kr+2only)
SPECTRA = {
    "CH3Br": {94: 100, 96: 95, 93: 12, 79: 10, 81: 10, 39: 30},
    "1-butene": {41: 100, 56: 45, 39: 40, 55: 20, 27: 20, 29: 10, 53: 10},
    "CFC-11": {101: 100, 103: 65, 66: 15},
    "Kr2": {42: 100, 43: 30},
}
RI = {"CH3Br": 456.0, "1-butene": 455.0, "CFC-11": 600.0}


class _Targets:
    """target_of and the RI table of a TargetIndex."""

    table = pd.DataFrame({"ri": RI})

    def target_of(self, name):
        return name if name in RI else None


def _libraries() -> LibraryCollection:
    libraries = LibraryCollection([Library("nist_ei", None)], Processing(cutoff_mass=0))
    libraries._spectra["nist_ei"] = {
        name: Spectrum.from_pairs(list(s), list(s.values()))
        for name, s in SPECTRA.items()
    }
    return libraries


def _spectra() -> SpectrumMatrix:
    return SpectrumMatrix(_libraries(), _Targets())


def _compound(mix: dict[str, float], ri: float = 455.5, single: float = 0.75):
    """One compound (0) whose peaks are the mix of the spectra (name: amount), not
    identified, with an RI; its best single candidate scores ``single``."""
    heights: dict[int, float] = {}
    for name, amount in mix.items():
        for mass, h in SPECTRA[name].items():
            heights[mass] = heights.get(mass, 0.0) + amount * h
    peaks = pd.DataFrame(
        {
            "compound_idx": 0,
            "mass": list(heights),
            "height": list(heights.values()),
            "prominence": list(heights.values()),
            "rt_s": 100.0,
            "start_s": 98.0,
            "stop_s": 102.0,
            "is_max_of_cmp": 0,
        }
    )
    compounds = pd.DataFrame(
        {
            "rt_mean_s": [100.0],
            "valid_candidate": [0],
            "is_ref_ri": [0],
            "retention_index": [ri],
        },
        index=pd.Index([0], name="compound_idx"),
    )
    candidates = pd.DataFrame(
        {"compound_idx": [0], "is_best": [1], "score_combined": [single]}
    )
    return peaks, compounds, candidates


def _find(mix, config=CoelutionConfig(), **kwargs):
    peaks, compounds, candidates = _compound(mix, **kwargs)
    return find_coelutions(peaks, compounds, candidates, _spectra(), config, 10.0)


def test_two_compounds_at_the_ri_are_found():
    (c,) = _find({"CH3Br": 0.4, "1-butene": 0.6})
    names = {c.main_ref, c.partner_ref}
    assert names == {"nist_CH3Br", "nist_1-butene"}
    assert c.score > 0.99 and c.fit > 0.99 and c.single_score == 0.75
    # the ions of each compound, and 39 that both explain
    of_main = {m for m, f in c.fractions.items() if f >= 0.5}
    ch3br = {94, 96, 93, 79, 81}
    assert (
        ch3br <= of_main
        if c.main_ref == "nist_CH3Br"
        else ch3br <= set(c.partner_masses)
    )
    assert list(c.shared) == [39]
    assert c.shared[39] == pytest.approx(
        (0.4 * 30 if c.main_ref == "nist_CH3Br" else 0.6 * 40) / (0.4 * 30 + 0.6 * 40),
        rel=1e-3,
    )


def test_one_compound_is_not_split():
    assert _find({"1-butene": 1.0}, single=0.99) == []


def test_no_pair_far_from_the_ri():
    """The main candidate is within ri_window of the compound's RI: not at RI 480."""
    assert _find({"CH3Br": 0.4, "1-butene": 0.6}, ri=480.0) == []


def test_partner_needs_an_ri():
    """A spectrum without RI (Kr2: no target) is never a partner, however well it fits;
    nor a target out of the RI window (CFC-11)."""
    assert _find({"1-butene": 0.7, "Kr2": 0.3}) == []
    assert _find({"1-butene": 0.7, "CFC-11": 0.3}) == []


def test_identified_compounds_are_not_tried():
    peaks, compounds, candidates = _compound({"CH3Br": 0.4, "1-butene": 0.6})
    compounds["valid_candidate"] = 1
    assert (
        find_coelutions(peaks, compounds, candidates, _spectra(), CoelutionConfig(), 10)
        == []
    )


def test_split_moves_the_partner_ions():
    peaks, compounds, candidates = _compound({"CH3Br": 0.4, "1-butene": 0.6})
    coelutions = find_coelutions(
        peaks, compounds, candidates, _spectra(), CoelutionConfig(), 10.0
    )
    peaks, compounds = split(peaks, compounds, coelutions)
    (c,) = coelutions
    assert c.partner_idx == 1 and compounds.index.tolist() == [0, 1]
    moved = sorted(peaks.loc[peaks["compound_idx"] == 1, "mass"])
    assert moved == c.partner_masses
    assert compounds.loc[1, "n_peaks"] == len(moved)
    assert compounds.loc[0, "n_peaks"] == len(peaks) - len(moved)


def test_shared_ions_given_to_both_to_identify():
    """To identify the two compounds, a shared ion (one peak, of either) is given to both
    by the fraction of the spectra; the others are left."""
    peaks = pd.DataFrame(
        {
            "compound_idx": [0, 1, 1],
            "mass": [94, 41, 39],
            "height": [100.0, 200.0, 90.0],
            "prominence": [100.0, 200.0, 90.0],
        }
    )
    c = Coelution(0, "a", "b", 0.95, 0.96, 0.7, 0.4, 0.9, {39: 1 / 3}, 1, 0.0)
    out = with_shared(peaks, [c])
    of_39 = out[out["mass"] == 39].set_index("compound_idx")["height"]
    assert of_39.to_dict() == pytest.approx({1: 60.0, 0: 30.0})
    assert out[out["mass"] != 39].equals(peaks[peaks["mass"] != 39])
    assert with_shared(peaks, []) is peaks


def test_config():
    config = processing_config({"coelution": {"ri_window": 5, "enabled": False}})
    assert config.coelution.ri_window == 5.0 and not config.coelution.enabled
    assert processing_config(None).coelution == CoelutionConfig()


def test_row_round_trip():
    c = Coelution(
        3, "nist_A", "nist_B", 0.95, 0.96, 0.7, 0.6, 0.9, {39: 0.4, 94: 0.0}, 7
    )
    row = c.row()
    assert json.loads(row["shared_ions"]) == {"39": 0.4}  # 94: the partner's alone
    from esper.processing.coelution import from_rows

    (back,) = from_rows(pd.DataFrame([row]))
    assert back.partner_idx == 7 and back.shared == {39: 0.4}


# --- the shared ions in the fit ---------------------------------------------------------

SHAPE = peak_shape("emg", CONVENTION)
SIGMA, TAIL = 0.6, 0.05


def _fitted_row(compound_idx, mass, rt, height, peak_idx):
    """A peak fitted alone (the fit columns of the peak table), of the EMG shape."""
    rt_apex, height_apex = SHAPE.apex(height, rt, SIGMA, TAIL)
    return {
        "peak_idx": peak_idx,
        "compound_idx": compound_idx,
        "mass": mass,
        "rt_s": rt_apex,
        "height": height_apex,
        "prominence": height_apex,
        "source": SOURCE_EXTRACTION,
        "is_max_of_cmp": 0,
        "start_s": rt - 3.0,
        "stop_s": rt + 3.0,
        "fit_rt_s": rt_apex,
        "fit_rt_u_s": 0.01,
        "fit_height": height_apex,
        "fit_height_u": 1.0,
        "fit_sigma_s": SIGMA,
        "fit_tailing": TAIL,
        "fit_baseline": 0.0,
        "fit_baseline_slope": 0.0,
        "fit_area": SHAPE.area(height, SIGMA, TAIL),
        "fit_area_u": 1.0,
        "fit_sn": 100.0,
        "fit_shape": "emg",
        "fit_shape_rt_s": rt,
        "fit_shape_height": height,
        "fit_override_id": np.nan,
    }


def _shared_run(rt_a: float, rt_b: float):
    """Compound 0 at rt_a (ion 94), compound 1 at rt_b (ion 41) and their ion 39 (1000
    of 0 and 2000 of 1), fitted as one peak of compound 0."""
    t = np.arange(80.0, 120.0, 0.05)
    rng = np.random.default_rng(0)
    signal = {
        "94": SHAPE.value(t, 5000.0, rt_a, SIGMA, TAIL),
        "41": SHAPE.value(t, 8000.0, rt_b, SIGMA, TAIL),
        "39": SHAPE.value(t, 1000.0, rt_a, SIGMA, TAIL)
        + SHAPE.value(t, 2000.0, rt_b, SIGMA, TAIL),
    }
    frame = pd.DataFrame(
        {m: y + 20.0 + rng.normal(0, 2.0, len(t)) for m, y in signal.items()},
        index=pd.Index(t, name="rt"),
    )
    middle = 0.5 * (rt_a + rt_b)
    table = pd.DataFrame(
        [
            _fitted_row(0, 94, rt_a, 5000.0, 0),
            _fitted_row(1, 41, rt_b, 8000.0, 1),
            _fitted_row(0, 39, middle, 2900.0, 2),
        ]
    ).set_index("peak_idx")
    table["fit_baseline"] = 20.0
    return frame, table


def _pair(shared_fraction_of_main: float = 1 / 3) -> Coelution:
    return Coelution(
        0, "nist_CH3Br", "nist_1-butene", 0.95, 0.97, 0.7, 0.4, 0.95,
        {39: shared_fraction_of_main}, partner_idx=1, shared_fraction=0.0,
    )  # fmt: skip


def test_shared_ion_split_by_the_shapes():
    """0.3 s apart (half a width): ion 39 fitted again with two peaks fixed at the
    compounds' rts gets back its 1000 and 2000."""
    frame, table = _shared_run(100.0, 100.3)
    out = split_shared_ions(table, frame, [_pair()], next_peak_idx=10)
    assert out.index.tolist() == [0, 1, 2, 10]
    main, partner = out.loc[2], out.loc[10]
    assert (main["compound_idx"], partner["compound_idx"]) == (0, 1)
    assert main["source"] == partner["source"] == SOURCE_FIT
    assert main["fit_shape_height"] == pytest.approx(1000.0, rel=0.03)
    assert partner["fit_shape_height"] == pytest.approx(2000.0, rel=0.03)
    assert partner["fit_area"] == pytest.approx(
        SHAPE.area(2000.0, SIGMA, TAIL), rel=0.03
    )
    assert partner["fit_shape_rt_s"] == pytest.approx(100.3)
    assert np.isnan(main["start_s"])  # the extraction bounds are of the unsplit peak
    # the other peaks are left as they are (their compounds' largest peak set again)
    others = out.loc[[0, 1]].drop(columns="is_max_of_cmp")
    pd.testing.assert_frame_equal(
        others, table.loc[[0, 1]].drop(columns="is_max_of_cmp"), check_dtype=False
    )


def test_shared_ion_split_by_the_spectra_when_too_close():
    """At the same rt the chromatogram cannot tell them apart: the fitted peak is split
    by the fraction of the spectra."""
    frame, table = _shared_run(100.0, 100.0)
    out = split_shared_ions(table, frame, [_pair(0.25)], next_peak_idx=10)
    assert out.loc[2, "fit_area"] == pytest.approx(0.25 * table.loc[2, "fit_area"])
    assert out.loc[10, "fit_area"] == pytest.approx(0.75 * table.loc[2, "fit_area"])
    assert out.loc[10, "fit_rt_s"] == table.loc[2, "fit_rt_s"]


def test_shared_ion_resolved_by_the_fit_is_left():
    frame, table = _shared_run(100.0, 100.3)
    two = pd.concat([table, table.loc[[2]].rename(index={2: 3}).assign(compound_idx=1)])
    out = split_shared_ions(two, frame, [_pair()], next_peak_idx=10)
    pd.testing.assert_frame_equal(out, two)


# --- stored runs ---------------------------------------------------------------------------


@pytest.fixture
def stored(tmp_path):
    """A fitted measurement: compound 0 with the ions of two compounds (94 and 41, 0.3 s
    apart) and their ion 39, and its chromatograms."""
    frame, table = _shared_run(100.0, 100.3)
    table.loc[1, "compound_idx"] = 0
    (tmp_path / "esper.yaml").write_text("instrument: gcwerks\n")
    (tmp_path / "chromatograms").mkdir()
    frame.rename(columns=str).to_parquet(tmp_path / "chromatograms" / "run.parquet")
    con = db.connect(tmp_path, create=True)
    with con:
        con.execute(
            "INSERT INTO measurement (measurement_id, name, acq_datetime,"
            " chromatogram_file, source_dir, source_mtime, source_size, imported_at,"
            " fit_version) VALUES (1, '250101.0000.air.1', '2025-01-01T00:00:00',"
            " 'chromatograms/run.parquet', 'src', 0, 0, '2025-01-02', 5)"
        )
        db.insert(
            con,
            "compound",
            pd.DataFrame(
                {
                    "measurement_id": [1],
                    "compound_idx": [0],
                    "rt_mean_s": [100.1],
                    "n_peaks": [3],
                    "retention_index": [455.5],
                    "valid_candidate": [0],
                    "compound_name": ["1-butene"],
                }
            ),
        )
        columns = set(db.table_columns(con, "peak"))
        db.insert(
            con,
            "peak",
            table[[c for c in table.columns if c in columns]]
            .assign(measurement_id=1)
            .reset_index(),
        )
    yield tmp_path, con
    con.close()


def test_split_compound_of_a_stored_run(stored):
    data_dir, con = stored
    c = Coelution(
        0, "nist_CH3Br", "nist_1-butene", 0.95, 0.97, 0.7, 0.4, 0.95,
        {94: 1.0, 41: 0.0, 39: 1 / 3},
    )  # fmt: skip
    assert split_compound(con, 1, c, data_dir) == 1
    peaks = pd.read_sql("SELECT * FROM peak ORDER BY peak_idx", con)
    # 39 is mostly the partner's: it goes to its compound, which keeps the row
    assert peaks[["peak_idx", "compound_idx", "mass"]].values.tolist() == [
        [0, 0, 94],
        [1, 1, 41],
        [2, 1, 39],
        [3, 0, 39],
    ]
    assert peaks.loc[2, "fit_shape_height"] == pytest.approx(2000.0, rel=0.03)
    assert peaks.loc[3, "fit_shape_height"] == pytest.approx(1000.0, rel=0.03)
    assert (peaks.loc[[2, 3], "source"] == SOURCE_FIT).all()
    # the shared ion as extracted (now of the partner) is kept, to fit the run again
    kept = con.execute("SELECT peak_idx, compound_idx FROM extraction_peak").fetchall()
    assert kept == [(2, 1)]
    compounds = con.execute(
        "SELECT compound_idx, n_peaks, retention_index FROM compound ORDER BY 1"
    ).fetchall()
    assert compounds == [(0, 2, 455.5), (1, 2, 455.5)]
    (stored_pair,) = read_coelutions(con, 1)
    assert (stored_pair.compound_idx, stored_pair.partner_idx) == (0, 1)
    assert stored_pair.shared == pytest.approx({39: 1 / 3}, rel=1e-3)
    # the partner's compound deleted: its co-elution with it
    with con:
        con.execute("DELETE FROM compound WHERE compound_idx = 1")
    assert read_coelutions(con, 1) == []


def test_fit_splits_the_shared_ions_again(stored):
    """Fitting the run again (from the extraction) splits the shared ion again."""
    from esper.fitting import fit_measurement

    data_dir, con = stored
    c = Coelution(
        0, "nist_CH3Br", "nist_1-butene", 0.95, 0.97, 0.7, 0.4, 0.95,
        {94: 1.0, 41: 0.0, 39: 1 / 3},
    )  # fmt: skip
    split_compound(con, 1, c, data_dir)
    table = fit_measurement(con, 1, data_dir, workers=1)
    of_39 = table[table["mass"] == 39].sort_values("compound_idx")
    assert of_39["compound_idx"].tolist() == [0, 1]
    assert of_39["fit_shape_height"].tolist() == pytest.approx(
        [1000.0, 2000.0], rel=0.05
    )


def test_give_peaks_of_a_stored_run(stored):
    """Peaks given for good (fragments of identified neighbours): the compound left
    without a peak is deleted, the one that takes them gets its summaries again, the
    shared ions of a pair stored already are added to its co-elution."""
    from esper.fitting import give_peaks

    _, con = stored
    with con:
        db.insert(
            con,
            "compound",
            pd.DataFrame(
                {
                    "measurement_id": 1,
                    "compound_idx": [1, 2],
                    "rt_mean_s": [100.3, 103.0],
                    "valid_candidate": [0, 1],
                }
            ),
        )
        con.execute("UPDATE peak SET compound_idx = 1 WHERE peak_idx = 1")
    give_peaks(con, 1, {}, [])  # nothing
    stored_pair = Coelution(0, "nist_X", "nist_Y", 0, 0, 0, 0, 0, {94: 0.5}, 2)
    with con:
        store_coelutions(con, 1, [stored_pair])
    new = Coelution(0, "nist_X", "nist_Y", 0, 0, 0, 0, 0, {41: 0.7}, 2)
    give_peaks(con, 1, {1: 0}, [new])
    compounds = con.execute(
        "SELECT compound_idx, n_peaks FROM compound ORDER BY 1"
    ).fetchall()
    assert compounds == [(0, 3), (2, None)]
    assert con.execute(
        "SELECT compound_idx FROM peak WHERE peak_idx = 1"
    ).fetchone() == (0,)
    (pair,) = read_coelutions(con, 1)
    assert pair.shared == pytest.approx({94: 0.5, 41: 0.7})
    counts = con.execute("SELECT n_compounds FROM measurement").fetchone()
    assert counts == (2,)
