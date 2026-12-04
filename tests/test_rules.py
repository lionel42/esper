"""Screening rules after the identification (esper.processing.rules)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from esper import db
from esper.libraries import Library, LibraryCollection, Processing, Spectrum
from esper.processing.config import processing_config
from esper.processing.rules import (
    drop_unfitted_single_peaks,
    give,
    merge,
    neighbour_fragments,
    noise_merges,
)


class _Libraries(LibraryCollection):
    """One library in memory: CF4 (69, 50, 31) and N2O (44, 30)."""

    def __init__(self):
        super().__init__([Library("nist_ei", None)], Processing(cutoff_mass=0))
        self._spectra["nist_ei"] = {
            "CF4": Spectrum.from_pairs([69, 50, 31], [100, 12, 5]),
            "N2O": Spectrum.from_pairs([44, 30], [100, 31]),
        }


def _run():
    """CF4 at 100 s split in three compounds: its 69 (0, identified), its 50 (1, in
    range: merged), a 44 (2, in range, not of CF4: not merged); its 31 out of range (3)."""
    peaks = pd.DataFrame(
        {
            "compound_idx": [0, 1, 2, 3],
            "mass": [69, 50, 44, 31],
            "height": [1000.0, 120.0, 300.0, 50.0],
            "rt_s": [100.0, 100.5, 100.2, 104.0],
            "prominence": [1000.0, 120.0, 300.0, 50.0],
            "is_max_of_cmp": [1, 1, 1, 1],
        }
    )
    compounds = pd.DataFrame(
        {
            "rt_mean_s": [100.0, 100.5, 100.2, 104.0],
            "start_mean_s": [98.0, 99.0, 99.0, 103.0],
            "stop_mean_s": [102.0, 102.0, 101.0, 105.0],
            "n_peaks": 1,
            "prominence_sum": [1000.0, 120.0, 300.0, 50.0],
            "rt_std_s": np.nan,
            "main_ion_mass": [69, 50, 44, 31],
            "valid_candidate": [1, 0, 0, 0],
        },
        index=pd.Index(range(4), name="compound_idx"),
    )
    candidates = pd.DataFrame(
        {"compound_idx": [0, 2], "is_best": 1, "spectrum_ref": ["nist_CF4", "nist_N2O"]}
    )
    return peaks, compounds, candidates


def test_noise_merge():
    peaks, compounds, candidates = _run()
    merges = noise_merges(peaks, compounds, candidates, _Libraries())
    assert merges == {0: [1]}
    peaks, compounds = merge(peaks, compounds, merges)
    assert compounds.index.tolist() == [0, 2, 3]
    assert peaks["compound_idx"].tolist() == [0, 0, 2, 3]
    assert compounds.loc[
        0, ["n_peaks", "prominence_sum", "main_ion_mass"]
    ].tolist() == [
        2,
        1120.0,
        69,
    ]
    assert compounds.at[0, "rt_mean_s"] == 100.25
    assert compounds.at[0, "start_mean_s"] == 98.0  # the range kept (legacy)


def test_saturated_compound_takes_all_its_pieces():
    """With at least saturation_pieces unidentified compounds in its range, an identified
    compound takes them all, also those that make its match worse (the 44 here)."""
    peaks, compounds, candidates = _run()
    libraries = _Libraries()
    assert noise_merges(peaks, compounds, candidates, libraries, 3) == {0: [1]}
    assert noise_merges(peaks, compounds, candidates, libraries, 2) == {0: [1, 2]}
    # unless it would no longer be identified: the rule of the match then
    assert noise_merges(peaks, compounds, candidates, libraries, 2, 0.99) == {0: [1]}


def test_rules_config():
    assert processing_config(None).rules.noise_merge
    config = processing_config({"rules": {"noise_merge": False}})
    assert not config.rules.noise_merge and config.rules.drop_unfitted_single_peaks


def test_drop_unfitted_single_peaks(tmp_path):
    """Compounds of one peak the fit rejected: deleted with their peak, not those of
    more peaks, fitted, identified or identified by hand; nothing before the fit."""
    con = db.connect(tmp_path, create=True)
    with con:
        con.execute(
            "INSERT INTO measurement (measurement_id, name, source_dir, source_mtime,"
            " source_size, imported_at) VALUES (1, 'run', '', 0, 0, '')"
        )
        db.insert(
            con,
            "compound",
            pd.DataFrame(
                {
                    "measurement_id": 1,
                    "compound_idx": [0, 1, 2, 3, 4],
                    "rt_mean_s": [10.0, 20.0, 30.0, 40.0, 50.0],
                    "valid_candidate": [0, 0, 0, 0, 1],
                }
            ),
        )
        db.insert(
            con,
            "peak",
            pd.DataFrame(
                {
                    "measurement_id": 1,
                    "peak_idx": [0, 1, 2, 3, 4, 5],
                    # 0: one peak, not fitted; 1: one peak, fitted; 2: two peaks, one
                    # fitted; 3: one peak not fitted, identified by hand; 4: one peak
                    # not fitted, identified
                    "compound_idx": [0, 1, 2, 2, 3, 4],
                    "mass": 44,
                    "fit_rt_s": [np.nan, 20.0, 30.0, np.nan, np.nan, np.nan],
                }
            ),
        )
        con.execute(
            "INSERT INTO compound_identification (measurement_id, compound_idx, name,"
            " edited_at) VALUES (1, 3, 'x', '2026-11-27')"
        )
    assert drop_unfitted_single_peaks(con, 1) == 0  # not fitted
    with con:
        con.execute("UPDATE measurement SET fit_version = 5")
    assert drop_unfitted_single_peaks(con, 1) == 1
    compounds = [r[0] for r in con.execute("SELECT compound_idx FROM compound")]
    assert compounds == [1, 2, 3, 4]
    assert con.execute("SELECT count(*) FROM peak").fetchone() == (5,)
    counts = con.execute("SELECT n_peaks, n_compounds FROM measurement").fetchone()
    assert counts == (5, 4)
    con.close()


# --- fragments of identified neighbours ------------------------------------------------


class _Spectra:
    """A ``coelution.SpectrumMatrix`` of two isomers sharing 43 and 57: X (its full
    spectrum, and X-only of its own ion 70) and Y (its own ion 85)."""

    def __init__(self):
        self.keys = [("nist_ei", "X"), ("nist_ei", "X-only"), ("nist_ei", "Y")]
        self.main = np.array(["X", "X", "Y"], dtype=object)
        self.n_masses = 121
        self.matrix = np.zeros((3, self.n_masses))
        self.matrix[0, [43, 57, 70]] = [1.0, 0.5, 0.4]
        self.matrix[1, 70] = 1.0
        self.matrix[2, [43, 57, 85]] = [1.0, 0.8, 0.4]
        self.processing = Processing()

    def spectrum_ref(self, k):
        return f"nist_{self.keys[k][1]}"


class _Targets:
    def main_name(self, name):
        return {"X-only": "X"}.get(name, name) if isinstance(name, str) else None


def _neighbours():
    """X at 100 s (0, identified by X-only on its 70) and Y at 103 s (1, its 85), both of
    width 2 s; pieces: a 43 at X (2), a 57 between them (3), a 43 at Y (4), a 120 that
    neither has (5) and a 57 far larger than both expect (6)."""
    peaks = pd.DataFrame(
        {
            "compound_idx": [0, 1, 2, 3, 4, 5, 6],
            "mass": [70, 85, 43, 57, 43, 120, 57],
            "height": [400.0, 400.0, 900.0, 250.0, 900.0, 100.0, 5000.0],
            "rt_s": [100.0, 103.0, 100.2, 101.5, 102.9, 101.0, 101.4],
            "start_s": [99.0, 102.0, 99.2, 100.5, 101.9, 100.0, 100.4],
            "stop_s": [101.0, 104.0, 101.2, 102.5, 103.9, 102.0, 102.4],
            "prominence": [400.0, 400.0, 900.0, 250.0, 900.0, 100.0, 5000.0],
            "is_max_of_cmp": 1,
        },
        index=pd.RangeIndex(10, 17),
    )
    compounds = pd.DataFrame(
        {
            "rt_mean_s": peaks["rt_s"].to_numpy(),
            "start_mean_s": peaks["start_s"].to_numpy(),
            "stop_mean_s": peaks["stop_s"].to_numpy(),
            "n_peaks": 1,
            "prominence_sum": peaks["prominence"].to_numpy(),
            "main_ion_mass": peaks["mass"].to_numpy(),
            "valid_candidate": [1, 1, 0, 0, 0, 0, 0],
            "compound_name": ["X-only", "Y", None, None, None, None, None],
        },
        index=pd.Index(range(7), name="compound_idx"),
    )
    return peaks, compounds


def test_neighbour_fragments():
    """The pieces go to the neighbour by the full spectrum of its target (not X-only) and
    the rt distance; the 57 between both is shared (the larger part to Y, the main of the
    co-elution); the 120 (explained by none) and the too large 57 stay."""
    peaks, compounds = _neighbours()
    moves, coelutions = neighbour_fragments(peaks, compounds, _Spectra(), _Targets())
    assert moves == {12: 0, 13: 1, 14: 1}
    (c,) = coelutions
    assert (c.compound_idx, c.partner_idx) == (1, 0)
    assert (c.main_ref, c.partner_ref) == ("nist_Y", "nist_X")
    assert list(c.shared) == [57] and 0.5 < c.shared[57] < 0.8
    # given: the pieces' compounds are dropped, the neighbours get their summaries again
    given, kept = give(peaks, compounds, moves)
    assert kept.index.tolist() == [0, 1, 5, 6]
    assert kept.loc[[0, 1], "n_peaks"].tolist() == [2, 3]
    assert kept.at[0, "rt_mean_s"] == pytest.approx(100.1)


def test_neighbour_fragments_refused_and_one_peak_per_mass():
    """A neighbour that refuses (not identified again as its target) takes nothing: the
    57 goes whole to the other; the 43 at Y is too far from X for it. A neighbour that
    has a peak of a mass takes no other."""
    peaks, compounds = _neighbours()
    moves, coelutions = neighbour_fragments(
        peaks, compounds, _Spectra(), _Targets(), refused={1}
    )
    assert moves == {12: 0, 13: 0} and coelutions == []
    peaks.loc[10, "mass"] = 43  # X has a 43 of its own
    moves, _ = neighbour_fragments(peaks, compounds, _Spectra(), _Targets())
    assert 12 not in moves


def test_neighbour_fragments_keep_the_pairs_stored():
    """With a co-elution stored, its pair gets the new shared ions under its main."""
    from esper.processing.coelution import Coelution

    peaks, compounds = _neighbours()
    stored = Coelution(0, "nist_X", "nist_Y", 0, 0, 0, 0, 0, {29: 0.5}, 1)
    _, coelutions = neighbour_fragments(
        peaks, compounds, _Spectra(), _Targets(), coelutions=[stored]
    )
    (c,) = coelutions
    assert (c.compound_idx, c.partner_idx) == (0, 1)
    assert 0.2 < c.shared[57] < 0.5  # the fraction of X, the main
