"""Screening rules after the identification (esper.processing.rules)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from esper import db
from esper.libraries import Library, LibraryCollection, Processing, Spectrum
from esper.processing.config import processing_config
from esper.processing.rules import (
    CompoundRule,
    compound_rules,
    drop_unfitted_single_peaks,
    give,
    main_traces,
    merge,
    name_compounds,
    neighbour_fragments,
    noise_merges,
    same_shape,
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


def _saturated():
    """``_run`` with an artefact of CF4 in its range (4, m/z 250: its shape, not in its
    spectrum), and their chromatograms: CF4, its 50 and the artefact of the same shape,
    the 44 a narrow peak 1.5 s after its apex (a coeluting compound)."""
    peaks, compounds, candidates = _run()
    peaks.loc[4] = [4, 250, 30.0, 100.0, 30.0, 1]
    compounds.loc[4] = [100.0, 98.5, 101.5, 1, 30.0, np.nan, 250, 0]
    t = np.arange(80.0, 130.0, 0.1)

    def gauss(rt, sigma):
        return np.exp(-0.5 * ((t - rt) / sigma) ** 2)

    frame = pd.DataFrame(
        {
            "69": 1000 * gauss(100, 0.8),
            "50": 120 * gauss(100, 0.8),
            "44": 300 * gauss(101.5, 0.25),
            "31": 50 * gauss(104, 0.5),
            "250": 30 * gauss(100, 0.8),
        },
        index=t,
    )
    return peaks, compounds, candidates, main_traces(frame, peaks)


def test_saturated_compound_takes_its_pieces_of_its_shape():
    """With at least saturation_pieces unidentified compounds in its range, an identified
    compound takes those of its shape, also those that make its match worse (the 250
    here), not the others (the 44: the rule of the match)."""
    peaks, compounds, candidates, trace = _saturated()
    libraries = _Libraries()

    def merges(*args):
        return noise_merges(peaks, compounds, candidates, libraries, *args)

    assert merges(4, 0.0, trace) == {0: [1]}  # 3 pieces: not saturated
    assert merges(3, 0.0, trace) == {0: [1, 4]}
    # unless it would no longer be identified: the rule of the match then
    assert merges(3, 0.999, trace) == {0: [1]}
    # without chromatograms: none saturated
    assert merges(3, 0.0) == {0: [1]}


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


# --- compound rules -----------------------------------------------------------------


def _water():
    """Water of 261202.0359.air.1 in pieces: its 20 (0) and its 19 (2, the largest), best
    candidate H2O a bit beyond max_ri_diff, not identified; its 18 (3, in range, best
    candidate something else); CH2Cl2 (1, identified, in range); an unidentified compound
    after its range (4); one of best candidate H2O far from its RI (5); in its range, a
    narrow peak on top of it (6, m/z 54) and a compound that coelutes with it, its apex
    2 s later (7, m/z 57)."""
    compounds = pd.DataFrame(
        {
            "rt_mean_s": [
                1667.2,
                1664.5,
                1665.6,
                1665.0,
                1680.0,
                2500.0,
                1665.5,
                1667.0,
            ],
            "start_mean_s": [
                1663.5,
                1663.8,
                1663.6,
                1663.7,
                1679.0,
                2499.0,
                1664.8,
                1664.0,
            ],
            "stop_mean_s": [
                1675.0,
                1665.2,
                1671.4,
                1667.0,
                1681.0,
                2501.0,
                1666.2,
                1670.5,
            ],
            "prominence_sum": [
                78000.0,
                900.0,
                187000.0,
                750.0,
                500.0,
                300.0,
                500.0,
                900.0,
            ],
            "compound_name": [None, "CH2Cl2", None, None, None, None, None, None],
            "valid_candidate": [0, 1, 0, 0, 0, 0, 0, 0],
        },
        index=pd.Index(range(8), name="compound_idx"),
    )
    candidates = pd.DataFrame(
        {
            "compound_idx": range(8),
            "candidate_name": [
                "H2O", "CH2Cl2", "H2O", "Ms_Dalia", "allene", "H2O", "1,3-butadiene",
                "2,2,4-trimethylpentane",
            ],
            "is_best": 1,
            "ri_diff": [-9.8, 0.5, -11.5, -9.8, 3.0, 250.0, 2.0, 5.0],
        }
    )  # fmt: skip
    return compounds, candidates


def _water_traces():
    """The chromatograms of ``_water`` (a steep front at 1663.5 s and a long tail; the
    narrow peak, the coeluting compound) and the mass of the highest peak of each."""
    t = np.arange(1600.0, 1720.0, 0.13)
    rng = np.random.default_rng(0)
    after = np.clip(t - 1663.5, 0, None)
    water = (1 - np.exp(-after / 0.4)) * np.exp(-after / 5.0)

    def gauss(rt, sigma):
        return np.exp(-0.5 * ((t - rt) / sigma) ** 2)

    frame = pd.DataFrame(
        {
            "18": 100 * water,
            "19": 1000 * water,
            "20": 400 * water,
            "54": 50 * gauss(1665.5, 0.4),
            "57": 30 * water + 100 * gauss(1667.5, 1.5),
        },
        index=t,
    )
    frame += rng.normal(0, 1, frame.shape) + 20  # noise on a baseline
    peaks = pd.DataFrame(
        {"compound_idx": [0, 2, 3, 6, 7], "mass": [20.0, 19.0, 18.0, 54.0, 57.0]}
    ).assign(height=100.0)
    return frame, peaks


def _rules(compounds, candidates, **kwargs):
    frame, peaks = _water_traces()
    return compound_rules(
        compounds,
        candidates,
        {"H2O": CompoundRule()},
        trace=main_traces(frame, peaks),
        **kwargs,
    )


def test_compound_rule_merges_and_names_the_pieces():
    compounds, candidates = _water()
    merges, names = _rules(compounds, candidates)
    # the anchor is 2 (largest); the lowest index is the main one (as merge_compounds);
    # of those in range only 3, of its shape: not 6 (narrow) nor 7 (later apex)
    assert merges == {0: [2, 3]}
    assert names == {0: "H2O"}
    named = name_compounds(compounds, names)
    assert named.loc[0, ["compound_name", "valid_candidate"]].tolist() == ["H2O", 1]
    assert named.loc[1, "compound_name"] == "CH2Cl2"  # identified: not taken
    # without chromatograms: only the compounds of the target
    merges, _ = compound_rules(compounds, candidates, {"H2O": CompoundRule()})
    assert merges == {0: [2]}


def test_same_shape():
    frame, _ = _water_traces()
    t = frame.index.to_numpy()
    ref = frame["19"].to_numpy() - 20
    assert same_shape(t, frame["18"].to_numpy() - 20, ref, 7.8)
    assert same_shape(t, frame["20"].to_numpy() - 20, ref, 7.8)
    assert not same_shape(t, frame["54"].to_numpy() - 20, ref, 7.8)
    assert not same_shape(t, frame["57"].to_numpy() - 20, ref, 7.8)
    # the same shape later (its rise 1.5 s after): not
    assert not same_shape(t, np.interp(t - 1.5, t, ref), ref, 7.8)
    assert not same_shape(t, np.zeros_like(t), ref, 7.8)


def test_compound_rule_keeps_and_aliases():
    compounds, candidates = _water()
    merges, _ = _rules(compounds, candidates, keep=[3])
    assert merges == {0: [2]}
    # the target of a candidate name (alias)
    candidates["candidate_name"] = candidates["candidate_name"].replace("H2O", "water")
    merges, names = _rules(compounds, candidates, target_of={"water": "H2O"}.get)
    assert merges == {0: [2, 3]} and names == {0: "H2O"}


def test_compound_rule_without_retention_index():
    compounds, candidates = _water()
    candidates["ri_diff"] = np.nan
    # no RI and no expected rt: no anchor
    assert _rules(compounds, candidates) == ({}, {})
    # within the window of its expected rt: 0, 2 (not 5, at 2500 s)
    merges, _ = _rules(compounds, candidates, expected=lambda target: (1666.0, 20.0))
    assert merges == {0: [2, 3]}


def test_compound_rule_of_a_named_compound():
    """Target search (no candidates): the compound named the target takes its pieces."""
    compounds, _ = _water()
    compounds.loc[2, ["compound_name", "valid_candidate"]] = ["H2O", 1]
    merges, names = _rules(compounds, None)
    assert merges == {0: [2, 3]} and names == {0: "H2O"}  # 0 by its shape
    # a target found nowhere: nothing
    assert compound_rules(compounds, None, {"CO2-A": CompoundRule()}) == ({}, {})


def test_compound_rules_config():
    config = processing_config(
        {"rules": {"compounds": {"H2O": {"tailing_max": 10}, "Xe-A": None}}}
    )
    assert config.rules.compounds == {
        "H2O": CompoundRule(tailing_max=10),
        "Xe-A": CompoundRule(),
    }
    assert config.rules.tailing_max() == {"H2O": 10}
    with pytest.raises(ValueError, match="unknown tail"):
        processing_config({"rules": {"compounds": {"H2O": {"tail": 10}}}})
    with pytest.raises(ValueError, match="expected targets"):
        processing_config({"rules": {"compounds": ["H2O"]}})
