"""Screening rules of the compounds of a run, after their identification (``processing:
rules:`` of the esper.yaml; step 7 of the refactoring plan).

- Noise merge (``noise_merge``, suspect screening; the legacy ``clean_noisy_compounds``):
  each identified compound, by index, takes the unidentified compounds after it whose rt
  is within its range (mean start to mean stop of its peaks) when its spectrum with
  theirs matches its best candidate better and on more masses (one at a time, each
  against the compound as merged so far). The merged compounds are then identified
  again. Saturation, from the data (user 2026-11-27, instead of the legacy list Xe-A,
  CO2-A, H2O): a compound with at least ``saturation_pieces`` such compounds in its
  range is taken as saturated (its large peaks break into pieces) and takes those of
  them of its shape (``same_shape``, its main ion and theirs; user 2026-12-08: all of
  them took the coeluting compounds of the 34 s range of a saturated H2O, e.g. a
  compound of 26000 at m/z 80/81, and CO2 under Kr), whatever the match gets, as long
  as it stays identified (score >= the ``suspect: min_score``; on v2/esper the count
  alone also took the coeluting compounds of e.g. cumene, which lost its
  identification); the others as the rule above. Without chromatograms, none
  saturated. Not ported: H2O merging when not identified.
- Fragments of identified neighbours (``neighbour_fragments``, suspect screening; after
  the noise merge): the peaks of the unidentified compounds go to the identified
  compounds around them that explain them, by the full spectrum of their target (not
  only the spectrum that named them: e.g. 3-methylhexane-only, its own ions 70-72) and
  by the rt distance to them. Isomers a few seconds apart (2- and 3-methylhexane) share
  most of their fragments: the detection groups those apart (a broad compound between
  them, pieces), and their match on the spectrum that named them cannot get better
  with them, so the noise merge never gives them back. A peak goes to the neighbour of
  most of what is expected there (the expected height of its mass, from the
  neighbour's own peaks, times a Gaussian of its width at the distance), shared with
  the second one when that one expects ``neighbour_min_share`` of it or more: the peak
  goes to the first and the pair is a co-elution of these shared ions
  (``esper.processing.coelution.Coelution``: both get their part to be identified, the
  fit splits it by their shapes). A neighbour takes a peak of a mass it has no peak of
  (one per mass), within ``neighbour_window_s``, not a peak larger than
  ``neighbour_max_excess`` times what is expected. A neighbour that is not identified
  again as the same target with what it is given takes nothing (the rule is done again
  without it: ``refused``).
- Compound rules (``compounds``, per target, of the instrument of the data directory; last,
  after the co-elutions): a target whose ions differ in shape is found in pieces by the
  detection (it groups the peaks of the same apex, start and stop), and its spectrum on
  this instrument may not match its library spectrum (e.g. H2O: its 17 and 18 are below the
  cutoff mass, its 19 is H3O+ of a shorter tail than its 20, H2(18)O+: three compounds,
  none named). The rule takes, around the compound whose best candidate is the target
  within ``RULE_RI_WINDOW`` of its RI (without RI: within the window of its expected rt;
  else the one named the target), the largest one: the anchor, and merges into it the
  other compounds of that best candidate there and the compounds in its range (mean start
  to mean stop) not identified as something else whose main ion has its shape
  (``same_shape``; not without chromatograms); the result is named the target, whatever
  its score and RI. Only the shape (user 2026-12-07, on 32 runs, H2O and acetone): the
  range alone (as the legacy grouping) took the narrow peaks on top of H2O (m/z 54, 297)
  and the coeluting compounds of acetone (2,2,4-trimethylpentane, 3-methylhexane,
  HCFO-1224yd), whose start and width are those of the pieces as well. A rule can also bound the tail of the fitted peaks of the compound
  (``CompoundRule.tailing_max``, e.g. 10: the EMG tail is at most 3 sigma by default).
  Not the compounds identified by hand, nor those of a co-elution.
- Unfitted one-peak compounds (``drop_unfitted_single_peaks``): after the fit, the
  compounds of a single peak that the fit rejected are deleted with their peak; not
  those identified (user 2026-11-27: the fit rejects some real peaks, e.g. on the tail
  of a large one) or identified by hand.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompoundRule:
    """The rule of one target (``rules: compounds: <target>:``, see the module): only what
    differs from the defaults is given (``H2O: {}``: merged and named)."""

    #: upper bound of the tail of its fitted peaks (EMG: tau / sigma; None: the fit's)
    tailing_max: float | None = None


#: A compound whose best candidate is the target of a rule is its anchor within this of
#: the RI of the target (its ``ri_diff``): wider than ``suspect: max_ri_diff`` (10), the
#: rt of a large peak (water) moves with its amount
RULE_RI_WINDOW = 30.0
#: ``same_shape``: smoothing of the traces (s), the least correlation of the smoothed
#: traces, the largest offsets of the half-height rise and of the apex (anchor widths).
#: On 32 runs (H2O, acetone), the pieces: correlation 0.93-0.99, rise within 0.05, apex
#: within 0.14; the coeluting compounds: correlation up to 0.98 (2,2,4-trimethylpentane
#: under acetone) but apex 0.11-0.31 later, or rise 0.12-0.23 later.
RULE_SMOOTH_S = 1.0
RULE_MIN_CORRELATION = 0.9
RULE_MAX_RISE = 0.1
RULE_MAX_APEX = 0.15


@dataclass(frozen=True)
class RulesConfig:
    #: merge the unidentified compounds into an identified one when they improve its match
    noise_merge: bool = True
    #: an identified compound with at least this many unidentified ones in its range is
    #: saturated: it takes those of its shape (0: none; v2/esper: the legacy saturators
    #: have a median of 15, the others 1, 99th percentile 21)
    saturation_pieces: int = 10
    #: delete the compounds of one peak that the fit rejected (and the peak)
    drop_unfitted_single_peaks: bool = True
    #: give the peaks of the unidentified compounds to the identified neighbours that
    #: explain them (by the full spectrum of their target and the rt distance)
    neighbour_fragments: bool = True
    #: s: the identified neighbours of a peak, around it
    neighbour_window_s: float = 4.0
    #: a second neighbour expecting this share of a peak or more shares it (else the
    #: first one takes it whole; below 0.5)
    neighbour_min_share: float = 0.2
    #: a peak larger than this times what its neighbours expect is not theirs
    neighbour_max_excess: float = 3.0
    #: compound rules: target -> CompoundRule (see the module), e.g. ``{"H2O": {}}``
    compounds: dict = field(default_factory=dict)

    def tailing_max(self) -> dict[str, float]:
        """target -> the tail bound of the fit of its compound, for the rules with one."""
        return {
            target: rule.tailing_max
            for target, rule in self.compounds.items()
            if rule.tailing_max is not None
        }


def same_shape(t: np.ndarray, y: np.ndarray, ref: np.ndarray, width: float) -> bool:
    """Whether the trace ``y`` has the shape of ``ref`` (the anchor's, of ``width`` s),
    both on the times ``t``, less their baseline: once smoothed (``RULE_SMOOTH_S``),
    correlated (``RULE_MIN_CORRELATION``), the same half-height rise and apex
    (``RULE_MAX_RISE``, ``RULE_MAX_APEX``)."""
    if len(t) < 3 or width <= 0:
        return False
    n = max(1, int(round(RULE_SMOOTH_S / float(np.median(np.diff(t))))))
    kernel = np.ones(n) / n
    y = np.convolve(np.asarray(y, dtype=float), kernel, "same")
    ref = np.convolve(np.asarray(ref, dtype=float), kernel, "same")
    if not (np.std(y) > 0 and np.std(ref) > 0 and y.max() > 0 and ref.max() > 0):
        return False
    if np.corrcoef(y, ref)[0, 1] < RULE_MIN_CORRELATION:
        return False

    def rise(z):
        return t[np.argmax(z >= 0.5 * z.max())]

    return (
        abs(rise(y) - rise(ref)) <= RULE_MAX_RISE * width
        and abs(t[np.argmax(y)] - t[np.argmax(ref)]) <= RULE_MAX_APEX * width
    )


def main_traces(chromatograms: pd.DataFrame, peaks: pd.DataFrame):
    """``trace(compound_idx, start, stop)`` for ``compound_rules``: (times, trace) of the
    mass of the compound's highest peak (``peaks``: compound_idx, mass, height) from
    ``start`` - 3 s to ``stop`` + (``stop`` - ``start``), less its median over the 12 s
    before; None without that mass."""
    from esper.deconvolution import chromatogram_masses

    columns = {}
    for c in chromatogram_masses(chromatograms):
        try:
            columns[round(float(c), 3)] = c
        except ValueError:
            pass
    t = chromatograms.index.to_numpy(dtype=float)
    highest = peaks.sort_values("height").groupby("compound_idx")["mass"].last()

    def trace(idx, start, stop):
        column = columns.get(round(float(highest.get(idx, np.nan)), 3))
        if column is None:
            return None
        y = chromatograms[column].to_numpy(dtype=float)
        inside = (t >= start - 3.0) & (t <= stop + (stop - start))
        before = (t >= start - 15.0) & (t < start - 3.0)
        base = float(np.median(y[before])) if before.any() else 0.0
        return t[inside], y[inside] - base

    return trace


def compound_rules(
    compounds: pd.DataFrame,
    candidates: pd.DataFrame | None,
    rules: dict[str, CompoundRule],
    target_of=None,
    expected=None,
    keep=(),
    trace=None,
) -> tuple[dict[int, list[int]], dict[int, str]]:
    """The merges of the compound rules (see the module): main compound_idx (the lowest
    of each group, as ``esper.fitting.merge_compounds``) -> the compound_idx merged into
    it, and the compounds to name: compound_idx -> target (also those merging nothing).

    ``compounds``: indexed by compound_idx, with rt_mean_s, start_mean_s, stop_mean_s,
    prominence_sum, compound_name and valid_candidate; ``candidates``: with
    candidate_name, is_best and ri_diff (None: none, e.g. target search: only the
    compounds named the target); ``target_of``: the target a name stands for (aliases;
    None: the name); ``expected``: target -> (rt, window) or None, for the candidates
    without RI; ``keep``: compound_idx neither merged nor named (identified by hand,
    co-elutions); ``trace``: compound_idx, start, stop -> (times, trace) of its main ion
    (``main_traces``; None: no chromatograms, only the compounds of the target merged).
    """

    def of(name):
        if not isinstance(name, str):
            return None
        return target_of(name) if target_of is not None else name

    merges: dict[int, list[int]] = {}
    names: dict[int, str] = {}
    if not rules or compounds.empty:
        return merges, names
    index = compounds.index
    taken = set(int(i) for i in keep)
    valid = compounds["valid_candidate"].fillna(0).astype(int).eq(1)
    named = compounds["compound_name"].map(of) if "compound_name" in compounds else None
    best = None
    if candidates is not None and len(candidates):
        best = (
            candidates[candidates["is_best"] == 1]
            .drop_duplicates("compound_idx")
            .set_index("compound_idx")
            .reindex(index)
        )
    rt = compounds["rt_mean_s"].astype(float)
    for target in rules:
        own = valid & (named == target) if named is not None else valid & False
        pool = own.copy()
        if best is not None:
            ri_diff = (
                pd.to_numeric(best["ri_diff"], errors="coerce")
                if "ri_diff" in best
                else pd.Series(np.nan, index=index)
            )
            near = ri_diff.abs() <= RULE_RI_WINDOW
            found = expected(target) if expected is not None else None
            if found is not None:
                near |= ri_diff.isna() & ((rt - found[0]).abs() <= found[1])
            candidate = best["candidate_name"].map(of) == target
            pool |= candidate & near & ~valid
        pool &= ~index.isin(list(taken))
        if not pool.any():
            continue
        anchor = int(compounds.loc[pool, "prominence_sum"].astype(float).idxmax())
        lo, hi = compounds.loc[anchor, ["start_mean_s", "stop_mean_s"]].astype(float)
        in_range = rt.between(lo, hi) & (~valid | own) & ~pool
        shaped = []
        ref = trace(anchor, lo, hi) if trace is not None else None
        if ref is not None:
            for idx in index[in_range & ~index.isin(list(taken))]:
                y = trace(idx, lo, hi)
                if y is not None and same_shape(ref[0], y[1], ref[1], hi - lo):
                    shaped.append(int(idx))
        group = [*index[pool & ~index.isin(list(taken))], *shaped]
        main, *others = sorted({anchor, *(int(i) for i in group)})
        if others:
            merges[main] = others
        names[main] = target
        taken.update([main, *others])
        logger.debug(f"rule {target}: compound {main} takes {others}")
    return merges, names


def name_compounds(compounds: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    """The ``compounds`` with those of ``names`` (``compound_rules``) named their target
    and validated, whatever their score and RI."""
    names = {i: n for i, n in names.items() if i in compounds.index}
    if not names:
        return compounds
    compounds = compounds.copy()
    compounds["compound_name"] = compounds["compound_name"].astype(object)
    for idx, target in names.items():
        compounds.loc[idx, ["compound_name", "valid_candidate"]] = [target, 1]
    return compounds


def noise_merges(
    peaks: pd.DataFrame,
    compounds: pd.DataFrame,
    candidates: pd.DataFrame,
    libraries,
    saturation_pieces: int = 0,
    min_score: float = 0.0,
    trace=None,
) -> dict[int, list[int]]:
    """The merges of the noise merge: identified compound_idx -> the compound_idx merged
    into it (in order). ``saturation_pieces``: see ``RulesConfig`` (0: none saturated);
    ``min_score``: the score a saturated compound keeps with its pieces; ``trace``: the
    traces of the main ions, for the shape of the pieces (``main_traces``; None: none
    saturated).

    ``peaks``: compound_idx, mass and height of the peaks as found; ``compounds``: indexed
    by compound_idx, with rt_mean_s, start_mean_s, stop_mean_s and valid_candidate;
    ``candidates``: with is_best and spectrum_ref; ``libraries``: an
    ``esper.libraries.LibraryCollection``.
    """
    from esper.libraries import Spectrum
    from esper.target_index import unit_mass

    best = (
        candidates[candidates["is_best"] == 1]
        .drop_duplicates("compound_idx")
        .set_index("compound_idx")["spectrum_ref"]
    )
    members = {
        int(i): g
        for i, g in peaks.dropna(subset=["compound_idx"]).groupby("compound_idx")
    }

    def spectrum(idxs: list[int]) -> Spectrum:
        g = pd.concat([members[i] for i in idxs if i in members])
        return Spectrum.from_pairs(g["mass"].map(unit_mass), g["height"])

    compounds = compounds.sort_index()
    valid = compounds["valid_candidate"] == 1
    unidentified = compounds[~valid]
    merged: set[int] = set()
    out = {}
    for idx, row in compounds[valid].iterrows():
        idx = int(idx)
        ref = libraries.resolve(best.get(idx))
        if ref is None or idx not in members:
            continue
        reference = libraries.spectrum(*ref)
        near = unidentified[
            (unidentified.index > idx)
            & unidentified["rt_mean_s"].between(row["start_mean_s"], row["stop_mean_s"])
        ]
        pieces = [
            int(i) for i in near.index if int(i) not in merged and int(i) in members
        ]
        group = [idx]
        if saturation_pieces and len(pieces) >= saturation_pieces and trace is not None:
            lo, hi = float(row["start_mean_s"]), float(row["stop_mean_s"])
            ref = trace(idx, lo, hi)
            shaped = []
            for other in pieces if ref is not None else ():
                y = trace(other, lo, hi)
                if y is not None and same_shape(ref[0], y[1], ref[1], hi - lo):
                    shaped.append(other)
            if (
                shaped
                and libraries.score(spectrum([idx, *shaped]), reference)[0] >= min_score
            ):
                logger.debug(
                    f"compound {idx}: saturated, {len(shaped)} of {len(pieces)}"
                    " pieces merged (its shape)"
                )
                group += shaped
                merged.update(shaped)
                pieces = [i for i in pieces if i not in shaped]
        for other in pieces:
            score, matched = libraries.score(spectrum(group), reference)
            with_score, with_matched = libraries.score(
                spectrum(group + [other]), reference
            )
            if with_score > score and with_matched > matched:
                group.append(other)
                merged.add(other)
        if len(group) > 1:
            out[idx] = group[1:]
    return out


def merge(
    peaks: pd.DataFrame, compounds: pd.DataFrame, merges: dict[int, list[int]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The peaks and compounds of a run (as found, not stored yet) with the ``merges``
    (``noise_merges``) done: the peaks go to the main compound, the others are dropped,
    the main ones get their summaries again (``esper.fitting.compound_summaries``; their
    range kept, as the legacy)."""
    from esper.fitting import _set_max_of_cmp, compound_summaries

    into = {other: main for main, others in merges.items() for other in others}
    if not into:
        return peaks, compounds
    peaks = peaks.copy()
    peaks["compound_idx"] = peaks["compound_idx"].map(lambda i: into.get(i, i))
    mains = sorted(merges)
    _set_max_of_cmp(peaks, mains)
    compounds = compounds.drop(index=list(into))
    summaries = compound_summaries(peaks, compounds, mains)
    compounds.loc[mains, summaries.columns] = summaries.to_numpy()
    return peaks, compounds


# Full width at half maximum of a Gaussian, in sigma
FWHM_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
# s: the width (sigma) of a neighbour of no range, and the smallest one
NEIGHBOUR_SIGMA_S = (1.0, 0.3)


def _raw_vector(spectra, masses, heights) -> np.ndarray:
    """Heights summed on the unit mass grid of ``spectra``, from the cutoff mass of
    its processing, not normalized (to compare with what a spectrum expects)."""
    from esper.target_index import unit_mass

    out = np.zeros(spectra.n_masses)
    cutoff = spectra.processing.cutoff_mass
    for mass, height in zip(masses, heights, strict=True):
        m = unit_mass(mass)
        if cutoff <= m < spectra.n_masses:
            out[m] += float(height)
    return out


def _full_spectrum(spectra, target: str) -> int | None:
    """The row of ``spectra`` of a target with the most masses (its full spectrum, not
    e.g. the one of its own ions only), None if it has none."""
    rows = np.flatnonzero(spectra.main == target)
    if not len(rows):
        return None
    return int(rows[np.argmax((spectra.matrix[rows] > 0).sum(axis=1))])


def neighbour_fragments(
    peaks: pd.DataFrame,
    compounds: pd.DataFrame,
    spectra,
    targets,
    config: RulesConfig | None = None,
    refused=frozenset(),
    coelutions=(),
) -> tuple[dict, list]:
    """The fragments of identified neighbours (see the module docstring): the peaks
    that go to another compound (index of ``peaks`` -> compound_idx) and the co-elutions
    of the ions shared by two neighbours (``Coelution``, ``partner_idx`` set; a compound
    is the main of one only).

    ``peaks``: compound_idx, mass, height and rt_s of the peaks as found;
    ``compounds``: indexed by compound_idx, with rt_mean_s, start_mean_s, stop_mean_s,
    valid_candidate and compound_name; ``spectra``: a ``coelution.SpectrumMatrix``;
    ``targets``: a ``TargetIndex``; ``refused``: compound_idx that take nothing;
    ``coelutions``: those of the run already (a pair of them gets its new shared ions,
    in a co-elution of these only; a compound main of one is the main of no other).
    """
    from esper.processing.coelution import Coelution
    from esper.target_index import unit_mass

    config = config or RulesConfig()
    peaks = peaks.dropna(subset=["compound_idx"])
    valid = compounds["valid_candidate"].fillna(0) == 1
    neighbours = {}  # compound_idx -> rt, sigma, expected heights, its masses, row
    for idx, c in compounds[valid].iterrows():
        idx = int(idx)
        target = targets.main_name(c["compound_name"])
        row = _full_spectrum(spectra, target) if target is not None else None
        own = peaks[peaks["compound_idx"] == idx]
        if idx in refused or row is None or own.empty:
            continue
        observed = _raw_vector(spectra, own["mass"], own["height"])
        spectrum = spectra.matrix[row]
        on = observed > 0
        norm = float(spectrum[on] @ spectrum[on])
        if norm <= 0:
            continue
        scale = max(float(spectrum[on] @ observed[on]) / norm, 0.0)
        width = float(c["stop_mean_s"]) - float(c["start_mean_s"])
        sigma = (
            max(width / FWHM_SIGMA, NEIGHBOUR_SIGMA_S[1])
            if np.isfinite(width) and width > 0
            else NEIGHBOUR_SIGMA_S[0]
        )
        neighbours[idx] = {
            "rt": float(c["rt_mean_s"]),
            "sigma": sigma,
            "expected": scale * spectrum,
            "masses": set(own["mass"].map(unit_mass)),
            "row": row,
        }
    if not neighbours:
        return {}, []
    keys = np.array(list(neighbours))
    rts = np.array([neighbours[k]["rt"] for k in keys])

    # what each neighbour expects of each peak of the unidentified compounds
    shares = []  # (peak index, unit mass, [(compound_idx, share), ...] best first)
    unidentified = set(compounds.index[~valid].astype(int))
    for i, p in peaks[peaks["compound_idx"].isin(unidentified)].iterrows():
        m = unit_mass(p["mass"])
        near = keys[np.abs(rts - p["rt_s"]) <= config.neighbour_window_s]
        if not len(near) or not spectra.processing.cutoff_mass <= m < spectra.n_masses:
            continue
        expected = np.array(
            [
                0.0
                if m in neighbours[k]["masses"]
                else neighbours[k]["expected"][m]
                * np.exp(
                    -0.5
                    * ((p["rt_s"] - neighbours[k]["rt"]) / neighbours[k]["sigma"]) ** 2
                )
                for k in near
            ]
        )
        total = expected.sum()
        if total <= 0 or p["height"] > config.neighbour_max_excess * total:
            continue
        order = np.argsort(-expected)
        shares.append(
            (i, m, [(int(near[j]), float(expected[j] / total)) for j in order])
        )

    # the clearest ones first; one peak of a mass per compound
    shares.sort(key=lambda s: -s[2][0][1])
    first_of = {}  # (unit mass, compound_idx) -> number of peaks it would take first
    for _, m, ranked in shares:
        first_of[(m, ranked[0][0])] = first_of.get((m, ranked[0][0]), 0) + 1
    has = {k: set(v["masses"]) for k, v in neighbours.items()}
    moves, shared = {}, {}  # shared: (main, partner) -> {unit mass: fraction of main}
    mains = {}  # compound_idx -> its partner, as the main of a co-elution
    for c in coelutions:
        if c.partner_idx is None:
            continue
        mains[int(c.compound_idx)] = int(c.partner_idx)
        for k in (int(c.compound_idx), int(c.partner_idx)):
            if k in has:
                has[k] |= set(c.shared)
    for i, m, ranked in shares:
        ranked = [(k, f) for k, f in ranked if m not in has[k]]
        if not ranked:
            continue
        (a, fa), *rest = ranked
        moves[i] = a
        has[a].add(m)
        if not rest or rest[0][1] < config.neighbour_min_share:
            continue
        b, fb = rest[0]
        if first_of.get((m, b)):
            continue  # b takes a peak of this mass of its own
        # the pair is one co-elution, of the main it has (a compound is the main of one)
        if mains.get(a) == b or (a not in mains and mains.get(b) != a):
            main, partner, fraction = a, b, fa / (fa + fb)
        elif mains.get(b) == a or b not in mains:
            main, partner, fraction = b, a, fb / (fa + fb)
        else:
            continue  # both are the main of other co-elutions: a takes it whole
        mains[main] = partner
        shared.setdefault((main, partner), {})[m] = fraction
        has[b].add(m)
    coelutions = [
        Coelution(
            compound_idx=main,
            main_ref=spectra.spectrum_ref(neighbours[main]["row"]),
            partner_ref=spectra.spectrum_ref(neighbours[partner]["row"]),
            score=np.nan,
            fit=np.nan,
            single_score=np.nan,
            share=np.nan,
            partner_match=np.nan,
            fractions=fractions,
            partner_idx=partner,
        )
        for (main, partner), fractions in shared.items()
    ]
    return moves, coelutions


def give(
    peaks: pd.DataFrame, compounds: pd.DataFrame, moves: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The peaks and compounds of a run (as found, not stored yet) with the peaks of
    ``moves`` (``neighbour_fragments``) given: the compounds left without a peak are
    dropped, those that gave or took one get their summaries again."""
    from esper.processing.identification import compound_summaries

    if not moves:
        return peaks, compounds
    peaks = peaks.copy()
    index = list(moves)
    changed = set(peaks.loc[index, "compound_idx"].astype(int)) | set(moves.values())
    peaks.loc[index, "compound_idx"] = [moves[i] for i in index]
    left = set(peaks["compound_idx"].dropna().astype(int))
    compounds = compounds.drop(index=[i for i in changed if i not in left])
    summaries = compound_summaries(peaks, sorted(changed & left))
    summaries = summaries[[c for c in summaries.columns if c in compounds.columns]]
    compounds = compounds.copy()
    compounds.loc[summaries.index, summaries.columns] = summaries.to_numpy()
    return peaks, compounds


def drop_unfitted_single_peaks(con: sqlite3.Connection, measurement_id: int) -> int:
    """Delete the compounds of a fitted run made of a single peak that the fit rejected
    (``fit_rt_s`` NULL), with that peak; not those identified (``valid_candidate``) or
    identified by hand. Their retention
    index references (if any) are dropped and the RIs of the compounds set again
    (single transaction). Returns the number of compounds deleted."""
    from esper import db
    from esper.fitting import fit_version
    from esper.retention_index import update_compound_ris

    mid = int(measurement_id)
    if fit_version(con, mid) is None:
        return 0
    idxs = [
        row[0]
        for row in con.execute(
            "SELECT p.compound_idx FROM peak p"
            " JOIN compound c USING (measurement_id, compound_idx)"
            " LEFT JOIN compound_identification ci USING (measurement_id, compound_idx)"
            " WHERE p.measurement_id = ? AND p.compound_idx IS NOT NULL"
            " AND ci.compound_idx IS NULL AND c.valid_candidate IS NOT 1"
            " GROUP BY p.compound_idx HAVING count(*) = 1 AND max(p.fit_rt_s) IS NULL",
            (mid,),
        )
    ]
    if not idxs:
        return 0
    marks = ", ".join("?" * len(idxs))
    with con:
        for table in (
            "peak",
            "extraction_peak",
            "extraction_compound",
            "measurement_ri_reference",
            "compound",  # candidates: cascade
        ):
            con.execute(
                f"DELETE FROM {table} WHERE measurement_id = ?"
                f" AND compound_idx IN ({marks})",
                (mid, *idxs),
            )
        update_compound_ris(con, mid)
        db.update_counts(con, mid)
    return len(idxs)
