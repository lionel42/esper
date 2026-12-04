"""Co-elution step for disentangling coeluting compounds with our without shared ions.

How the step works:
1. identify main candidates in the ri window.
2. look for potential partners around
3. try to fit spectrum of pairs
4. if a pair is found with a proper score, register the 2 compounds
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import nnls

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CoelutionConfig:
    #: try the unidentified compounds as two compounds
    enabled: bool = True
    #: the spectra of the pair (targets: a spectrum without RI is never one) within this
    #: of the compound's RI
    ri_window: float = 10.0
    #: partners tried for each main candidate: the best matches of its residual
    n_partners: int = 5
    #: the score of the pair (cosine of the mix x RI factors)
    min_score: float = 0.9
    #: ... above the best combined score of one spectrum by at least this
    min_gain: float = 0.05
    #: each spectrum gives at least this share of the signal
    min_share: float = 0.1
    #: each spectrum is the main contributor of at least this many ions
    min_own_ions: int = 2
    #: the cosine of the partner to the residual of the main
    min_partner_match: float = 0.85
    #: the ions counted: from this fraction of the largest one
    min_ion_fraction: float = 0.02
    #: an ion is shared when the minor spectrum explains at least this fraction of it
    shared_fraction: float = 0.1


@dataclass
class Coelution:
    """A compound split in two (a row of the ``coelution`` table)."""

    compound_idx: int  # the compound, of the main spectrum
    main_ref: str  # spectrum_ref, e.g. 'mygu_CH3Br'
    partner_ref: str
    score: float  # cosine of the mix x RI factors
    fit: float  # cosine of the mix
    single_score: float  # the best combined score of one spectrum
    share: float  # share of the main in the signal
    partner_match: float  # cosine of the partner to the residual of the main
    #: unit mass -> fraction of the main (spectra), of the ions of the compound
    fractions: dict[int, float] = field(default_factory=dict)
    #: the compound of the partner's peaks, None before the split
    partner_idx: int | None = None
    shared_fraction: float = CoelutionConfig.shared_fraction

    @property
    def partner_masses(self) -> list[int]:
        """The ions that go to the partner's compound: the partner explains most of them."""
        return sorted(m for m, f in self.fractions.items() if f < 0.5)

    @property
    def shared(self) -> dict[int, float]:
        """Unit mass -> fraction of the main, of the ions both explain."""
        return {
            m: f
            for m, f in self.fractions.items()
            if self.shared_fraction <= f <= 1 - self.shared_fraction
        }

    def row(self) -> dict:
        """The ``coelution`` row (without measurement_id)."""
        return {
            "compound_idx": int(self.compound_idx),
            "partner_idx": None if self.partner_idx is None else int(self.partner_idx),
            "main_ref": self.main_ref,
            "partner_ref": self.partner_ref,
            "score": self.score,
            "fit": self.fit,
            "single_score": self.single_score,
            "share": self.share,
            "partner_match": self.partner_match,
            "shared_ions": json.dumps(
                {str(m): round(f, 4) for m, f in sorted(self.shared.items())}
            ),
        }


COLUMNS = list(Coelution(0, "", "", 0, 0, 0, 0, 0).row())


def from_rows(rows: pd.DataFrame) -> list[Coelution]:
    """The pairs of ``coelution`` rows (their shared ions: the fractions stored)."""
    out = []
    for r in rows.itertuples():
        shared = {
            int(m): float(f) for m, f in json.loads(r.shared_ions or "{}").items()
        }
        out.append(
            Coelution(
                int(r.compound_idx),
                r.main_ref,
                r.partner_ref,
                r.score,
                r.fit,
                r.single_score,
                r.share,
                r.partner_match,
                shared,
                None if pd.isna(r.partner_idx) else int(r.partner_idx),
                0.0,  # the stored fractions are the shared ones
            )
        )
    return out


class SpectrumMatrix:
    """The spectra of the libraries of suspect screening (all of them, not only those
    matched by it) as rows on a unit mass grid, processed as for matching, with the RI
    of their target (NaN: none)."""

    def __init__(self, libraries, targets) -> None:
        processing = libraries.processing
        keys, rows, ris, mains = [], [], [], []
        ri_of = targets.table["ri"] if "ri" in targets.table else pd.Series(dtype=float)
        for lib in libraries.enabled:
            for name, spectrum in libraries.spectra(lib.name).items():
                spectrum = processing.apply(spectrum)
                if not len(spectrum):
                    continue
                target = targets.target_of(name)
                keys.append((lib.name, name))
                rows.append(spectrum)
                ris.append(ri_of.get(target, np.nan) if target is not None else np.nan)
                mains.append(target or name)
        self.keys = keys
        self.n_masses = max((int(s.mz.max()) for s in rows), default=0) + 1
        self.matrix = np.zeros((len(rows), self.n_masses))
        for k, s in enumerate(rows):
            self.matrix[k, s.mz] = s.intensities
        norms = np.linalg.norm(self.matrix, axis=1)
        norms[norms == 0] = 1
        self.unit = self.matrix / norms[:, None]
        self.ri = np.array(ris, dtype=float)
        #: the target of each spectrum (its name if none): a pair is of two of them
        self.main = np.array(mains, dtype=object)
        self.processing = processing

    def spectrum_ref(self, k: int) -> str:
        library, name = self.keys[k]
        return f"{library.split('_', 1)[0]}_{name}"

    def name(self, k: int) -> str:
        return self.keys[k][1]

    def vector(self, masses, heights) -> np.ndarray:
        """A spectrum (unit masses, heights) on the grid, processed as the library's."""
        from esper.libraries import Spectrum

        spectrum = self.processing.apply(Spectrum.from_pairs(masses, heights))
        out = np.zeros(self.n_masses)
        inside = spectrum.mz < self.n_masses
        out[spectrum.mz[inside]] = spectrum.intensities[inside]
        return out


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else 0.0


def ri_factor(ri_diff: float) -> float:
    """The RI factor of the combined score (``esper.libraries.combined_score``)."""
    from esper.libraries import RI_DIFF_ZERO

    return max(0.0, 1.0 - abs(ri_diff) / RI_DIFF_ZERO)


def best_pair(
    masses: np.ndarray,
    heights: np.ndarray,
    ri: float,
    spectra: SpectrumMatrix,
    config: CoelutionConfig,
) -> dict | None:
    """The best pair of spectra for a compound spectrum (unit ``masses``, ``heights``)
    at the RI ``ri`` (steps 1 to 3 of the module docstring), None if there is none:
    ``main`` and ``partner`` (rows of ``spectra``), ``coefficients``, ``score``,
    ``fit``, ``partner_match`` and the observed vector ``observed``."""
    observed = spectra.vector(masses, heights)
    if not np.isfinite(ri) or observed.max() <= 0:
        return None
    # both spectra of a pair: of targets with an RI near the compound's (NaN: never)
    window = np.abs(spectra.ri - ri) <= config.ri_window
    best = None
    tried = set()
    m = spectra.matrix
    for a in np.flatnonzero(window):
        share = max(float(observed @ m[a] / (m[a] @ m[a])), 0.0)
        residual = np.clip(observed - share * m[a], 0, None)
        if residual.max() <= 0:
            continue
        match = np.where(window, spectra.unit @ residual, -np.inf)
        match[spectra.main == spectra.main[a]] = -np.inf  # not the same compound
        for b in np.argsort(-match)[: config.n_partners]:
            if not np.isfinite(match[b]) or (b, a) in tried:
                continue
            tried.add((a, b))
            columns = np.stack([m[a], m[b]], axis=1)
            coefficients, _ = nnls(columns, observed)
            if (coefficients <= 0).any():
                continue
            fit = _cos(observed, columns @ coefficients)
            score = fit * ri_factor(ri - spectra.ri[a]) * ri_factor(ri - spectra.ri[b])
            if best is None or score > best["score"]:
                partner_match = _cos(
                    np.clip(observed - coefficients[0] * m[a], 0, None), m[b]
                )
                best = dict(
                    main=int(a),
                    partner=int(b),
                    coefficients=coefficients,
                    score=score,
                    fit=fit,
                    partner_match=partner_match,
                    observed=observed,
                )
    return best


def judge(
    pair: dict,
    ri: float,
    single_score: float,
    spectra: SpectrumMatrix,
    config: CoelutionConfig,
    max_ri_diff: float,
) -> list[str]:
    """Why a pair (``best_pair``) is not accepted (step 4), empty if it is."""
    a, b = pair["main"], pair["partner"]
    parts = np.stack(
        [
            pair["coefficients"][0] * spectra.matrix[a],
            pair["coefficients"][1] * spectra.matrix[b],
        ]
    )
    share = parts.sum(axis=1) / parts.sum()
    counted = pair["observed"] >= config.min_ion_fraction * pair["observed"].max()
    total = parts.sum(axis=0)
    own = [int((counted & (parts[k] > 0.5 * total)).sum()) for k in (0, 1)]
    reasons = []
    if pair["score"] < config.min_score:
        reasons.append(f"score {pair['score']:.3f}")
    if pair["score"] - single_score < config.min_gain:
        reasons.append(f"gain {pair['score'] - single_score:+.3f}")
    if share.min() < config.min_share:
        reasons.append(f"share {share.min():.0%}")
    if min(own) < config.min_own_ions:
        reasons.append(f"own ions {own}")
    if pair["partner_match"] < config.min_partner_match:
        reasons.append(f"partner match {pair['partner_match']:.2f}")
    if not abs(ri - spectra.ri[a]) <= max_ri_diff:
        reasons.append(f"ΔRI {ri - spectra.ri[a]:+.1f}")
    return reasons


def find_coelutions(
    peaks: pd.DataFrame,
    compounds: pd.DataFrame,
    candidates: pd.DataFrame,
    spectra: SpectrumMatrix,
    config: CoelutionConfig,
    max_ri_diff: float,
) -> list[Coelution]:
    """The pairs of the compounds not identified (``valid_candidate`` 0, not RI
    references) with an RI (``retention_index``).

    ``peaks``: compound_idx, mass and height of the peaks as found; ``candidates``: with
    is_best and score_combined (the best score of one spectrum).
    """
    from esper.target_index import unit_mass

    single = (
        candidates[candidates["is_best"] == 1]
        .drop_duplicates("compound_idx")
        .set_index("compound_idx")["score_combined"]
        .fillna(0.0)
    )
    todo = compounds[
        (compounds["valid_candidate"].fillna(0) == 0)
        & (
            compounds.get("is_ref_ri", pd.Series(0, index=compounds.index)).fillna(0)
            == 0
        )
        & compounds["retention_index"].notna()
    ]
    members = {
        int(i): g
        for i, g in peaks.dropna(subset=["compound_idx"]).groupby("compound_idx")
    }
    out = []
    for idx, compound in todo.iterrows():
        group = members.get(int(idx))
        if group is None or len(group) < 2 * config.min_own_ions:
            continue
        masses = group["mass"].map(unit_mass).to_numpy()
        heights = group["height"].to_numpy(dtype=float)
        ri = float(compound["retention_index"])
        pair = best_pair(masses, heights, ri, spectra, config)
        if pair is None:
            continue
        single_score = float(single.get(idx, 0.0))
        reasons = judge(pair, ri, single_score, spectra, config, max_ri_diff)
        a, b = pair["main"], pair["partner"]
        text = (
            f"compound {idx} (RI {ri:.1f}): {spectra.name(a)} + {spectra.name(b)},"
            f" score {pair['score']:.3f} (one spectrum: {single_score:.3f})"
        )
        if reasons:
            logger.debug(f"{text} not accepted: {', '.join(reasons)}")
            continue
        logger.info(f"co-elution: {text}")
        c = pair["coefficients"]
        parts = np.stack([c[0] * spectra.matrix[a], c[1] * spectra.matrix[b]])
        fractions = {}
        for mass in sorted(set(int(x) for x in masses)):
            explained = parts[:, mass].sum() if mass < spectra.n_masses else 0.0
            # an ion neither explains stays with the main
            fractions[mass] = (
                float(parts[0, mass] / explained) if explained > 0 else 1.0
            )
        out.append(
            Coelution(
                compound_idx=int(idx),
                main_ref=spectra.spectrum_ref(a),
                partner_ref=spectra.spectrum_ref(b),
                score=float(pair["score"]),
                fit=float(pair["fit"]),
                single_score=single_score,
                share=float(parts[0].sum() / parts.sum()),
                partner_match=float(pair["partner_match"]),
                fractions=fractions,
                shared_fraction=config.shared_fraction,
            )
        )
    return out


def split(
    peaks: pd.DataFrame,
    compounds: pd.DataFrame,
    coelutions: list[Coelution],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The peaks and compounds of a run (as found, not stored yet) with the compounds of
    ``coelutions`` split: the peaks of the partner's ions go to a new compound (numbered
    after the others: ``partner_idx`` is set), both get their summaries again
    (``esper.processing.identification.compound_summaries``)."""
    from esper.processing.identification import compound_summaries
    from esper.target_index import unit_mass

    peaks = peaks.copy()
    compounds = compounds.copy()
    next_idx = int(compounds.index.max()) + 1 if len(compounds) else 0
    for c in coelutions:
        moving = (peaks["compound_idx"] == c.compound_idx) & peaks["mass"].map(
            unit_mass
        ).isin(c.partner_masses)
        if not moving.any():
            continue
        c.partner_idx = next_idx
        next_idx += 1
        peaks.loc[moving, "compound_idx"] = c.partner_idx
        compounds.loc[c.partner_idx] = compounds.loc[c.compound_idx]
        summaries = compound_summaries(peaks, [c.compound_idx, c.partner_idx])
        compounds.loc[summaries.index, summaries.columns] = summaries.to_numpy()
    return peaks, compounds


def with_shared(peaks: pd.DataFrame, coelutions: list[Coelution]) -> pd.DataFrame:
    """The peaks of a run to identify its compounds (screening only, not stored): each
    ion that the two compounds of a co-elution share (``Coelution.shared``, as found: one
    peak, in either compound) is given to both, its height split by the fraction of the
    spectra. Without it the compound left without a shared ion matches its spectrum
    worse (e.g. HCFC-141b without the 80 and 45 of Mr_H2C2Cl2)."""
    from esper.target_index import unit_mass

    pairs = [c for c in coelutions if c.partner_idx is not None and c.shared]
    if not pairs:
        return peaks
    peaks = peaks.copy()
    units = peaks["mass"].map(unit_mass)
    added = []
    for c in pairs:
        both = (c.compound_idx, c.partner_idx)
        for mass, fraction in c.shared.items():
            rows = peaks.index[peaks["compound_idx"].isin(both) & (units == mass)]
            if len(rows) != 1:
                continue  # already a peak of each (or none)
            row = peaks.loc[rows[0]]
            mine = fraction if row["compound_idx"] == c.compound_idx else 1 - fraction
            other = (
                c.partner_idx
                if row["compound_idx"] == c.compound_idx
                else (c.compound_idx)
            )
            piece = row.copy()
            piece["compound_idx"] = other
            for column in ("height", "prominence"):
                if column in peaks:
                    piece[column] = row[column] * (1 - mine)
                    peaks.loc[rows[0], column] = row[column] * mine
            added.append(piece)
    if not added:
        return peaks
    added = pd.DataFrame(added).astype(peaks.dtypes.to_dict())
    return pd.concat([peaks, added], ignore_index=True)
