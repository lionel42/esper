"""The processing of the measurements, step by step (see :mod:`esper.processing`)."""

from __future__ import annotations

import logging
import sqlite3
from concurrent.futures import Executor
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from esper import db
from esper.processing import METHODS, PEAK_SOURCE, TARGET
from esper.processing.config import (
    ProcessingConfig,
    ProcessingConfigError,
    read_processing_config,
)
from esper.provenance import DETECTION, FIT, IDENTIFICATION, RETENTION_INDEX
from esper.target_index import TargetIndex

logger = logging.getLogger(__name__)

# Columns of the compounds that their identification sets (the others: their summaries)
IDENTIFICATION_COLUMNS = (
    "compound_name",
    "valid_candidate",
    "is_ref_ri",
    "retention_index",
)


class Identified(NamedTuple):
    """The result of the identification step alone (``Processor.identify_stored``)."""

    #: the retention index references found (None: retention indices not used)
    found: pd.DataFrame | None
    #: compounds merged into others (noise merge)
    merged: int
    #: unfitted one-peak compounds deleted
    dropped: int
    #: compounds split in two (co-elution)
    split: int = 0
    #: peaks given to identified neighbours (fragments of identified neighbours)
    given: int = 0
    #: compounds merged into others by the compound rules
    ruled: int = 0


def _coelution_compounds(coelutions) -> set[int]:
    """The compounds of the co-elutions (main and partner)."""
    out = set()
    for c in coelutions:
        out.add(int(c.compound_idx))
        if c.partner_idx is not None:
            out.add(int(c.partner_idx))
    return out


def _by_hand(con: sqlite3.Connection, mid: int) -> list[int]:
    """The compounds of a measurement identified by hand."""
    return [
        int(row[0])
        for row in con.execute(
            "SELECT compound_idx FROM compound_identification WHERE measurement_id = ?",
            (mid,),
        )
    ]


def to_process(
    con: sqlite3.Connection, method: str, force: bool = False
) -> list[tuple[int, str]]:
    """(measurement_id, name) of the measurements to process, by acquisition time: those
    with chromatograms and no peaks, or whose peaks esper found and identified with
    another method (all of those if ``force``). Not those imported with peaks."""
    return con.execute(
        "SELECT measurement_id, name FROM measurement"
        " WHERE chromatogram_file IS NOT NULL AND (peak_source IS NULL"
        "  OR (peak_source = ? AND (? OR identification IS NOT ?)))"
        " ORDER BY acq_datetime, name",
        (PEAK_SOURCE, bool(force), method),
    ).fetchall()


def no_method(data_dir: Path) -> ProcessingConfigError:
    """The error of a data directory without a method, for a step that needs one."""
    return ProcessingConfigError(
        f"{data_dir}: no method to identify the compounds; declare it"
        f" (--method {'|'.join(METHODS)})"
    )


def load_targets(con: sqlite3.Connection) -> TargetIndex:
    """The targets of the database, with their ions, aliases and retention times."""
    return TargetIndex.from_db(con)


def _store(
    con: sqlite3.Connection,
    mid: int,
    method: str,
    peaks: pd.DataFrame,
    compounds: pd.DataFrame,
    candidates: pd.DataFrame | None,
    references: pd.DataFrame | None = None,
    coelutions=(),
) -> None:
    """Replace the peaks, compounds, candidates, retention index references found
    (``references``, None: none) and co-elutions (``esper.processing.coelution``) of a
    measurement (single transaction); the fit and the identifications edited by hand are
    dropped."""
    from esper.fitting import store_coelutions
    from esper.provenance import forget
    from esper.retention_index import FOUND_COLUMNS, store_run_references

    peaks = peaks.assign(compound_idx=peaks["compound_idx"].astype("Int64"))
    with con:
        forget(con, mid)  # recorded again by the caller
        for table in (
            "peak",
            "extraction_peak",
            "extraction_compound",
            "compound_candidate",
            "compound_identification",
            "coelution",
            "compound",
        ):
            con.execute(f"DELETE FROM {table} WHERE measurement_id = ?", (mid,))
        db.insert(con, "compound", compounds.reset_index().assign(measurement_id=mid))
        db.insert(con, "peak", peaks.reset_index().assign(measurement_id=mid))
        if candidates is not None:
            db.insert(con, "compound_candidate", candidates.assign(measurement_id=mid))
        store_coelutions(con, mid, coelutions)
        store_run_references(
            con,
            mid,
            pd.DataFrame(columns=FOUND_COLUMNS) if references is None else references,
        )
        con.execute(
            "UPDATE measurement SET peak_source = ?, identification = ?, n_peaks = ?,"
            " n_compounds = ?, fit_version = NULL, fitted_at = NULL"
            " WHERE measurement_id = ?",
            (PEAK_SOURCE, method, len(peaks), len(compounds), mid),
        )


def _replace_compounds(
    con: sqlite3.Connection,
    mid: int,
    method: str,
    names: list[str],
    peaks: pd.DataFrame,
    compounds: pd.DataFrame,
) -> list[int]:
    """Replace the compounds of a measurement named one of ``names`` (and their peaks,
    with their pieces given to other compounds by the fit) with ``compounds`` and
    ``peaks`` (renumbered after the others); the other compounds are kept. Single
    transaction. Returns the compound_idx given to ``compounds``."""
    name_marks = ", ".join("?" * len(names))
    with con:
        old = [
            row[0]
            for row in con.execute(
                "SELECT compound_idx FROM compound WHERE measurement_id = ?"
                f" AND compound_name IN ({name_marks})",
                (mid, *names),
            )
        ]
        if old:
            marks = ", ".join("?" * len(old))
            old_peaks = [
                row[0]
                for row in con.execute(
                    f"SELECT peak_idx FROM peak WHERE measurement_id = ?"
                    f" AND compound_idx IN ({marks})"
                    f" UNION SELECT peak_idx FROM extraction_peak WHERE measurement_id = ?"
                    f" AND compound_idx IN ({marks})",
                    (mid, *old, mid, *old),
                )
            ]
            peak_marks = ", ".join("?" * len(old_peaks))
            for table in ("peak", "extraction_peak"):
                con.execute(
                    f"DELETE FROM {table} WHERE measurement_id = ?"
                    f" AND peak_idx IN ({peak_marks})",
                    (mid, *old_peaks),
                )
            for table in ("extraction_compound", "compound"):  # compound: cascades
                con.execute(
                    f"DELETE FROM {table} WHERE measurement_id = ?"
                    f" AND compound_idx IN ({marks})",
                    (mid, *old),
                )
        (first_compound,) = con.execute(
            "SELECT coalesce(max(compound_idx) + 1, 0) FROM compound"
            " WHERE measurement_id = ?",
            (mid,),
        ).fetchone()
        first_peak = db.next_peak_idx(con, mid)
        numbers = {
            int(old_idx): first_compound + i
            for i, old_idx in enumerate(compounds.index)
        }
        compounds = compounds.rename(index=numbers).rename_axis("compound_idx")
        peaks = peaks.assign(
            compound_idx=peaks["compound_idx"].map(numbers).astype("Int64")
        )
        peaks.index = pd.RangeIndex(
            first_peak, first_peak + len(peaks), name="peak_idx"
        )
        db.insert(con, "compound", compounds.reset_index().assign(measurement_id=mid))
        db.insert(con, "peak", peaks.reset_index().assign(measurement_id=mid))
        con.execute(
            "UPDATE measurement SET peak_source = coalesce(peak_source, ?),"
            " identification = coalesce(identification, ?) WHERE measurement_id = ?",
            (PEAK_SOURCE, method, mid),
        )
        db.update_counts(con, mid)
    return list(numbers.values())


class Processor:
    """Processes the measurements of a data directory with its configuration (the targets
    and the libraries are read once, when first needed)."""

    def __init__(
        self,
        con: sqlite3.Connection,
        data_dir: Path,
        config: ProcessingConfig | None = None,
    ) -> None:
        self.con = con
        self.data_dir = Path(data_dir)
        self.config = config or read_processing_config(data_dir)
        if self.config.method is None:
            raise no_method(data_dir)
        self._targets: TargetIndex | None = None
        self._target_search = None
        self._libraries = None
        self._spectra = None
        self._references: pd.DataFrame | None = None
        self._inputs: dict | None = None

    @property
    def method(self) -> str:
        return self.config.method

    @property
    def inputs(self) -> dict[str, dict]:
        """The inputs of each part of the processing now (``esper.provenance``)."""
        if self._inputs is None:
            from esper.provenance import current_inputs

            self._inputs = current_inputs(self.con, self.config)
        return self._inputs

    def record(self, measurement_id: int, *parts: str, **options) -> None:
        """Record parts of the processing of a run as done now (``esper.provenance``;
        ``options``: ``fit_overrides``, see ``esper.provenance.record``)."""
        from esper.provenance import record

        record(self.con, measurement_id, self.inputs, parts, **options)

    @property
    def targets(self) -> TargetIndex:
        if self._targets is None:
            self._targets = load_targets(self.con)
            if self._targets.table.empty:
                logger.warning("no targets: the compounds are not identified")
        return self._targets

    @property
    def target_search(self):
        """The target search of the runs (``identification.TargetSearch``), for their
        fit; None with suspect screening."""
        from esper.processing.identification import TargetSearch

        if self.method != TARGET:
            return None
        if self._target_search is None:
            self._target_search = TargetSearch(self.targets, self.config.target)
        return self._target_search

    def target_names(self, names: list[str]) -> list[str]:
        """The targets of ``names`` (aliases resolved), for ``process_compounds``.

        Raises ProcessingConfigError if the method is not target search or a name is
        no target.
        """
        if self.method != TARGET:
            raise ProcessingConfigError(
                f"{self.data_dir}: compounds are processed alone only with target"
                f" search, not {self.method}"
            )
        found = {name: self.targets.target_of(name) for name in names}
        unknown = sorted(name for name, target in found.items() if target is None)
        if unknown:
            raise ProcessingConfigError(f"not targets: {', '.join(unknown)}")
        return list(dict.fromkeys(found.values()))

    @property
    def libraries(self):
        """The spectral libraries of suspect screening (``processing: suspect:``): its
        ``libraries`` from ``peaksdb``, only the spectra of the targets with an rt (and of
        their aliases) if ``targets_only``.

        Raises ProcessingConfigError for an unknown library.
        """
        if self._libraries is None:
            from esper.libraries import LibraryCollection, Processing, select_libraries

            suspect = self.config.suspect
            try:
                libraries = select_libraries(suspect.libraries, Path(suspect.peaksdb))
            except ValueError as e:
                raise ProcessingConfigError(f"processing: suspect: {e}") from None
            names = None
            if suspect.targets_only:
                names = self.targets.names_with_rt()
                if not names:
                    logger.warning(
                        "targets_only: no targets with an rt, all the library spectra"
                        " are matched"
                    )
                    names = None
            self._libraries = LibraryCollection(libraries, Processing(), names)
        return self._libraries

    @property
    def references(self) -> pd.DataFrame:
        """The retention index references of the data directory (enabled)."""
        if self._references is None:
            from esper.retention_index import read_references

            self._references = read_references(self.con)
            if self._references.empty:
                logger.warning(
                    "no retention index references (esper targets, esper ri-refs):"
                    " the compounds have no retention index"
                )
        return self._references

    def identify(
        self, peaks: pd.DataFrame, compounds: pd.DataFrame, time=None, coelutions=()
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        """The peaks, compounds and candidates (None: none) identified by the method, and
        the retention index references found (None: retention indices not used); the
        compounds of ``coelutions`` are matched with the ions they share
        (``coelution.with_shared``)."""
        from esper.processing.coelution import with_shared
        from esper.processing.identification import (
            retention_indices,
            screen_suspects,
            search_targets,
        )

        candidates = None
        if self.method == TARGET:
            peaks, compounds = search_targets(
                peaks, compounds, self.targets, time, self.config.target
            )
        else:
            compounds, candidates = screen_suspects(
                with_shared(peaks, list(coelutions)),
                compounds,
                self.libraries,
                self.config.suspect,
            )
        if not self.config.uses_retention_index:
            return peaks, compounds, candidates, None
        compounds, candidates, found = retention_indices(
            compounds,
            candidates,
            self.references,
            self.targets,
            self.config.ri,
            self.config.suspect,
        )
        return peaks, compounds, candidates, found

    def _stored_compounds(self, mid: int) -> pd.DataFrame:
        return pd.read_sql(
            "SELECT compound_idx, rt_mean_s, start_mean_s, stop_mean_s, prominence_sum,"
            " compound_name, valid_candidate, is_ref_ri, retention_index FROM compound"
            " WHERE measurement_id = ?",
            self.con,
            params=(mid,),
            index_col="compound_idx",
        )

    def identify_stored(self, measurement_id: int) -> Identified:
        """The identification step alone on a run whose peaks esper found (suspect
        screening): its compounds matched again to the libraries, from the heights of
        their peaks as found (``esper.fitting.extraction``: as the peaks step, before the
        fit; the compounds made by the fit get none), then their retention indices (if
        used, as ``retention_indices``, from the fitted rts), then the rules
        (``processing: rules:``): the noise merge (``esper.fitting.merge_compounds``, for
        good: only the peaks step splits them again; then identified again), the
        fragments of identified neighbours (``esper.fitting.give_peaks``, for good as
        well; then identified again; their shared ions are split by the next fit), the
        co-elutions (``processing: coelution:``, ``esper.fitting.split_compound``: for good
        as well; then identified again) and, if fitted, the unfitted one-peak compounds
        deleted. The peaks, the fit and the
        identifications edited by hand are kept otherwise.

        Raises ProcessingConfigError with target search (its identification is part of
        the peaks: ``esper process -f``).
        """
        from esper.fitting import (
            extraction,
            give_peaks,
            merge_compounds,
            read_coelutions,
            split_compound,
        )
        from esper.processing.rules import drop_unfitted_single_peaks

        if self.method == TARGET:
            raise ProcessingConfigError(
                f"{self.data_dir}: the identification alone is of suspect screening;"
                " target search identifies with the peaks (esper process -f)"
            )
        mid = int(measurement_id)

        def identified():
            # the peaks as found (before the fit), as the identification of the peaks step
            peaks, _ = extraction(self.con, mid)
            compounds = self._stored_compounds(mid).assign(
                compound_name=None, valid_candidate=0, is_ref_ri=0, retention_index=None
            )
            coelutions = read_coelutions(self.con, mid)
            return (peaks, *self._screen(peaks, compounds, coelutions))

        peaks, compounds, candidates, found = identified()
        rules = self.config.rules
        frame = None
        if rules.compounds or (rules.noise_merge and rules.saturation_pieces):
            try:  # the shapes of the pieces (saturation, compound rules)
                run = self._chromatograms(mid)
            except FileNotFoundError as e:
                logger.warning(f"run {mid}: no shapes for the rules: {e}")
                run = None
            frame = None if run is None else run[0]
        merges = self._noise_merges(peaks, compounds, candidates, frame)
        for main, others in merges.items():
            merge_compounds(self.con, mid, [main, *others])
        if merges:
            peaks, compounds, candidates, found = identified()
        n_merged = sum(map(len, merges.values()))
        stored = read_coelutions(self.con, mid)
        as_found = [c for c in compounds.columns if c not in IDENTIFICATION_COLUMNS]

        def screen(peaks, given, coelutions):
            given = given[as_found].assign(
                compound_name=None, valid_candidate=0, is_ref_ri=0, retention_index=None
            )
            return self._screen(peaks, given, stored + coelutions)

        given = self._neighbour_fragments(peaks, compounds, as_found, screen, stored)
        if given is not None:
            moves, shared = given[4:]
            give_peaks(self.con, mid, moves, shared)
            peaks, compounds, candidates, found = identified()
        split = 0
        for coelution in self._coelutions(peaks, compounds, candidates):
            split += split_compound(self.con, mid, coelution, self.data_dir) is not None
        if split:
            peaks, compounds, candidates, found = identified()
        merges, names = self._compound_rules(
            compounds,
            candidates,
            self._time(mid),
            {
                *_coelution_compounds(read_coelutions(self.con, mid)),
                *_by_hand(self.con, mid),
            },
            peaks,
            frame,
        )
        for main, others in merges.items():
            merge_compounds(self.con, mid, [main, *others])
        if merges:
            peaks, compounds, candidates, found = identified()
        if names:
            from esper.processing.rules import name_compounds

            compounds = name_compounds(compounds, names)
        self._update_identification(mid, compounds, candidates, found, replace=True)
        self.record(mid, IDENTIFICATION, RETENTION_INDEX)
        dropped = 0
        if self.config.rules.drop_unfitted_single_peaks:
            dropped = drop_unfitted_single_peaks(self.con, mid)
        n_given = 0 if given is None else len(given[4])
        return Identified(
            found, n_merged, dropped, split, n_given, sum(map(len, merges.values()))
        )

    def _screen(self, peaks: pd.DataFrame, compounds: pd.DataFrame, coelutions=()):
        """(compounds, candidates, references found or None) of suspect screening and
        the retention indices (if used); the compounds of ``coelutions`` are matched with
        the ions they share (``coelution.with_shared``)."""
        from esper.processing.coelution import with_shared
        from esper.processing.identification import retention_indices, screen_suspects

        compounds, candidates = screen_suspects(
            with_shared(peaks, list(coelutions)),
            compounds,
            self.libraries,
            self.config.suspect,
        )
        found = None
        if self.config.uses_retention_index:
            compounds, candidates, found = retention_indices(
                compounds,
                candidates,
                self.references,
                self.targets,
                self.config.ri,
                self.config.suspect,
            )
        return compounds, candidates, found

    def _neighbour_fragments(
        self,
        peaks: pd.DataFrame,
        compounds: pd.DataFrame,
        as_found: list[str],
        screen,
        coelutions=(),
    ) -> tuple | None:
        """The fragments of identified neighbours of a run
        (``esper.processing.rules.neighbour_fragments``) given, as long as each compound
        that takes some is identified again as the same target: one that is not takes
        nothing, and the rule is done again without it. None without suspect screening,
        if the rule is off or nothing is given.

        ``compounds``: identified (``compound_name``, ``valid_candidate``), with their
        summaries (``as_found``: those columns); ``screen(peaks, compounds, coelutions)``:
        the identification of the peaks given, ``(compounds, candidates, found)``;
        ``coelutions``: those of the run already. Returns ``(peaks, compounds,
        candidates, found, moves, coelutions)``: the peaks given and their
        identification, the moves (index of ``peaks`` -> compound_idx) and the
        co-elutions of the ions shared by two neighbours.
        """
        from esper.processing.rules import give, neighbour_fragments

        config = self.config.rules
        if self.method == TARGET or not config.neighbour_fragments:
            return None
        target = compounds["compound_name"].map(self.targets.main_name)
        refused: set[int] = set()
        while True:
            moves, shared = neighbour_fragments(
                peaks,
                compounds,
                self.spectra,
                self.targets,
                config,
                refused,
                coelutions,
            )
            if not moves:
                return None
            given, given_compounds = give(peaks, compounds[as_found], moves)
            result = screen(given, given_compounds, shared)
            after = result[0]
            takers = set(moves.values()) | {int(c.partner_idx) for c in shared}
            lost = {
                k
                for k in takers
                if not (
                    after.at[k, "valid_candidate"] == 1
                    and self.targets.main_name(after.at[k, "compound_name"])
                    == target.get(k)
                )
            }
            if not lost:
                return (given, *result, moves, shared)
            logger.debug(f"neighbour fragments refused by {sorted(lost)}")
            refused |= lost

    def _compound_rules(
        self,
        compounds: pd.DataFrame,
        candidates: pd.DataFrame | None,
        time=None,
        keep=(),
        peaks: pd.DataFrame | None = None,
        chromatograms: pd.DataFrame | None = None,
    ) -> tuple[dict[int, list[int]], dict[int, str]]:
        """The merges and names of the compound rules (``processing: rules: compounds:``,
        ``esper.processing.rules.compound_rules``); ``keep``: compound_idx left alone;
        ``peaks`` and ``chromatograms``: for the shapes of the compounds in range (None:
        only the compounds of the target)."""
        from esper.processing.identification import _expected
        from esper.processing.rules import compound_rules, main_traces

        rules = self.config.rules.compounds
        if not rules:
            return {}, {}
        targets = self.targets
        unknown = [t for t in rules if t not in targets.table.index]
        if unknown:
            logger.warning(f"compound rules of unknown targets: {', '.join(unknown)}")

        def expected(target):
            if target not in targets.table.index:
                return None
            return _expected(targets, target, time, self.config.target)

        return compound_rules(
            compounds,
            candidates,
            rules,
            lambda name: targets.target_of(name) or name,
            expected,
            keep,
            None
            if peaks is None or chromatograms is None
            else main_traces(chromatograms, peaks),
        )

    def _noise_merges(
        self,
        peaks: pd.DataFrame,
        compounds: pd.DataFrame,
        candidates: pd.DataFrame | None,
        chromatograms: pd.DataFrame | None = None,
    ) -> dict[int, list[int]]:
        """The noise merges of a run (``esper.processing.rules.noise_merges``), none
        without suspect screening or if the rule is off; ``chromatograms``: for the
        shape of the pieces of the saturated compounds (None: none saturated)."""
        from esper.processing.rules import main_traces, noise_merges

        if (
            self.method == TARGET
            or candidates is None
            or not self.config.rules.noise_merge
        ):
            return {}
        return noise_merges(
            peaks,
            compounds,
            candidates,
            self.libraries,
            self.config.rules.saturation_pieces,
            self.config.suspect.min_score,
            None if chromatograms is None else main_traces(chromatograms, peaks),
        )

    @property
    def spectra(self):
        """All the spectra of the libraries of suspect screening, for the co-elutions
        (``coelution.SpectrumMatrix``)."""
        if self._spectra is None:
            from esper.processing.coelution import SpectrumMatrix

            self._spectra = SpectrumMatrix(self.libraries, self.targets)
        return self._spectra

    def _coelutions(
        self,
        peaks: pd.DataFrame,
        compounds: pd.DataFrame,
        candidates: pd.DataFrame | None,
    ) -> list:
        """The co-elutions of a run (``esper.processing.coelution.find_coelutions``),
        none without suspect screening, retention indices or if the step is off."""
        from esper.processing.coelution import find_coelutions

        config = self.config.coelution
        if (
            self.method == TARGET
            or candidates is None
            or not config.enabled
            or not self.config.uses_retention_index
        ):
            return []
        return find_coelutions(
            peaks,
            compounds,
            candidates,
            self.spectra,
            config,
            self.config.suspect.max_ri_diff,
        )

    def _update_identification(
        self,
        mid: int,
        compounds: pd.DataFrame,
        candidates: pd.DataFrame | None,
        found: pd.DataFrame | None,
        replace: bool,
    ) -> None:
        """Store the identification of the compounds of a run (single transaction):
        their name, validation and RI, their candidates (``replace``: all of them again,
        else their RI, combined score and best) and its references found (None: kept)."""
        from esper.retention_index import store_run_references

        compounds = compounds.astype(object).where(compounds.notna(), None)
        with self.con:
            self.con.executemany(
                "UPDATE compound SET compound_name = ?, valid_candidate = ?,"
                " is_ref_ri = ?, retention_index = ?"
                " WHERE measurement_id = ? AND compound_idx = ?",
                [
                    (
                        r.compound_name,
                        r.valid_candidate,
                        r.is_ref_ri,
                        r.retention_index,
                        mid,
                        int(i),
                    )
                    for i, r in compounds.iterrows()
                ],
            )
            if candidates is not None and replace:
                self.con.execute(
                    "DELETE FROM compound_candidate WHERE measurement_id = ?", (mid,)
                )
                db.insert(
                    self.con,
                    "compound_candidate",
                    candidates.assign(measurement_id=mid),
                )
            elif candidates is not None:
                values = candidates.astype(object).where(candidates.notna(), None)
                self.con.executemany(
                    "UPDATE compound_candidate SET ri = ?, ri_diff = ?,"
                    " score_combined = ?, is_best = ?"
                    " WHERE measurement_id = ? AND compound_idx = ? AND rank = ?",
                    [
                        (
                            r.ri,
                            r.ri_diff,
                            r.score_combined,
                            r.is_best,
                            mid,
                            r.compound_idx,
                            r.rank,
                        )
                        for r in values.itertuples()
                    ],
                )
            if found is not None:
                store_run_references(self.con, mid, found)

    def retention_indices(self, measurement_id: int) -> pd.DataFrame:
        """The retention index step alone on a run whose peaks esper found: its
        references found again among its compounds as they are (fitted or not), the
        RI of its compounds, and with suspect screening the RI of the candidates, the
        best one and the validation (``identification.retention_indices``). The peaks,
        the fit and the identifications edited by hand are kept. Single transaction.

        Returns the references found (``esper.retention_index.FOUND_COLUMNS``).
        Raises ProcessingConfigError if the data directory does not use retention
        indices.
        """
        from esper.processing.identification import CANDIDATE_COLUMNS, retention_indices

        if not self.config.uses_retention_index:
            raise ProcessingConfigError(
                f"{self.data_dir}: no retention indices (processing: retention_index)"
            )
        mid = int(measurement_id)
        compounds = self._stored_compounds(mid)
        candidates = None
        if self.method != TARGET:
            candidates = pd.read_sql(
                "SELECT * FROM compound_candidate WHERE measurement_id = ?",
                self.con,
                params=(mid,),
            )[CANDIDATE_COLUMNS]
        compounds, candidates, found = retention_indices(
            compounds,
            candidates,
            self.references,
            self.targets,
            self.config.ri,
            self.config.suspect,
        )
        self._update_identification(mid, compounds, candidates, found, replace=False)
        self.record(mid, RETENTION_INDEX)
        return found

    def _time(self, mid: int):
        """The acquisition time of a measurement (where the targets are expected)."""
        row = self.con.execute(
            "SELECT acq_datetime FROM measurement WHERE measurement_id = ?", (mid,)
        ).fetchone()
        return None if row is None else row[0]

    def _chromatograms(self, mid: int) -> tuple[pd.DataFrame, object] | None:
        """(chromatograms, acquisition time) of a measurement, None without them."""
        chromatogram_file, time = self.con.execute(
            "SELECT chromatogram_file, acq_datetime FROM measurement"
            " WHERE measurement_id = ?",
            (mid,),
        ).fetchone()
        if chromatogram_file is None:
            return None
        return pd.read_parquet(self.data_dir / chromatogram_file), time

    def process(
        self,
        measurement_id: int,
        workers: int | None = None,
        pool: Executor | None = None,
        fit: bool = True,
    ) -> pd.DataFrame | None:
        """Detect, identify, store and fit (if ``fit``) the peaks of a measurement.

        Returns the peak table (fitted: see ``esper.fitting.fit_measurement``), None if the
        measurement has no chromatograms.
        """
        from esper.fitting import fit_measurement
        from esper.processing.detection import detect

        mid = int(measurement_id)
        run = self._chromatograms(mid)
        if run is None:
            return None
        frame, time = run
        peaks, compounds = detect(frame, self.config.baseline, self.config.detection)
        as_found = list(compounds.columns)
        peaks, compounds, candidates, found = self.identify(peaks, compounds, time)
        merges = self._noise_merges(peaks, compounds, candidates, frame)
        if merges:
            from esper.processing.rules import merge

            peaks, compounds = merge(peaks, compounds[as_found], merges)
            compounds = compounds.assign(compound_name=None, valid_candidate=0)
            peaks, compounds, candidates, found = self.identify(peaks, compounds, time)

        def screen(peaks, given, coelutions):
            given = given[as_found].assign(compound_name=None, valid_candidate=0)
            return self.identify(peaks, given, time, coelutions)[1:]

        given = self._neighbour_fragments(peaks, compounds, as_found, screen)
        shared = []
        if given is not None:
            peaks, compounds, candidates, found, _, shared = given
        coelutions = self._coelutions(peaks, compounds, candidates)
        if coelutions:
            from esper.processing.coelution import split

            peaks, compounds = split(peaks, compounds[as_found], coelutions)
            coelutions = [c for c in coelutions if c.partner_idx is not None]
            compounds = compounds.assign(compound_name=None, valid_candidate=0)
            peaks, compounds, candidates, found = self.identify(
                peaks, compounds, time, shared + coelutions
            )
        coelutions = shared + coelutions
        merges, names = self._compound_rules(
            compounds, candidates, time, _coelution_compounds(coelutions), peaks, frame
        )
        if merges:
            from esper.processing.rules import merge

            peaks, compounds = merge(peaks, compounds[as_found], merges)
            compounds = compounds.assign(compound_name=None, valid_candidate=0)
            peaks, compounds, candidates, found = self.identify(
                peaks, compounds, time, coelutions
            )
        if names:
            from esper.processing.rules import name_compounds

            compounds = name_compounds(compounds, names)
        _store(
            self.con, mid, self.method, peaks, compounds, candidates, found, coelutions
        )
        self.record(mid, DETECTION, IDENTIFICATION, RETENTION_INDEX)
        if not fit:
            return peaks
        from esper.provenance import run_fit_override_inputs

        fit_overrides = run_fit_override_inputs(self.con, mid)
        table = fit_measurement(
            self.con,
            mid,
            self.data_dir,
            workers,
            pool,
            self.config.fit,
            self.target_search,
        )
        self.record(mid, FIT, fit_overrides=fit_overrides)
        return table

    def process_compounds(
        self,
        measurement_id: int,
        names: list[str],
        workers: int | None = None,
        pool: Executor | None = None,
        fit: bool = True,
    ) -> pd.DataFrame | None:
        """Find, identify and fit (if ``fit``) only the compounds of some targets in a
        measurement (``names``: targets, see ``target_names``), replacing those it has;
        its other compounds are kept as they are.

        The peaks are found on the ions of these targets only, and target search looks
        for these targets only; the compounds it names are kept. Returns their peaks
        (fitted: see ``esper.fitting.fit_compounds``), None if the measurement has no
        chromatograms.
        """
        from esper.deconvolution import chromatogram_masses
        from esper.fitting import fit_compounds
        from esper.processing.detection import detect
        from esper.processing.identification import search_targets
        from esper.target_index import unit_mass

        mid = int(measurement_id)
        run = self._chromatograms(mid)
        if run is None:
            return None
        frame, time = run
        ions = {mass for name in names for mass in self.targets.masses_at(name, time)}
        on_ions = [c for c in chromatogram_masses(frame) if unit_mass(float(c)) in ions]
        alone = frame[on_ions]
        alone.attrs = dict(frame.attrs)  # e.g. a scan run (esper.sources.CONTINUOUS)
        peaks, compounds = detect(alone, self.config.baseline, self.config.detection)
        others = set(self.targets.table.index) - set(names)
        peaks, compounds = search_targets(
            peaks, compounds, self.targets, time, self.config.target, skip=others
        )
        compounds = compounds[compounds["compound_name"].isin(names)]
        peaks = peaks[peaks["compound_idx"].isin(compounds.index)]
        made = _replace_compounds(self.con, mid, self.method, names, peaks, compounds)
        if not fit:
            # the run's fit, if any, is no longer of all its compounds
            with self.con:
                self.con.execute(
                    "UPDATE measurement SET fit_version = NULL, fitted_at = NULL"
                    " WHERE measurement_id = ?",
                    (mid,),
                )
            return peaks
        return fit_compounds(
            self.con,
            mid,
            self.data_dir,
            made,
            workers,
            pool,
            self.config.fit,
            self.target_search,
        )


def summary(table: pd.DataFrame, con: sqlite3.Connection, mid: int) -> str:
    """One line on a processed measurement."""
    from esper.fitting import summary as fit_summary

    n_compounds, n_named = con.execute(
        "SELECT count(*), count(compound_name) FROM compound WHERE measurement_id = ?",
        (int(mid),),
    ).fetchone()
    fitted = fit_summary(table) if "fit_rt_s" in table else f"{len(table):4} peaks"
    return f"{n_compounds:3} compounds, {n_named:3} identified; {fitted}"
