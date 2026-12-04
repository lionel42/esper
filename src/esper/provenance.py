"""Provenance of the processing of the runs: what each part of a run was made from, so that
a change of its inputs marks it outdated (``measurement_provenance``; step 7b of the
refactoring plan).

Each part of the processing of a run records its inputs (JSON), their hash, the package
versions and when it was done:

- ``detection``: the baseline and detection config (``processing:``), ``DETECTION_VERSION``;
- ``identification``: the method, its config (``target:`` or ``suspect:``), the rules, the
  targets (their tables, not their RIs) and, with suspect screening, the library spectra
  matched (the content of their files) and the co-elution step (``coelution:``);
  ``IDENTIFICATION_VERSION``;
- ``retention_index`` (if used): the ``ri:`` config, the references and the target RIs;
- ``fit``: the fit config and ``esper.fitting.FIT_VERSION``; and, of a run that fit overrides
  apply to (``esper.fit_overrides``), what they fit (``fit_override_inputs``): saving,
  changing or deleting an override outdates the fit of the runs it applies to.

A part is outdated when the hash of its inputs now differs from the recorded one; a run
without a record of a part (processed before provenance existed) is not known to be
outdated. The package versions are recorded, not compared: bump the ``*_VERSION`` of a
part when its code changes its results (as ``FIT_VERSION``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import sqlite3
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from esper import db
from esper.processing import TARGET

logger = logging.getLogger(__name__)

DETECTION = "detection"
IDENTIFICATION = "identification"
RETENTION_INDEX = "retention_index"
FIT = "fit"
PARTS = (DETECTION, IDENTIFICATION, RETENTION_INDEX, FIT)

# Increase when the code of a part changes its results
DETECTION_VERSION = 1
IDENTIFICATION_VERSION = 2  # 2: the co-elution step
RETENTION_INDEX_VERSION = 3  # 2: a compound not validated has no name; 3: the
# references found near their rt in the reference run, the RI on its scale (aligned)

# The target tables and their columns that the identification depends on (not their RIs:
# the retention_index part)
_TARGET_TABLES = {
    "target": "name, rt_ref_s",
    "target_ion": "name, valid_from, rank, ion, exact_mass, mass, spectrum_ref",
    "target_alias": "alias, name",
    "target_rt": "name, valid_from, rt_s, window_s",
}
# The columns of the references that the retention indices depend on (not their note)
_REFERENCE_COLUMNS = "name, ri, names, occurrence, enabled"


def plain(value):
    """A config (dataclass, enum, path, tuple) as JSON values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, Enum):
        return plain(value.value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float | int | str | bool) or value is None:
        return value
    return repr(value)


def input_hash(inputs: dict) -> str:
    """The hash of the inputs of a part (16 hex digits of their JSON's SHA-256)."""
    text = json.dumps(inputs, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _hash_rows(rows) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, default=str).encode())
    return digest.hexdigest()[:16]


def table_hash(con: sqlite3.Connection, table: str, columns: str) -> str | None:
    """The hash of ``columns`` of the rows of a table (in a stable order; the columns
    it does not have are left out), None without the table."""
    have = db.table_columns(con, table)
    if not have:
        return None
    names = [c.strip() for c in columns.split(",") if c.strip() in have]
    rows = con.execute(f"SELECT {', '.join(names)} FROM {table}").fetchall()
    return _hash_rows(sorted(rows, key=lambda r: json.dumps(r, default=str)))


class LibrariesUnavailable(Exception):
    """The libraries of suspect screening cannot be read (e.g. peaksdb not mounted)."""


def library_hash(suspect, names: set[str] | None) -> str:
    """The hash of the library spectra matched by suspect screening: the content of the
    files of its libraries (``suspect.libraries`` in ``suspect.peaksdb``), of ``names``
    only (``targets_only``; None: all).

    Raises LibrariesUnavailable if a library is unknown, its folder missing or a file
    unreadable: then the libraries are not known, not changed.
    """
    from esper.libraries import READERS, select_libraries

    try:
        libraries = select_libraries(suspect.libraries, Path(suspect.peaksdb))
    except ValueError as e:
        raise LibrariesUnavailable(str(e)) from None
    digest = hashlib.sha256()
    for lib in libraries:
        digest.update(f"library {lib.name}\n".encode())
        if not lib.path.is_dir():
            raise LibrariesUnavailable(f"library folder not found: {lib.path}")
        for file in sorted(lib.path.iterdir()):
            if file.suffix in READERS and (names is None or file.stem in names):
                try:
                    content = file.read_bytes()
                except OSError as e:
                    raise LibrariesUnavailable(str(e)) from None
                digest.update(file.name.encode() + b"\n" + content)
    return digest.hexdigest()[:16]


def fit_inputs(config) -> dict:
    """The inputs of the fit of the data directory (``config``: its
    ``ProcessingConfig``), without the overrides of each run (``with_fit_overrides``)."""
    from esper.fitting import FIT_VERSION

    return {"version": FIT_VERSION, "fit": plain(config.fit)}


def current_inputs(con: sqlite3.Connection, config) -> dict[str, dict]:
    """The inputs of each part of the processing of the data directory now (``config``:
    its ``ProcessingConfig``): the fit only without a method. Without the identification
    if the libraries of suspect screening cannot be read (``LibrariesUnavailable``,
    warned): not known then (no run is outdated by it, none recorded with it)."""
    inputs = {FIT: fit_inputs(config)}
    if config.method is None:
        return inputs
    inputs[DETECTION] = {
        "version": DETECTION_VERSION,
        "baseline": plain(config.baseline),
        "detection": plain(config.detection),
    }
    targets = {t: table_hash(con, t, c) for t, c in _TARGET_TABLES.items()}
    identification = {
        "version": IDENTIFICATION_VERSION,
        "method": config.method,
        "retention_index": config.uses_retention_index,
        "rules": plain(config.rules),
        "targets": targets,
    }
    if config.method == TARGET:
        identification["target"] = plain(config.target)
    else:
        from esper.target_index import TargetIndex

        identification["suspect"] = plain(config.suspect)
        identification["coelution"] = plain(config.coelution)
        names = None
        if config.suspect.targets_only:
            names = TargetIndex.from_db(con).names_with_rt() or None
        try:
            identification["libraries"] = library_hash(config.suspect, names)
        except LibrariesUnavailable as e:
            logger.warning(f"libraries not readable ({e}): identification not checked")
            identification = None
    if identification is not None:
        inputs[IDENTIFICATION] = identification
    if config.uses_retention_index:
        inputs[RETENTION_INDEX] = {
            "version": RETENTION_INDEX_VERSION,
            "ri": plain(config.ri),
            "references": table_hash(con, "ri_reference", _REFERENCE_COLUMNS),
            "target_ris": table_hash(con, "target", "name, ri"),
        }
    return inputs


def _fit_override_input(fit_override) -> dict:
    """What an override changes in the fit (not when it applies: valid_from, valid_to,
    sample_types; nor its id, date or note)."""
    return {
        "target": fit_override.target,
        "mass": float(fit_override.mass),
        "rt_from_s": float(fit_override.rt_from),
        "rt_to_s": float(fit_override.rt_to),
        "params": plain(fit_override.params),
    }


def fit_override_inputs(
    con: sqlite3.Connection, measurement_id: int | None = None
) -> dict[int, list[dict]]:
    """measurement_id -> the fit overrides that apply to the run (``_fit_override_input``,
    sorted), of the runs with some (``measurement_id``: of that run only)."""
    from esper.fit_overrides import read_fit_overrides, run_fit_overrides

    fit_overrides = read_fit_overrides(con)
    if not fit_overrides:
        return {}
    where, params = (
        ("", ())
        if measurement_id is None
        else (" WHERE measurement_id = ?", (int(measurement_id),))
    )
    out = {}
    for mid, time, sample_type in con.execute(
        f"SELECT measurement_id, acq_datetime, sample_type FROM measurement{where}",
        params,
    ):
        applying = run_fit_overrides(fit_overrides, time, sample_type)
        if applying:
            out[int(mid)] = sorted(
                (_fit_override_input(o) for o in applying),
                key=lambda o: (o["target"], o["mass"]),
            )
    return out


def run_fit_override_inputs(
    con: sqlite3.Connection, measurement_id: int
) -> list[dict] | None:
    """The fit overrides that apply to a run now (``fit_override_inputs``), None if
    none: read before fitting it, for ``record``."""
    return fit_override_inputs(con, measurement_id).get(int(measurement_id))


def with_fit_overrides(fit: dict, fit_overrides: list[dict] | None) -> dict:
    """The inputs of the fit of a run: ``fit`` (of the data directory, ``fit_inputs``)
    and the overrides that apply to the run (none: ``fit`` as it is, the hash of the
    runs without overrides unchanged)."""
    return {**fit, "fit_overrides": fit_overrides} if fit_overrides else fit


def versions() -> dict[str, str]:
    """The versions of the packages of the processing."""
    import peaxart

    import esper

    return {"esper": esper.__version__, "peaxart": peaxart.__version__}


_NOW = object()


def record(
    con: sqlite3.Connection,
    measurement_id: int,
    inputs: dict[str, dict],
    parts,
    fit_overrides=_NOW,
) -> None:
    """Record ``parts`` of the processing of a run as done now with ``inputs`` (those of
    ``current_inputs``; a part without inputs is skipped). The fit with the overrides
    that apply to the run, ``fit_overrides``: those read before fitting it
    (``run_fit_override_inputs``; one saved meanwhile then outdates the fit), default
    those of now. Single transaction."""
    if FIT in parts and FIT in inputs:
        if fit_overrides is _NOW:
            fit_overrides = run_fit_override_inputs(con, measurement_id)
        inputs = {**inputs, FIT: with_fit_overrides(inputs[FIT], fit_overrides)}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    package_versions = json.dumps(versions(), sort_keys=True)
    rows = [
        (
            int(measurement_id),
            part,
            input_hash(inputs[part]),
            json.dumps(inputs[part], sort_keys=True, default=str),
            package_versions,
            now,
        )
        for part in parts
        if part in inputs
    ]
    with con:
        con.executemany(
            "INSERT OR REPLACE INTO measurement_provenance (measurement_id, part,"
            " input_hash, inputs, versions, done_at) VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )


def forget(con: sqlite3.Connection, measurement_id: int, parts=PARTS) -> None:
    """Drop the record of ``parts`` of a run (e.g. its fit, when its peaks are found
    again), in the caller's transaction."""
    marks = ", ".join("?" * len(parts))
    con.execute(
        f"DELETE FROM measurement_provenance WHERE measurement_id = ? AND part IN ({marks})",
        (int(measurement_id), *parts),
    )


def outdated(con: sqlite3.Connection, inputs: dict[str, dict]) -> dict[int, set[str]]:
    """measurement_id -> its parts recorded with other inputs than ``inputs`` (those of
    ``current_inputs``; the fit with the overrides that apply to each run, see
    ``fit_override_inputs``); the runs without a record of a part are not in it, but
    for the fit overrides: the fitted runs without a record of their fit (fitted before
    provenance existed) that an override applies to, or whose peaks were fitted with
    one (since deleted, or changed), have their fit outdated."""
    if not db.table_columns(con, "measurement_provenance"):
        return {}
    now = {part: input_hash(value) for part, value in inputs.items()}
    fit_overrides = fit_override_inputs(con) if FIT in inputs else {}
    fit_now = {
        mid: input_hash(with_fit_overrides(inputs[FIT], run))
        for mid, run in fit_overrides.items()
    }
    out: dict[int, set[str]] = {}
    for mid, part, recorded in con.execute(
        "SELECT measurement_id, part, input_hash FROM measurement_provenance"
    ):
        mid = int(mid)
        expected = fit_now.get(mid, now.get(part)) if part == FIT else now.get(part)
        if expected is not None and recorded != expected:
            out.setdefault(mid, set()).add(part)
    if FIT in inputs:
        for mid in _unrecorded_with_fit_overrides(con, set(fit_overrides)):
            out.setdefault(mid, set()).add(FIT)
    return out


def _unrecorded_with_fit_overrides(
    con: sqlite3.Connection, covered: set[int]
) -> set[int]:
    """The fitted runs without a record of their fit that a fit override applies to
    (``covered``) or whose peaks were fitted with one."""
    unrecorded = {
        mid
        for (mid,) in con.execute(
            "SELECT measurement_id FROM measurement WHERE fit_version IS NOT NULL"
            " AND measurement_id NOT IN (SELECT measurement_id FROM"
            " measurement_provenance WHERE part = ?)",
            (FIT,),
        )
    }
    if not unrecorded:
        return set()
    out = unrecorded & covered
    if "fit_override_id" in db.table_columns(con, "peak"):
        marks = ", ".join("?" * len(unrecorded))
        out |= {
            mid
            for (mid,) in con.execute(
                "SELECT DISTINCT measurement_id FROM peak WHERE fit_override_id IS NOT"
                f" NULL AND measurement_id IN ({marks})",
                tuple(unrecorded),
            )
        }
    return out


def changes(recorded: dict, now: dict, prefix: str = "") -> list[str]:
    """The keys (dotted) whose values differ between two inputs of a part."""
    out = []
    for key in sorted(set(recorded) | set(now)):
        a, b = recorded.get(key), now.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out += changes(a, b, f"{prefix}{key}.")
        elif a != b:
            out.append(f"{prefix}{key}")
    return out


def recorded_inputs(
    con: sqlite3.Connection, measurement_id: int, part: str
) -> dict | None:
    """The inputs recorded for a part of a run, None if none."""
    row = con.execute(
        "SELECT inputs FROM measurement_provenance WHERE measurement_id = ? AND part = ?",
        (int(measurement_id), part),
    ).fetchone()
    return None if row is None else json.loads(row[0])
