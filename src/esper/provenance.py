"""Provenance of the processing of the runs: what each part of a run was made from, so that
a change of its inputs marks it outdated (``measurement_provenance``; step 7b of the
refactoring plan).

Each part of the processing of a run records its inputs (JSON), their hash, the package
versions and when it was done:

- ``detection``: the baseline and detection config (``processing:``), ``DETECTION_VERSION``;
- ``identification``: the method, its config (``target:`` or ``suspect:``), the rules, the
  targets (their tables, not their RIs) and, with suspect screening, the library spectra
  matched (the content of their files); ``IDENTIFICATION_VERSION``;
- ``retention_index`` (if used): the ``ri:`` config, the references and the target RIs;
- ``fit``: the fit config and ``esper.fitting.FIT_VERSION``.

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
IDENTIFICATION_VERSION = 1
RETENTION_INDEX_VERSION = 1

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


def _plain(value):
    """A config (dataclass, enum, path, tuple) as JSON values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, Enum):
        return _plain(value.value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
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


def current_inputs(con: sqlite3.Connection, config) -> dict[str, dict]:
    """The inputs of each part of the processing of the data directory now (``config``:
    its ``ProcessingConfig``): the fit only without a method. Without the identification
    if the libraries of suspect screening cannot be read (``LibrariesUnavailable``,
    warned): not known then (no run is outdated by it, none recorded with it)."""
    from esper.fitting import FIT_VERSION

    inputs = {FIT: {"version": FIT_VERSION, "fit": _plain(config.fit)}}
    if config.method is None:
        return inputs
    inputs[DETECTION] = {
        "version": DETECTION_VERSION,
        "baseline": _plain(config.baseline),
        "detection": _plain(config.detection),
    }
    targets = {t: table_hash(con, t, c) for t, c in _TARGET_TABLES.items()}
    identification = {
        "version": IDENTIFICATION_VERSION,
        "method": config.method,
        "retention_index": config.uses_retention_index,
        "rules": _plain(config.rules),
        "targets": targets,
    }
    if config.method == TARGET:
        identification["target"] = _plain(config.target)
    else:
        from esper.target_index import TargetIndex

        identification["suspect"] = _plain(config.suspect)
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
            "ri": _plain(config.ri),
            "references": table_hash(con, "ri_reference", _REFERENCE_COLUMNS),
            "target_ris": table_hash(con, "target", "name, ri"),
        }
    return inputs


def versions() -> dict[str, str]:
    """The versions of the packages of the processing."""
    import peaxart

    import esper

    return {"esper": esper.__version__, "peaxart": peaxart.__version__}


def record(
    con: sqlite3.Connection, measurement_id: int, inputs: dict[str, dict], parts
) -> None:
    """Record ``parts`` of the processing of a run as done now with ``inputs`` (those of
    ``current_inputs``; a part without inputs is skipped). Single transaction."""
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
    ``current_inputs``); the runs without a record of a part are not in it."""
    if not db.table_columns(con, "measurement_provenance"):
        return {}
    now = {part: input_hash(value) for part, value in inputs.items()}
    out: dict[int, set[str]] = {}
    for mid, part, recorded in con.execute(
        "SELECT measurement_id, part, input_hash FROM measurement_provenance"
    ):
        if part in now and recorded != now[part]:
            out.setdefault(int(mid), set()).add(part)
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
