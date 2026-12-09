"""Where the measurements of an esper data directory come from.

A data directory holds the runs of one instrument, declared in its ``esper.yaml``
(``instrument: tofwerk``). Each instrument is a module of this package that finds the runs
of a source path and reads them, with the peaks of its peak source if any:

=========== ===================================================== =====================
instrument  runs                                                  peak_source
=========== ===================================================== =====================
tofwerk     ``<run>.alpinac`` folders (made from the TOFWERK h5)  alpinac (optional)
gcwerks     ``<yy>/chromatograms/channel0/<run>`` of a GCwerks    None
            directory (chromatograms only)
synspec     ``D_<yymm>/D_<yymmdd>/M_<ddhhmm>.BIN`` of a Synspec    None
            GC 955 (chromatogram of its detector only)
=========== ===================================================== =====================

A source module has:

- ``INSTRUMENT``: its name; ``PEAK_SOURCE``: where the peaks of its runs come from
  (``measurement.peak_source``), None if it has none;
- optionally ``OPTIONAL_PEAKS = True``: its runs can also be read without their peaks,
  which a data directory with a processing method does (esper finds them; see
  :func:`peak_source`). Its ``find_runs`` then takes ``peaks``;
- ``find_runs(path) -> list[Run]``: the runs of a path, sorted;
- ``read(run) -> MeasurementImport``: everything to store of a run;
- ``refresh(con, run)``: update what can change without importing the run again (called
  for the unchanged runs; e.g. the mass calibration);
- optionally ``read_targets(path, config) -> esper.targets.Targets``: the targets that
  the instrument defines itself (GCwerks: peak.list and peakid), imported by each upload
  (``config``: the esper.yaml of the data directory). Without it, the targets come from
  a target list (``esper targets``).

:mod:`esper.upload` stores what they read.
"""

from __future__ import annotations

import importlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from esper.mass_cal import RunCalibration

logger = logging.getLogger(__name__)

TOFWERK = "tofwerk"
GCWERKS = "gcwerks"
SYNSPEC = "synspec"
INSTRUMENTS = (TOFWERK, GCWERKS, SYNSPEC)
# Instrument of the data directories made before it was declared (all tofwerk)
LEGACY_INSTRUMENT = TOFWERK
# Attribute of a chromatogram frame (stored in its parquet file): "1" when a mass without
# a value in a scan was swept but not found there (GCwerks scan runs), its curve then
# links the values around; without it, a missing value is a gap (not measured: the
# time windows of SIM)
CONTINUOUS = "esper.continuous"

# e.g. 241007.0423.air.1 (port 1), or without port (GCwerks: 260112.1907.tune)
_NAME_RE = re.compile(
    r"^(?P<date>\d{6})\.(?P<time>\d{4})\.(?P<type>[^.]+)(?:\.(?P<port>\d+))?$"
)


def parse_measurement_name(name: str) -> dict:
    """Split 'YYMMDD.HHMM.<type>[.<port>]' into its parts (None if not matching); the
    port: the inlet port of the instrument the sample came from."""
    m = _NAME_RE.match(name)
    if m is None:
        return {"acq_datetime": None, "sample_type": None, "port": None}
    dt = datetime.strptime(m["date"] + m["time"], "%y%m%d%H%M")
    return {
        "acq_datetime": dt.isoformat(),
        "sample_type": m["type"],
        "port": None if m["port"] is None else int(m["port"]),
    }


@dataclass
class Run:
    """A run found in a source path."""

    name: str
    path: Path
    """What the run was read from (``measurement.source_dir``)."""
    file: Path | None
    """The file whose size and mtime tell whether the run changed; None: the run is not
    complete (not imported)."""
    peaks: bool = True
    """Whether the run is read with the peaks of its source (``PEAK_SOURCE``)."""


@dataclass
class MeasurementImport:
    """Everything stored of a run (the optional parts are None when the source has none)."""

    run: Run
    instrument: str
    peak_source: (
        str | None
    )  # where the peaks come from (e.g. 'alpinac'), None: no peaks
    rt_start_s: float | None = None
    rt_stop_s: float | None = None
    cleaning: str | None = None
    # Chromatograms: a file to copy (with its parts, esper.chromatograms.part_path), or
    # a frame to write (index rt [s], one column per unit mass and 'tic')
    chromatogram_file: Path | None = None
    chromatogram_frame: pd.DataFrame | None = None
    # Tables of the database, without measurement_id
    peaks: pd.DataFrame | None = None
    compounds: pd.DataFrame | None = None
    candidates: pd.DataFrame | None = None
    # Mass calibration and start of the acquisition (esper.mass_cal); stored if it has
    # a calibration
    calibration: RunCalibration | None = None
    # Start of the acquisition (UTC) when there is no calibration to give it
    acq_start: datetime | None = None
    acq_start_source: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.run.name


class InstrumentError(ValueError):
    """The instrument of a data directory is unknown, not declared, or not the one asked."""


def in_dates(
    name: str, after: datetime | None = None, before: datetime | None = None
) -> bool:
    """Whether the run ``name`` (``YYMMDD.HHMM...``) was started on or after ``after``
    and before ``before`` (None: no limit). Without a date in its name: only without
    limits."""
    if after is None and before is None:
        return True
    started = parse_measurement_name(name)["acq_datetime"]
    if started is None:
        return False
    started = datetime.fromisoformat(started)
    return (after is None or started >= after) and (before is None or started < before)


def name_width(names: Iterable[str]) -> int:
    """The width of the longest run name, for ``run_label``."""
    return max(map(len, names), default=0)


def run_label(name: str, width: int = 0) -> str:
    """``name:`` padded to ``width`` + 1 (``width``: of the longest run name printed), so
    that what is printed after the names of the runs is aligned."""
    return f"{name}:".ljust(width + 1)


def peak_source(source, method: str | None) -> str | None:
    """Where the peaks of the runs of an instrument (its ``source`` module) come from in a
    data directory with the processing ``method``: its own (``PEAK_SOURCE``), unless they
    are optional (``OPTIONAL_PEAKS``) and the data directory has a method: then None, esper
    finds them (:mod:`esper.processing`)."""
    if method is not None and getattr(source, "OPTIONAL_PEAKS", False):
        return None
    return source.PEAK_SOURCE


def find_runs(source, path: Path, method: str | None) -> list[Run]:
    """The runs of ``path`` of an instrument (its ``source`` module), read with or without
    their peaks as :func:`peak_source` says for the processing ``method``."""
    if getattr(source, "OPTIONAL_PEAKS", False):
        return source.find_runs(path, peaks=peak_source(source, method) is not None)
    return source.find_runs(path)


def get_source(instrument: str):
    """The module of an instrument."""
    if instrument not in INSTRUMENTS:
        raise InstrumentError(
            f"Unknown instrument {instrument!r}, expected one of {', '.join(INSTRUMENTS)}"
        )
    return importlib.import_module(f"esper.sources.{instrument}")


def declared_instrument(data_dir: Path) -> str | None:
    """The ``instrument`` of the esper.yaml of a data directory, None if not declared."""
    from esper import db

    instrument = db.read_config(data_dir).get("instrument")
    if instrument is not None and instrument not in INSTRUMENTS:
        raise InstrumentError(
            f"{Path(data_dir) / db.CONFIG_FILENAME}: unknown instrument {instrument!r},"
            f" expected one of {', '.join(INSTRUMENTS)}"
        )
    return instrument


def declare_instrument(data_dir: Path, instrument: str) -> None:
    """Add ``instrument: <instrument>`` to the esper.yaml of a data directory (created if
    needed; its other lines and comments are kept)."""
    from esper import db

    get_source(instrument)  # known
    path = Path(data_dir) / db.CONFIG_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text() if path.is_file() else ""
    if text and not text.endswith("\n"):
        text += "\n"
    path.write_text(f"{text}instrument: {instrument}\n")
    logger.info(f"{path}: instrument {instrument} declared")


def resolve_instrument(
    data_dir: Path, instrument: str | None = None, source: Path | None = None
) -> str:
    """The instrument of a data directory, declared in its esper.yaml if not yet.

    ``instrument``: as asked (e.g. ``esper upload --instrument``), must be the declared one.
    Not declared and not asked: the data directory must have a database already (made
    before the instruments were declared: :data:`LEGACY_INSTRUMENT`).
    """
    from esper import db
    from esper.sources.gcwerks import gcwerks_root

    data_dir = Path(data_dir)
    declared = declared_instrument(data_dir)
    if declared is not None:
        if instrument is not None and instrument != declared:
            raise InstrumentError(
                f"{data_dir} has the runs of {declared} (its {db.CONFIG_FILENAME}),"
                f" not of {instrument}"
            )
        return declared
    if instrument is None:
        if source is not None and gcwerks_root(source) is not None:
            raise InstrumentError(
                f"{source} is a GCwerks directory: declare the instrument of {data_dir}"
                f" (--instrument {GCWERKS})"
            )
        if not db.db_path(data_dir).is_file():
            raise InstrumentError(
                f"New data directory {data_dir}: give its instrument"
                f" (--instrument {'|'.join(INSTRUMENTS)})"
            )
        instrument = LEGACY_INSTRUMENT
    else:
        get_source(instrument)
    declare_instrument(data_dir, instrument)
    return instrument
