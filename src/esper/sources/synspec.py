"""Runs of a Synspec GC 955 gas chromatograph (instrument ``synspec``), e.g. the BTEX of Dübendorf.

The instrument writes each run twice, in a day folder of a month folder::

    <station>/
        D_<yymm>/D_<yymmdd>/M_<ddhhmm>.BIN     # SYNTECH binary datafile, version 8.1
        D_<yymm>/D_<yymmdd>/M_<ddhhmm>.TXT     # the detector signals only

The TXT file has one line per point: ``<point>\\t <detector 1>\\t <detector 2>`` (integers).
The BIN file has the same signals (identical values), the status of the instrument at
each point and a header. Its format is not documented; what is read here was found from
the files (2026, DUE) and checked against the summary files of the instrument (``RD<yyyymm>.TXT``):

- header, :data:`HEADER_SIZE` bytes:

  ====== =================================================================================
  offset
  ====== =================================================================================
  0x00   ``SYNTECH  binary datafile version 8.1``, then ``0x1a``
  0x2b   uint16: size of a point (30)
  0x7f   end of the latest validation series (uint16 year, month, day, hour, minute):
         the validation runs are in ``VALIDATIONRUNS.TXT``, not saved as ``M_`` files
  0xa6   start of the run, UTC (uint16 year, month, day, hour, minute): that of the
         file name; the instrument clock has no daylight saving time, taken as UTC
  0xac   flags: ``0x10`` the run is flagged bad (code ``B`` of the RD files)
  0xad   sample type: 0 air (``N``), 4 zero (``Z``), 8 tank (``S``)
  0xae   name of the method (``act_run``), NUL terminated
  0x222  program file (``C:\\GC955\\act_run.prg``), NUL terminated
  0x346  name of the device (``ODON DEVICE``), one byte of length then the name
  ====== =================================================================================

- then one record of 30 bytes per point (:data:`RECORD`), every :data:`INTERVAL_S` s from
  rt 0 (the retention times of the RD files are the apexes at ``point * 0.2 s``, to 0.6 s):

  ====== ========== ==================================================================
  offset name       what
  ====== ========== ==================================================================
  0      detector1  int32: signal of detector 1 (the TXT), the BTEX of DUE
  4      status1    uint8 (8)
  5      detector2  int32: signal of detector 2 (the TXT), flat at DUE (not connected)
  9      status2    uint8 (8)
  10     analog1    uint16: ramps 150 -> 170 during the run (oven? x 0.01 °C)
  12     analog2    uint16: ~129, up to ~283 at the start (trap desorption? x 0.01 °C)
  14     analog3    uint16: ~3150
  16     analog4    uint16: ~149
  18     analog5    uint16: ~974 idle, ~858 while sampling (pressure? hPa)
  20     digital1   uint8: bits (valves?)
  21     digital2   uint8: bits (valves?)
  22     pump_steps uint16: steps of the sampling pump in the stroke (0 ... 1500; 1500
                    steps = 35 ml, by the documentation of the RD files)
  24     pump_state uint8: 1 idle, 2 sampling ...
  25     stroke     uint8: stroke of the sampling (0 ... 4)
  26     byte26     uint8 (0)
  27     byte27     uint8 (91 ... 100)
  28     analog6    uint16: ~2900, the sample temperature (``sample T`` of RD) x 0.01 °C
  ====== ========== ==================================================================

The meanings with a "?" are guesses. A run stopped before its end has fewer points.

esper stores the signal of :data:`DETECTOR` as the ``tic`` of the run (there are no
masses); the other signals and the status are read with :func:`read_bin`::

    run = read_bin("D_2610/D_261031/M_312340.BIN")
    run.header.start, run.header.sample_type  # 2026-10-31 23:40, 'air'
    run.header.bad                            # flagged bad by the instrument
    run.data["detector1"]                     # index rt [s]

The runs are named ``yymmdd.hhmm.<sample type>`` (``261031.2340.air``, UTC), from their
header.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import struct
from dataclasses import dataclass, field
from datetime import datetime
from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd

from esper.sources import SYNSPEC, MeasurementImport, Run

logger = logging.getLogger(__name__)

INSTRUMENT = SYNSPEC
PEAK_SOURCE = None  # chromatograms only
# measurement.acq_start_source: the start in the header of the BIN file (UTC, to the minute)
START_FILE = "synspec"
PROVENANCE = "esper.synspec"

MAGIC = b"SYNTECH  binary datafile version "
VERSIONS = ("8.1",)
"""Versions of the format whose layout was checked (others: read with a warning)."""
HEADER_SIZE = 994
"""Bytes before the first point: not in the header (nor the number of points: from the
size of the file)."""
INTERVAL_S = 0.2
"""Time between two points [s] (5 Hz): not in the header, from the retention times of
the RD files."""
DETECTOR = "detector1"
"""The detector stored as the chromatogram (``tic``) of a run."""
RECORD = np.dtype(
    [
        ("detector1", "<i4"),
        ("status1", "u1"),
        ("detector2", "<i4"),
        ("status2", "u1"),
        ("analog1", "<u2"),
        ("analog2", "<u2"),
        ("analog3", "<u2"),
        ("analog4", "<u2"),
        ("analog5", "<u2"),
        ("digital1", "u1"),
        ("digital2", "u1"),
        ("pump_steps", "<u2"),
        ("pump_state", "u1"),
        ("stroke", "u1"),
        ("byte26", "u1"),
        ("byte27", "u1"),
        ("analog6", "<u2"),
    ]
)
"""A point of the BIN file (packed, 30 bytes), see the module."""
assert RECORD.itemsize == 30

BAD_FLAG = 0x10
"""Bit of the flags of a run flagged bad by the instrument."""
SAMPLE_TYPES = {0: "air", 4: "zero", 8: "tank"}
"""Sample type of the codes of the header (others: ``code<n>``)."""

_RECORD_SIZE_AT = 0x2B
_LAST_VALIDATION_AT = 0x7F
_START_AT = 0xA6
_FLAGS_AT = 0xAC
_SAMPLE_CODE_AT = 0xAD
_METHOD_AT = 0xAE
_PROGRAM_AT = 0x222
_DEVICE_AT = 0x346

_MONTH_RE = re.compile(r"^D_\d{4}$")
_DAY_RE = re.compile(r"^D_\d{6}$")
_RUN_RE = re.compile(r"^M_\d{6}\.BIN$", re.IGNORECASE)


@dataclass
class SynspecHeader:
    """The header of a BIN file (see the module)."""

    version: str
    start: datetime
    """Start of the run, UTC (naive, to the minute): the instrument clock is taken as UTC."""
    flags: int
    sample_code: int
    method: str
    program: str
    device: str
    last_validation: datetime | None
    """End of the latest validation series (None if not set)."""
    raw: bytes = field(default=b"", repr=False)
    """The whole header (:data:`HEADER_SIZE` bytes), with the parts not decoded."""

    @property
    def bad(self) -> bool:
        """The run is flagged bad by the instrument (code ``B`` of the RD files)."""
        return bool(self.flags & BAD_FLAG)

    @property
    def sample_type(self) -> str:
        return SAMPLE_TYPES.get(self.sample_code, f"code{self.sample_code}")

    @property
    def name(self) -> str:
        """Name of the run in esper: ``yymmdd.hhmm.<sample type>``."""
        return f"{self.start:%y%m%d.%H%M}.{self.sample_type}"


@dataclass
class SynspecRun:
    """A run read from its BIN file (:func:`read_bin`)."""

    path: Path
    header: SynspecHeader
    data: pd.DataFrame
    """One row per point (index ``rt`` [s]), one column per field of :data:`RECORD`."""
    warnings: list[str] = field(default_factory=list)


def _datetime(raw: bytes, offset: int) -> datetime | None:
    year, month, day, hour, minute = struct.unpack_from("<H4B", raw, offset)
    if year == 0:
        return None
    return datetime(year, month, day, hour, minute)


def _c_string(raw: bytes, offset: int, size: int = 256) -> str:
    return raw[offset : offset + size].split(b"\0", 1)[0].decode("latin1")


def parse_header(raw: bytes, path: str | PathLike = "") -> SynspecHeader:
    """The header of a BIN file, from its first :data:`HEADER_SIZE` bytes."""
    if not raw.startswith(MAGIC):
        raise ValueError(f"{path}: not a SYNTECH binary datafile")
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"{path}: header truncated ({len(raw)} bytes)")
    version = raw[len(MAGIC) : raw.index(b"\x1a", len(MAGIC))].decode("latin1")
    (record_size,) = struct.unpack_from("<H", raw, _RECORD_SIZE_AT)
    if record_size != RECORD.itemsize:
        raise ValueError(
            f"{path}: points of {record_size} bytes, not {RECORD.itemsize}"
            f" (version {version} not supported)"
        )
    start = _datetime(raw, _START_AT)
    if start is None:
        raise ValueError(f"{path}: no start in the header")
    device_size = raw[_DEVICE_AT]
    return SynspecHeader(
        version=version,
        start=start,
        flags=raw[_FLAGS_AT],
        sample_code=raw[_SAMPLE_CODE_AT],
        method=_c_string(raw, _METHOD_AT, 64),
        program=_c_string(raw, _PROGRAM_AT),
        device=raw[_DEVICE_AT + 1 : _DEVICE_AT + 1 + device_size].decode("latin1"),
        last_validation=_datetime(raw, _LAST_VALIDATION_AT),
        raw=bytes(raw[:HEADER_SIZE]),
    )


def read_header(path: str | PathLike) -> SynspecHeader:
    """The header of a BIN file (only its first bytes are read)."""
    with open(path, "rb") as f:
        return parse_header(f.read(HEADER_SIZE), path)


def _name_warnings(path: Path, start: datetime) -> list[str]:
    """The file name ``M_<ddhhmm>`` is not the start of the header."""
    stem = path.stem
    if re.fullmatch(r"M_\d{6}", stem) and stem[2:] != f"{start:%d%H%M}":
        return [f"{path.name}: the header starts {start:%Y-%m-%d %H:%M}"]
    return []


def read_bin(path: str | PathLike) -> SynspecRun:
    """A run from its BIN file: header, and signals and status at each point."""
    path = Path(path)
    raw = path.read_bytes()
    header = parse_header(raw, path)
    size = len(raw) - HEADER_SIZE
    if size % RECORD.itemsize:
        raise ValueError(
            f"{path}: {size} bytes of points, not a multiple of {RECORD.itemsize}"
            " (being written?)"
        )
    records = np.frombuffer(raw, dtype=RECORD, offset=HEADER_SIZE)
    data = pd.DataFrame(records)
    data.index = pd.Index(np.arange(len(data)) * INTERVAL_S, name="rt")
    warnings = _name_warnings(path, header.start)
    if header.version not in VERSIONS:
        warnings.append(
            f"{path.name}: version {header.version} of the format, read as"
            f" {' / '.join(VERSIONS)}"
        )
    return SynspecRun(path, header, data, warnings)


def read_txt(path: str | PathLike) -> pd.DataFrame:
    """The TXT file of a run: index ``rt`` [s], columns ``detector1``, ``detector2``."""
    table = pd.read_csv(
        path, sep=r"\s+", header=None, names=["point", "detector1", "detector2"]
    )
    points = table.pop("point").to_numpy()
    if not np.array_equal(points, np.arange(len(points))):
        raise ValueError(f"{path}: the points are not 0, 1, 2 ...")
    table.index = pd.Index(points * INTERVAL_S, name="rt")
    return table


def is_run_file(path: Path) -> bool:
    return _RUN_RE.match(path.name) is not None and path.is_file()


def find_bin_files(source: str | PathLike) -> list[Path]:
    """The BIN files of ``source``, sorted by path (= by time).

    ``source``: the station folder (its ``D_<yymm>`` folders), a month folder, a day
    folder (``D_<yymmdd>``), or one file (the TXT file of a run: its BIN file).
    """
    source = Path(source)
    if source.is_file():
        if source.suffix.upper() == ".TXT":
            source = source.with_suffix(".BIN")
        return [source]
    if _DAY_RE.match(source.name):
        days = [source]
    elif _MONTH_RE.match(source.name):
        days = [p for p in source.iterdir() if _DAY_RE.match(p.name)]
    else:
        days = [
            day
            for month in source.iterdir()
            if _MONTH_RE.match(month.name) and month.is_dir()
            for day in month.iterdir()
            if _DAY_RE.match(day.name)
        ]
    files = [p for day in days if day.is_dir() for p in day.iterdir()]
    return sorted(p for p in files if is_run_file(p))


def find_runs(source: Path) -> list[Run]:
    """The runs of :func:`find_bin_files`, named from their header. A file whose header
    cannot be read is incomplete (not imported)."""
    runs = []
    for path in find_bin_files(source):
        try:
            name, file = read_header(path).name, path
        except (OSError, ValueError, struct.error) as e:
            logger.warning(f"{path}: {e}")
            name, file = path.stem, None
        runs.append(Run(name, path, file))
    unique: dict[str, Run] = {}
    for run in runs:  # the first kept: the upload would replace it by the next
        if run.name in unique:
            logger.warning(
                f"{run.path}: same run as {unique[run.name].path}, not imported"
            )
        else:
            unique[run.name] = run
    return sorted(unique.values(), key=lambda run: run.name)


def chromatogram_frame(run: SynspecRun) -> pd.DataFrame:
    """The chromatogram as esper stores it: index ``rt`` [s], ``tic`` the signal of
    :data:`DETECTOR`."""
    frame = pd.DataFrame(
        {"tic": run.data[DETECTOR].to_numpy(dtype=float)}, index=run.data.index
    )
    frame.index.name = "rt"
    return frame


def read(run: Run) -> MeasurementImport:
    synspec = read_bin(run.path)
    if synspec.data.empty:
        raise ValueError("no points")
    header = synspec.header
    frame = chromatogram_frame(synspec)
    frame.attrs[PROVENANCE] = json.dumps(
        {
            "file": str(Path(run.path).resolve()),
            "version": header.version,
            "start": header.start.isoformat(),
            "detector": DETECTOR,
            "flags": header.flags,
            "sample_code": header.sample_code,
            "method": header.method,
            "program": header.program,
            "device": header.device,
            "last_validation": None
            if header.last_validation is None
            else header.last_validation.isoformat(),
        }
    )
    warnings = list(synspec.warnings)
    if header.bad:
        warnings.append("flagged bad by the instrument")
    rt = frame.index
    return MeasurementImport(
        run=run,
        instrument=INSTRUMENT,
        peak_source=PEAK_SOURCE,
        rt_start_s=float(rt[0]),
        rt_stop_s=float(rt[-1]),
        chromatogram_frame=frame,
        acq_start=header.start,
        acq_start_source=START_FILE,
        warnings=warnings,
    )


def refresh(con: sqlite3.Connection, run: Run) -> None:
    """Nothing changes without changing the file."""


__all__ = [
    "DETECTOR",
    "HEADER_SIZE",
    "INSTRUMENT",
    "INTERVAL_S",
    "RECORD",
    "SAMPLE_TYPES",
    "VERSIONS",
    "SynspecHeader",
    "SynspecRun",
    "chromatogram_frame",
    "find_bin_files",
    "find_runs",
    "parse_header",
    "read",
    "read_bin",
    "read_header",
    "read_txt",
]
