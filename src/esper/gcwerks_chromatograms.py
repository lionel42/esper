"""Chromatograms of a run for GCwerks: the m/z windows of its peak identification, summed in the h5 file.

``esper gcwerks-chromatograms``. GCwerks quantifies the TOF runs on chromatograms of exact masses,
imported from one text file per run. The masses and rt windows come from the peak identification
of GCwerks (``integrator/<channel>/peakid/<version>``, :mod:`gcwerks.io.peakid`), the version that
applies at the start of the run (a version applies from the date of its name on):

- each ion (target and qualifiers) of the peakid lines is a chromatogram, named after its mass with
  4 decimals (GCwerks keeps 4);
- it is written in the rt windows ``rt ± max(window, min_half_window)`` of the lines where it is an
  ion, the windows less than ``merge_gap`` apart merged (rts within [0, end of the run]; a mass whose
  windows are all after the end of the run has an empty block);
- its signal is the sum of the points ``mass - mz_half_width < m/z < mass + mz_half_width``, with
  the mass calibration at the rt of each scan (drift), no baseline removed (GCwerks fits its own);
  some masses have a fixed m/z interval instead (``fixed_mz_windows``: the water ions, below the
  calibrated range, and masses given as integers);
- ``mass 0`` is the total ion current (all the points), over the whole run.

With ``rt_stop`` (e.g. the filament failed, ``twutils.check``), the scans after it are left out.

The file is named after the run (no suffix) and has this format, which GCwerks reads (keep it)::

    mass 0
    0.00 94884.1
    0.17 94503.0
    ...
    mass 17.0022
    1586.11 1234.5
    ...

one block per chromatogram (``mass 0`` first, then by mass): ``mass <name>``, then one line per
scan, ``<rt [s], 2 decimals> <intensity, 1 decimal>``.

The settings are the ``gcwerks_chromatograms:`` of the esper.yaml of a data directory
(:class:`GCWerksChromatogramsConfig`, :func:`read_config`)::

    gcwerks_chromatograms:
      peakid: /path/to/gcwerks/integrator/channel0/peakid   # or one peakid file for all runs
      output_dir: /path/to/gcwerks_chromatograms

    result = gcwerks_chromatograms("261031.1447.std.3.h5", config)
    result.chromatograms   # {"0": tic, "17.0022": Series (index rt), ...}
    result.write(config.output_dir)
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONFIG_KEY = "gcwerks_chromatograms"
"""Section of the esper.yaml of a data directory."""
GCWERKS_CHROMATOGRAMS_VERSION = 1
"""Version of the files written here (``esper update`` writes them again when it changes): bump it when a
change of the code changes them."""
TIC = "0"
"""Name of the total ion current in the file (``mass 0``)."""
FIXED_MZ_WINDOWS: dict[str, tuple[float, float]] = {
    # water: below the calibrated m/z range
    "17.0022": (16.5, 17.5),
    "18.0100": (17.5, 18.5),
    "19.0178": (18.5, 19.5),
    # given as integers in the peakid
    "95.0000": (94.6, 95.4),
    "114.0000": (113.6, 114.4),
}


def mass_name(mass: float) -> str:
    """Name of the chromatogram of a mass: 4 decimals, as GCwerks keeps them (``17.0022``)."""
    return f"{float(mass):.4f}"


@dataclass(frozen=True)
class GCWerksChromatogramsConfig:
    """``gcwerks_chromatograms:`` of the esper.yaml (see the module)."""

    peakid: Path | None = None
    """The peakid directory (the version that applies at the start of each run), or one peakid file."""
    output_dir: Path | None = None
    """Where the files are written."""
    min_half_window: float = 80.0
    """Minimum half width of the rt window around a peakid rt [s] (else the window of the line)."""
    merge_gap: float = 30.0
    """The rt windows of a mass less than this apart [s] are merged."""
    mz_half_width: float = 0.05
    """Half width of the m/z window of a mass."""
    fixed_mz_windows: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict(FIXED_MZ_WINDOWS)
    )
    """m/z interval of some masses (by name, :func:`mass_name`), instead of ``mass ± mz_half_width``."""


def config_from(
    section: Mapping | None, base_dir: Path | None = None, where: str = CONFIG_KEY
) -> GCWerksChromatogramsConfig:
    """The config of a ``gcwerks_chromatograms:`` section (relative paths: from ``base_dir``)."""
    if section is None:
        return GCWerksChromatogramsConfig()
    if not isinstance(section, Mapping):
        raise ValueError(f"{where}: expected 'key: value' entries")
    known = {f.name for f in fields(GCWerksChromatogramsConfig)}
    unknown = sorted(set(section) - known)
    if unknown:
        raise ValueError(
            f"{where}: unknown {', '.join(unknown)} (expected {', '.join(sorted(known))})"
        )
    values = {}
    for key, value in section.items():
        if value is None:
            continue
        if key in ("peakid", "output_dir"):
            path = Path(value).expanduser()
            values[key] = (
                path
                if path.is_absolute() or base_dir is None
                else Path(base_dir) / path
            )
        elif key == "fixed_mz_windows":
            if not isinstance(value, Mapping):
                raise ValueError(f"{where}.{key}: expected 'mass: [low, high]' entries")
            windows = {}
            for mass, bounds in value.items():
                try:
                    low, high = (float(b) for b in bounds)
                    windows[mass_name(mass)] = (low, high)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{where}.{key}.{mass}: expected [low, high], not {bounds!r}"
                    ) from None
                if not low < high:
                    raise ValueError(f"{where}.{key}.{mass}: low must be below high")
            values[key] = windows
        else:
            try:
                values[key] = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{where}.{key}: expected a number, not {value!r}"
                ) from None
    return GCWerksChromatogramsConfig(**values)


def read_config(data_dir: str | PathLike) -> GCWerksChromatogramsConfig:
    """The ``gcwerks_chromatograms:`` of the esper.yaml of a data directory (defaults without)."""
    from esper import db

    data_dir = Path(data_dir)
    where = f"{data_dir / db.CONFIG_FILENAME}: {CONFIG_KEY}"
    return config_from(db.read_config(data_dir).get(CONFIG_KEY), data_dir, where)


def run_start(file) -> pd.Timestamp:
    """Local start of a run (:class:`twutils.TofFile`): from its name ``yymmdd.hhmm...`` as GCwerks,
    else from the h5 file."""
    from gcwerks.io.peakid import version_start

    start = version_start(file.stem[:11])
    if start is None:
        utc = file.start_time
        if utc is None:
            raise ValueError(
                f"{file.path.name}: start unknown (not in the name nor in the file)"
            )
        start = pd.Timestamp(utc.astimezone().replace(tzinfo=None))
    return start


def peakid_file(peakid: str | PathLike, start: pd.Timestamp) -> Path:
    """The peakid file of a run starting at ``start``: ``peakid`` if a file, else the latest
    version of the directory that applies at ``start``."""
    from gcwerks.io.peakid import peakid_versions

    peakid = Path(peakid)
    if peakid.is_file():
        return peakid
    if not peakid.is_dir():
        raise FileNotFoundError(f"No peakid file or directory {peakid}")
    versions = peakid_versions(peakid)
    valid = versions[versions.index <= start]
    if valid.empty:
        first = f" (the first starts {versions.index[0]})" if len(versions) else ""
        raise ValueError(f"No version of {peakid} applies at {start}{first}")
    return Path(valid.iloc[-1])


def merge_windows(
    windows: list[tuple[float, float]], gap: float
) -> list[tuple[float, float]]:
    """rt windows sorted, those overlapping or less than ``gap`` apart merged."""
    merged: list[list[float]] = []
    for start, stop in sorted(windows):
        if merged and start < merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return [(a, b) for a, b in merged]


def chromatogram_windows(
    peakid: pd.DataFrame, config: GCWerksChromatogramsConfig | None = None
) -> pd.DataFrame:
    """The chromatograms of a peak identification (:func:`gcwerks.io.peakid.read_peakid`).

    :return: one row per rt window: ``name`` (:func:`mass_name`), ``mz_low``, ``mz_high``, ``rt_min``,
        ``rt_max``; sorted by mass, then rt.
    """
    from gcwerks.io.peakid import ION_COLUMNS

    config = config or GCWerksChromatogramsConfig()
    windows: dict[str, list[tuple[float, float]]] = {}
    for line in peakid.itertuples(index=False):
        rt, window = float(line.rt), float(line.window)
        if not math.isfinite(rt):
            continue
        half = max(window if math.isfinite(window) else 0.0, config.min_half_window)
        for ion in ION_COLUMNS:
            mass = float(getattr(line, ion))
            if math.isfinite(mass) and mass > 0:
                windows.setdefault(mass_name(mass), []).append(
                    (max(0.0, rt - half), rt + half)
                )
    rows = []
    for name in sorted(windows, key=float):
        low, high = config.fixed_mz_windows.get(
            name,
            (float(name) - config.mz_half_width, float(name) + config.mz_half_width),
        )
        rows += [
            (name, low, high, a, b)
            for a, b in merge_windows(windows[name], config.merge_gap)
        ]
    return pd.DataFrame(rows, columns=["name", "mz_low", "mz_high", "rt_min", "rt_max"])


@dataclass
class GCWerksChromatograms:
    """Result of :func:`gcwerks_chromatograms`."""

    chromatograms: dict[str, pd.Series]
    """``"0"`` (total ion current, whole run), then one per mass of the peakid (by mass, index rt in its
    windows; empty if they are after the end of the run)."""
    windows: pd.DataFrame
    """The windows of the chromatograms (:func:`chromatogram_windows`)."""
    peakid: Path
    """The peakid file used."""
    file: object
    """The run (:class:`twutils.TofFile`)."""
    runtime: float

    def write(
        self,
        output_dir: str | PathLike | None = None,
        path: str | PathLike | None = None,
    ) -> Path:
        """Write the file (:func:`write_gcwerks_file`): ``path``, or ``<output_dir>/<run>``."""
        if path is None:
            if output_dir is None:
                raise ValueError("output_dir or path needed")
            path = Path(output_dir) / self.file.stem
        return write_gcwerks_file(path, self.chromatograms)


def write_gcwerks_file(
    path: str | PathLike, chromatograms: Mapping[str, pd.Series]
) -> Path:
    """Write chromatograms in the GCwerks format (see the module). The file is written next to
    ``path`` under a hidden name, then renamed: never seen half written (e.g. by the upload to GCwerks)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w") as f:
            for name, serie in chromatograms.items():
                values = serie.to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"mass {name}: values not finite")
                f.write(f"mass {name}\n")
                f.writelines(
                    f"{rt:.2f} {value:.1f}\n"
                    for rt, value in zip(serie.index.to_numpy(dtype=float), values)
                )
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def read_gcwerks_file(path: str | PathLike) -> dict[str, pd.Series]:
    """Chromatograms of a GCwerks chromatogram file (:func:`write_gcwerks_file`): {name: Series (index rt)}."""
    rts: dict[str, list[float]] = {}
    values: dict[str, list[float]] = {}
    name = None
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        tokens = line.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        if len(tokens) != 2:
            raise ValueError(f"{path}:{number}: expected 2 columns: {line!r}")
        if tokens[0] == "mass":
            name = tokens[1]
            rts[name], values[name] = [], []
        elif name is None:
            raise ValueError(f"{path}:{number}: values before the first 'mass' line")
        else:
            rts[name].append(float(tokens[0]))
            values[name].append(float(tokens[1]))
    return {
        n: pd.Series(
            values[n],
            index=pd.Index(rts[n], dtype=float, name="rt"),
            dtype=float,
            name=n,
        )
        for n in rts
    }


def gcwerks_chromatograms(
    file,
    config: GCWerksChromatogramsConfig | None = None,
    peakid: str | PathLike | None = None,
    segments: tuple[int, int] | None = None,
    calibration=None,
    ionisation: str = "EI",
    rt_stop: float | None = None,
    block: int = 600,
) -> GCWerksChromatograms:
    """The chromatograms of a run for GCwerks (see the module).

    :param file: h5 file, or :class:`twutils.TofFile`.
    :param peakid: peakid directory or file (default ``config.peakid``).
    :param segments: segment range [start, stop[ read (summed): required for files with several.
    :param calibration: mass calibration, or its file; default ``twutils.calibration_for``.
    :param ionisation: name of the legacy calibration files.
    :param rt_stop: the scans after it are left out (default: the whole run).
    :param block: scans read at once.
    """
    import peaxart as px
    from gcwerks.io.peakid import read_peakid
    from twutils import TofFile

    from esper.chromatograms import mz_point_bounds, resolve_calibration

    t0 = time.perf_counter()
    config = config or GCWerksChromatogramsConfig()
    peakid = peakid if peakid is not None else config.peakid
    if peakid is None:
        raise ValueError(
            f"No peakid (the {CONFIG_KEY}: peakid: of the esper.yaml, or given)"
        )
    file = file if isinstance(file, TofFile) else TofFile(file)
    segments = file.resolve_segments(segments)
    calibration = resolve_calibration(file, segments, calibration, ionisation)
    path = peakid_file(peakid, run_start(file))
    windows = chromatogram_windows(read_peakid(path), config)
    masses = windows.drop_duplicates("name")
    low, high = masses["mz_low"].to_numpy(), masses["mz_high"].to_numpy()

    sums, tic, rts = [], [], []
    with file.open():
        scans = file.scan_range(*file.rt_range(None, rt_stop))
        for _, rt, data in file.iter_blocks(block, 0, None, segments, scans):
            sums.append(
                px.unit_mass_sums(data, mz_point_bounds(calibration, rt, low, high))
            )
            tic.append(data.sum(axis=1, dtype=float))
            rts.append(rt)
    rt = np.concatenate(rts) if rts else np.zeros(0)
    sums = np.concatenate(sums) if sums else np.zeros((0, len(masses)))
    tic = np.concatenate(tic) if tic else np.zeros(0)

    chromatograms = {TIC: pd.Series(tic, index=pd.Index(rt, name="rt"), name=TIC)}
    for k, name in enumerate(masses["name"]):
        keep = np.zeros(len(rt), dtype=bool)
        for w in windows[windows["name"] == name].itertuples():
            keep |= (rt >= w.rt_min) & (rt <= w.rt_max)
        # written even if empty (its windows after the end of the run): every peakid mass has its block
        chromatograms[name] = pd.Series(
            sums[keep, k], index=pd.Index(rt[keep], name="rt"), name=name
        )
    runtime = time.perf_counter() - t0
    logger.info(
        "%s: %d chromatograms (peakid %s, calibration %s) in %.1f s",
        file.path.name,
        len(chromatograms) - 1,
        path.name,
        calibration.source,
        runtime,
    )
    return GCWerksChromatograms(
        chromatograms=chromatograms,
        windows=windows,
        peakid=path,
        file=file,
        runtime=runtime,
    )


def gcwerks_chromatograms_to_file(
    file,
    config: GCWerksChromatogramsConfig | None = None,
    output_dir: str | PathLike | None = None,
    force: bool = False,
    **kwargs,
) -> Path | None:
    """:func:`gcwerks_chromatograms` written to ``<output_dir>/<run>`` (default ``config.output_dir``);
    None if the file exists (not ``force``)."""
    from twutils import TofFile

    config = config or GCWerksChromatogramsConfig()
    output_dir = output_dir if output_dir is not None else config.output_dir
    if output_dir is None:
        raise ValueError(
            f"No output directory (the {CONFIG_KEY}: output_dir: of the esper.yaml, or given)"
        )
    file = file if isinstance(file, TofFile) else TofFile(file)
    path = Path(output_dir) / file.stem
    if path.exists() and not force:
        return None
    result = gcwerks_chromatograms(file, config, **kwargs)
    result.write(path=path)
    logger.info("Written %s", path)
    return path


__all__ = [
    "CONFIG_KEY",
    "GCWERKS_CHROMATOGRAMS_VERSION",
    "FIXED_MZ_WINDOWS",
    "GCWerksChromatograms",
    "GCWerksChromatogramsConfig",
    "chromatogram_windows",
    "config_from",
    "gcwerks_chromatograms",
    "gcwerks_chromatograms_to_file",
    "mass_name",
    "merge_windows",
    "peakid_file",
    "read_config",
    "read_gcwerks_file",
    "run_start",
    "write_gcwerks_file",
]
