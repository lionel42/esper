"""Bring a data directory up to date with the h5 files of its runs: ``esper update``.

Run it as often as the runs come (each hour, each night, by hand): it does only what is missing.
The ``update:`` of the esper.yaml of the data directory (:class:`UpdateConfig`) says where the runs
are; each h5 file of ``h5_dirs`` started on or after ``since`` goes through the steps (:data:`STEPS`,
each after those of :data:`DEPENDS`):

1. ``check``: ``twutils.check``. The bad runs (:data:`BAD_STATUSES`: unreadable, short, filament off,
   no signal, switched off during the whole run) stop here; those whose filament failed or was
   switched off go on until then (``rt_stop``: the next steps leave out the scans after it). The
   flagged runs (:data:`FLAGGED_STATUSES`: low signal, almost nothing eluted) go on and are reported:
   ``update_run.qc_status`` is their flag.
2. ``calibrate``: ``esper calibrate`` -> ``<run>.alpinac/<run>.seg0_mc.json`` (options: ``calibrate:``).
   No fallback on the legacy calibration: if it fails, the next steps are not done.
3. ``chromatograms``: ``esper chromatograms``, with that calibration.
4. ``gcwerks``: ``esper gcwerks-chromatograms``, with that calibration (only with a
   ``gcwerks_chromatograms:`` giving ``peakid`` and ``output_dir``). It needs only the calibration:
   a run whose chromatograms failed still gets its GCwerks file.
5. ``upload``: ``esper upload`` of the ``<run>.alpinac`` folder (its peaks found, identified and fitted
   with the method of the data directory, which must have one).

Then ``esper process`` of the data directory: the runs whose processing failed or is outdated
(:mod:`esper.provenance`).

A step is done again when its inputs changed since (:func:`step_inputs`: its options, the version of
its code ``*_VERSION``, the ``rt_stop`` of the check), a step it depends on was done again (not the
check: the next steps use only its ``rt_stop``, in their inputs), or its output is missing. A run whose h5 file changed (time, size) starts again. A step that failed is not
tried again (it would fail the same way) unless its inputs changed, a step it depends on was done
again, or ``retry``; a bad run is not checked again unless the check changed, or ``retry``. Each step
is written in the ``update_run`` table before it starts: a step during which the update was killed
(e.g. out of memory) counts as failed, and the next update goes on with the other runs.

The runs that failed, are bad or stopped early, and those whose processing failed, are reported once
(each new error), by Mattermost if ``mattermost_webhook``; and an update that stopped on an error.

    update:
      h5_dirs: [/media/Shuttle/TOF-Data/2026]   # the *.h5 files in them (not in subdirectories)
      since: 2026-11-25                         # the runs started before are left out (date of their name)
      output_dir: /path/to/runs                 # the <run>.alpinac folders (default: next to the h5 files)
      min_age: 600                              # s: younger h5 files are left for the next time (being written)
      calibrate:                                # options of esper calibrate
        calibrants: config_calib.yml            #   (calibrants, initial, plots, masscal.CalibrationConfig fields)
      mattermost_webhook: https://...

The output directories (``output_dir``, that of ``gcwerks_chromatograms:``) must exist: if one is
missing (a share not mounted), the update stops rather than doing all the runs again.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from os import PathLike
from pathlib import Path

from esper import db

logger = logging.getLogger(__name__)

CONFIG_KEY = "update"
"""Section of the esper.yaml of a data directory."""

CHECK = "check"
CALIBRATE = "calibrate"
CHROMATOGRAMS = "chromatograms"
GCWERKS = "gcwerks"
UPLOAD = "upload"
STEPS = (CHECK, CALIBRATE, CHROMATOGRAMS, GCWERKS, UPLOAD)
"""The steps of a run, each after those it depends on."""
DEPENDS = {
    CHECK: (),
    CALIBRATE: (CHECK,),
    CHROMATOGRAMS: (CALIBRATE,),
    GCWERKS: (CALIBRATE,),
    UPLOAD: (CHROMATOGRAMS,),
}
"""The steps whose output each step uses: done (and not failed) before it, and when done again, it too."""

CHECK_VERSION = 2
"""Version of the quality check (``twutils.check``): bump it when a change of twutils changes its statuses.
2: ``low_signal`` (almost nothing eluted)."""
UPLOAD_VERSION = 1
"""Version of the upload of a run: bump it when a change of the upload needs the runs uploaded again."""

DONE = "done"
BAD = "bad"
FAILED = "failed"

BAD_STATUSES = frozenset({"unreadable", "short", "filament_off", "no_signal"})
"""``twutils.RunStatus`` of the runs left out (D5); ``filament_failed`` and ``switched_off``: until then
(``switched_off`` without ``rt_failure``, during the whole run: bad too)."""
STOPPED_STATUSES = frozenset({"filament_failed", "switched_off"})
"""``twutils.RunStatus`` of the runs processed until ``rt_failure``."""
FLAGGED_STATUSES = frozenset({"low_signal"})
"""``twutils.RunStatus`` of the runs processed, but reported: their data is suspect (almost nothing
eluted: the sample not injected?)."""

RUNNING = "running"
"""The error of a step while it runs: still there at the next update, the update was killed during it."""
KILLED = "the update stopped during this step (killed, out of memory?)"

LOCK_FILENAME = ".esper-update.lock"
# keys of calibrate: that are files (relative to the data directory)
_CALIBRATE_FILES = ("calibrants", "initial")
# the failures of esper.process.ProcessSummary
_PROCESS_FAILURES = {
    "processing_failed": "peaks",
    "fit_failed": "fit",
    "identify_failed": "identification",
    "index_failed": "retention indices",
}


class UpdateConfigError(ValueError):
    """The data directory is not set up for ``esper update`` (its esper.yaml)."""


class UpdateError(RuntimeError):
    """The update cannot go on (another one running, an output directory missing)."""


@dataclass(frozen=True)
class UpdateConfig:
    """``update:`` of the esper.yaml (see the module)."""

    h5_dirs: tuple[Path, ...] = ()
    since: datetime | None = None
    output_dir: Path | None = None
    min_age: float = 600.0
    calibrate: Mapping = field(default_factory=dict)
    mattermost_webhook: str | None = None


def _path(value, base_dir: Path | None) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() or base_dir is None else Path(base_dir) / path


def _is_file_option(key: str, value) -> bool:
    """A file option of ``calibrate:``: ``initial``, or ``calibrants`` given as a yaml file (not formulas)."""
    if key == "initial":
        return isinstance(value, str | PathLike)
    return (
        key == "calibrants"
        and isinstance(value, str | PathLike)
        and str(value).endswith((".yml", ".yaml"))
    )


def _calibrate_options(value, base_dir: Path | None, where: str) -> dict:
    from masscal import CalibrationConfig

    if not isinstance(value, Mapping):
        raise UpdateConfigError(f"{where}: expected 'option: value' entries")
    known = {f.name for f in dataclasses.fields(CalibrationConfig)} | {
        *_CALIBRATE_FILES,
        "plots",
    }
    unknown = sorted(set(value) - known)
    if unknown:
        raise UpdateConfigError(
            f"{where}: unknown {', '.join(unknown)} (expected {', '.join(sorted(known))})"
        )
    return {
        k: _path(v, base_dir) if _is_file_option(k, v) else v for k, v in value.items()
    }


def config_from(
    section: Mapping | None, base_dir: Path | None = None, where: str = CONFIG_KEY
) -> UpdateConfig:
    """The config of an ``update:`` section (relative paths: from ``base_dir``)."""
    if section is None:
        return UpdateConfig()
    if not isinstance(section, Mapping):
        raise UpdateConfigError(f"{where}: expected 'key: value' entries")
    known = {f.name for f in dataclasses.fields(UpdateConfig)}
    unknown = sorted(set(section) - known)
    if unknown:
        raise UpdateConfigError(
            f"{where}: unknown {', '.join(unknown)} (expected {', '.join(sorted(known))})"
        )
    values = {}
    for key, value in section.items():
        if value is None:
            continue
        if key == "h5_dirs":
            dirs = [value] if isinstance(value, str | PathLike) else value
            if not isinstance(dirs, list | tuple) or not dirs:
                raise UpdateConfigError(
                    f"{where}.{key}: expected a directory or a list of them"
                )
            values[key] = tuple(_path(d, base_dir) for d in dirs)
        elif key == "since":
            try:
                since = (
                    value
                    if isinstance(value, datetime)
                    else (
                        datetime.combine(value, datetime.min.time())
                        if isinstance(value, date)
                        else datetime.fromisoformat(str(value))
                    )
                )
            except ValueError:
                raise UpdateConfigError(
                    f"{where}.{key}: expected a date (2026-11-25), not {value!r}"
                ) from None
            values[key] = since.replace(tzinfo=None)
        elif key == "output_dir":
            values[key] = _path(value, base_dir)
        elif key == "min_age":
            try:
                values[key] = float(value)
            except (TypeError, ValueError):
                raise UpdateConfigError(
                    f"{where}.{key}: expected seconds, not {value!r}"
                ) from None
        elif key == "calibrate":
            values[key] = _calibrate_options(value, base_dir, f"{where}.{key}")
        elif key == "mattermost_webhook":
            values[key] = str(value)
    return UpdateConfig(**values)


def read_config(data_dir: str | PathLike) -> UpdateConfig:
    """The ``update:`` of the esper.yaml of a data directory (defaults without)."""
    data_dir = Path(data_dir)
    where = f"{data_dir / db.CONFIG_FILENAME}: {CONFIG_KEY}"
    try:
        return config_from(db.read_config(data_dir).get(CONFIG_KEY), data_dir, where)
    except UpdateConfigError:
        raise
    except ValueError as e:  # an invalid esper.yaml
        raise UpdateConfigError(str(e)) from e


# --- the runs ----------------------------------------------------------------------------------------


@dataclass
class UpdateRun:
    """A row of ``update_run``: what was done on a run."""

    name: str
    h5_file: str
    h5_mtime: float
    h5_size: int
    status: str
    """:data:`DONE`, :data:`BAD` (the check) or :data:`FAILED` (a step: ``failures``)."""
    steps: dict[str, str] = field(default_factory=dict)
    """{step: hash of the inputs it was last done (or tried, if it failed) with}."""
    failures: dict[str, str] = field(default_factory=dict)
    """{step: error} of the steps that failed (:data:`RUNNING`: while it runs)."""
    qc_status: str | None = None
    qc_message: str | None = None
    rt_stop_s: float | None = None
    process_error: str | None = None
    """The error of its ``esper process`` (reported when it changes)."""
    updated_at: str | None = None

    def is_bad(self) -> bool:
        """Its check found it bad: a bad status, or switched off during the whole run."""
        return self.qc_status in BAD_STATUSES or (
            self.qc_status in STOPPED_STATUSES and self.rt_stop_s is None
        )


_COLUMNS = [f.name for f in dataclasses.fields(UpdateRun)]
_JSON_COLUMNS = ("steps", "failures")


def read_runs(con) -> dict[str, UpdateRun]:
    """The rows of ``update_run``, by name."""
    rows = con.execute(f"SELECT {', '.join(_COLUMNS)} FROM update_run").fetchall()
    runs = {}
    for row in rows:
        values = dict(zip(_COLUMNS, row, strict=True))
        values |= {c: json.loads(values[c] or "{}") for c in _JSON_COLUMNS}
        runs[values["name"]] = UpdateRun(**values)
    return runs


def write_run(con, run: UpdateRun) -> None:
    run.updated_at = datetime.now(UTC).isoformat(timespec="seconds")
    values = dataclasses.asdict(run) | {
        c: json.dumps(getattr(run, c), sort_keys=True) for c in _JSON_COLUMNS
    }
    con.execute(
        f"INSERT OR REPLACE INTO update_run ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
        [values[c] for c in _COLUMNS],
    )
    con.commit()


def h5_files(config: UpdateConfig) -> list[Path]:
    """The h5 files of ``h5_dirs`` started on or after ``since`` (date of their name), by name."""
    from esper.sources import in_dates

    files = {}
    for directory in config.h5_dirs:
        if not directory.is_dir():
            logger.warning("%s: no such directory", directory)
            continue
        for path in directory.glob("*.h5"):
            if path.is_file() and in_dates(path.stem, config.since):
                files.setdefault(path.stem, path)
    return [files[name] for name in sorted(files)]


def alpinac_folder(h5: Path, config: UpdateConfig) -> Path:
    """``<run>.alpinac`` of an h5 file: in ``output_dir``, else next to it."""
    from esper.alpinac import ALPINAC_SUFFIX

    return (config.output_dir or h5.parent) / f"{h5.stem}{ALPINAC_SUFFIX}"


def _file_hash(path: Path) -> str | None:
    return (
        hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else None
    )


def step_inputs(
    config: UpdateConfig, gcwerks, rt_stop: float | None
) -> dict[str, dict]:
    """The inputs of each step (a change: the step is done again). ``gcwerks``: the
    :class:`esper.gcwerks_chromatograms.GCWerksChromatogramsConfig`, None: no ``gcwerks`` step."""
    from twutils.qc import QCConfig

    from esper.calibrate import CALIBRATE_VERSION
    from esper.chromatograms import CHROMATOGRAMS_VERSION
    from esper.gcwerks_chromatograms import GCWERKS_CHROMATOGRAMS_VERSION
    from esper.provenance import plain

    calibrate = {k: plain(v) for k, v in config.calibrate.items()}
    # the content of the files, not only their name
    calibrate |= {
        f"{k}_hash": _file_hash(v)
        for k, v in config.calibrate.items()
        if isinstance(v, Path)
    }
    inputs = {
        CHECK: {"version": CHECK_VERSION, "qc": plain(QCConfig())},
        CALIBRATE: {
            "version": CALIBRATE_VERSION,
            "options": calibrate,
            "rt_stop": rt_stop,
        },
        CHROMATOGRAMS: {"version": CHROMATOGRAMS_VERSION, "rt_stop": rt_stop},
        GCWERKS: {
            "version": GCWERKS_CHROMATOGRAMS_VERSION,
            "config": plain(gcwerks),
            "rt_stop": rt_stop,
        },
        UPLOAD: {"version": UPLOAD_VERSION},
    }
    if gcwerks is None:
        del inputs[GCWERKS]
    return inputs


# --- the update --------------------------------------------------------------------------------------


@dataclass
class UpdateSummary:
    done: list[str] = field(default_factory=list)
    """Runs with steps done now, and none failed."""
    up_to_date: list[str] = field(default_factory=list)
    bad: list[tuple[str, str]] = field(default_factory=list)
    """Runs found bad now: (name, QC summary)."""
    stopped: list[tuple[str, str]] = field(default_factory=list)
    """Runs done until their filament failed or was switched off: (name, QC summary)."""
    flagged: list[tuple[str, str]] = field(default_factory=list)
    """Runs found suspect now (:data:`FLAGGED_STATUSES`), processed all the same: (name, QC summary)."""
    failed: list[tuple[str, str, str]] = field(default_factory=list)
    """Steps that failed now (or during which an update was killed): (name, step, error)."""
    left_bad: list[str] = field(default_factory=list)
    """Bad before, not checked again."""
    left_failed: list[str] = field(default_factory=list)
    """With steps that failed before, not tried again."""
    too_recent: list[str] = field(default_factory=list)
    process: object | None = None
    """:class:`esper.process.ProcessSummary` of the processing of the data directory."""
    process_failed: list[tuple[str, str]] = field(default_factory=list)
    """Runs of the update whose processing failed now with another error than before: (name, error)."""
    error: str | None = None
    """The error the update stopped on."""

    @property
    def any_failed(self) -> bool:
        """Something new failed."""
        return bool(self.failed or self.process_failed or self.error)

    def message(self, data_dir: Path) -> str | None:
        """The report of what failed, is bad or stopped early now (None without any)."""
        lines = [f"- {n}: failed at {step}: {error}" for n, step, error in self.failed]
        lines += [f"- {n}: not processed, {qc}" for n, qc in self.bad]
        lines += [f"- {n}: processed until the failure, {qc}" for n, qc in self.stopped]
        lines += [f"- {n}: processed, but {qc}" for n, qc in self.flagged]
        lines += [
            f"- {n}: processing failed: {error}" for n, error in self.process_failed
        ]
        if self.error is not None:
            lines.append(f"- the update stopped: {self.error}")
        if not lines:
            return None
        return f"esper update {data_dir}:\n" + "\n".join(lines)


@contextlib.contextmanager
def _lock(data_dir: Path):
    """One update of a data directory at a time."""
    path = Path(data_dir) / LOCK_FILENAME
    with path.open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise UpdateError(
                f"{data_dir}: another esper update is running ({path})"
            ) from None
        yield


def _qc_text(status: str, message: str | None) -> str:
    return f"{status} ({message})" if message else status


class _Updater:
    """The steps of the runs of one update (see the module)."""

    def __init__(
        self,
        data_dir: Path,
        config: UpdateConfig,
        gcwerks,
        con,
        force: set[str],
        retry: bool,
        workers: int | None,
        report: Callable[[str], None],
    ):
        self.data_dir, self.config, self.gcwerks, self.con = (
            data_dir,
            config,
            gcwerks,
            con,
        )
        self.force, self.retry, self.workers, self.report = (
            force,
            retry,
            workers,
            report,
        )
        self.steps = [s for s in STEPS if s != GCWERKS or gcwerks is not None]

    # outputs of the steps
    def calibration_file(self, h5: Path) -> Path:
        return alpinac_folder(h5, self.config) / f"{h5.stem}.seg0_mc.json"

    def output_exists(self, step: str, h5: Path) -> bool:
        from esper.chromatograms import SUFFIX, part_path

        folder = alpinac_folder(h5, self.config)
        if step == CALIBRATE:
            return self.calibration_file(h5).is_file()
        if step == CHROMATOGRAMS:
            path = folder / f"{h5.stem}.{SUFFIX}"
            return path.is_file() and part_path(path, "raw").is_file()
        if step == GCWERKS:
            return (self.gcwerks.output_dir / h5.stem).is_file()
        if step == UPLOAD:
            return (
                self.con.execute(
                    "SELECT 1 FROM measurement WHERE name = ?", (h5.stem,)
                ).fetchone()
                is not None
            )
        return True

    def run_step(self, step: str, h5: Path, record: UpdateRun) -> None:
        rt_stop = record.rt_stop_s
        if step == CHECK:
            import twutils

            qc = twutils.check(h5)
            record.qc_status, record.qc_message = qc.status.value, qc.message or None
            record.rt_stop_s = (
                qc.rt_failure if qc.status.value in STOPPED_STATUSES else None
            )
            if qc.status.value == "filament_unstable":
                logger.warning("%s: %s", h5.stem, qc)
        elif step == CALIBRATE:
            from esper.calibrate import calibrate_to_file

            options = dict(self.config.calibrate)
            plots = bool(options.pop("plots", False))
            calibrate_to_file(
                h5,
                output=self.calibration_file(h5),
                plots=plots,
                rt_stop=rt_stop,
                **options,
            )
        elif step == CHROMATOGRAMS:
            from esper.chromatograms import chromatograms_to_file

            chromatograms_to_file(
                h5,
                output_dir=alpinac_folder(h5, self.config),
                calibration=self.calibration_file(h5),
                rt_stop=rt_stop,
            )
        elif step == GCWERKS:
            from esper.gcwerks_chromatograms import gcwerks_chromatograms_to_file

            gcwerks_chromatograms_to_file(
                h5,
                self.gcwerks,
                force=True,
                calibration=self.calibration_file(h5),
                rt_stop=rt_stop,
            )
        elif step == UPLOAD:
            from esper.sources import TOFWERK
            from esper.upload import upload

            # force: imported again even if the folder is unchanged (the step is done again: --force, a new
            # UPLOAD_VERSION). Its processing failures are left to esper process, which tries them again.
            summary = upload(
                alpinac_folder(h5, self.config),
                self.data_dir,
                force=True,
                workers=self.workers,
                instrument=TOFWERK,
            )
            errors = [e for _, e in summary.failed]
            if summary.skipped_incomplete:
                errors.append("incomplete .alpinac folder")
            if errors:
                raise RuntimeError("; ".join(errors))

    def update(
        self, h5: Path, record: UpdateRun | None, summary: UpdateSummary
    ) -> None:
        name = h5.stem
        stat = h5.stat()
        if time.time() - stat.st_mtime < self.config.min_age:
            summary.too_recent.append(name)
            return
        if record is None or (record.h5_mtime, record.h5_size) != (
            stat.st_mtime,
            stat.st_size,
        ):
            record = UpdateRun(
                name=name,
                h5_file=str(h5),
                h5_mtime=stat.st_mtime,
                h5_size=stat.st_size,
                status=DONE,
            )
        record.h5_file = str(h5)
        failed_now, left = False, False
        # a step during which an update was killed: failed (reported once)
        for step, error in record.failures.items():
            if error == RUNNING:
                record.failures[step] = KILLED
                summary.failed.append((name, step, KILLED))
                self.report(f"{name}: {step} FAILED: {KILLED}")
                write_run(self.con, record)
                failed_now = True
        hashes = self._hashes(record.rt_stop_s)
        bad = record.status == BAD
        if bad and not self.retry and record.steps.get(CHECK) == hashes[CHECK]:
            summary.left_bad.append(name)
            return
        ok, redone = set(), set()
        for step in self.steps:
            depends = [d for d in DEPENDS[step] if d in self.steps]
            if not all(d in ok for d in depends):
                continue  # a step it depends on failed
            # the check done again: the next steps only if its rt_stop changed (in their hashes)
            changed = record.steps.get(step) != hashes[step] or any(
                d in redone and d != CHECK for d in depends
            )
            if step in record.failures:
                if not (self.retry or changed):
                    left = True
                    continue
            elif not (
                changed
                or step in self.force
                or (step == CHECK and bad)
                or not self.output_exists(step, h5)
            ):
                ok.add(step)
                continue
            if not self._run(step, h5, record, hashes[step], summary):
                failed_now = True
                continue
            ok.add(step)
            redone.add(step)
            if step == CHECK:
                qc = _qc_text(record.qc_status, record.qc_message)
                if record.is_bad():
                    record.status = BAD
                    write_run(self.con, record)
                    summary.bad.append((name, qc))
                    return
                if record.qc_status in STOPPED_STATUSES:
                    summary.stopped.append((name, qc))
                if record.qc_status in FLAGGED_STATUSES:
                    summary.flagged.append((name, qc))
                hashes = self._hashes(record.rt_stop_s)  # the next steps until rt_stop
        record.status = FAILED if record.failures else DONE
        if redone:
            write_run(self.con, record)
        if left and not failed_now:
            summary.left_failed.append(name)
        if redone and not failed_now and not left:
            summary.done.append(name)
        elif not redone and not record.failures:
            summary.up_to_date.append(name)

    def _run(
        self,
        step: str,
        h5: Path,
        record: UpdateRun,
        inputs_hash: str,
        summary: UpdateSummary,
    ) -> bool:
        """Do a step, written before as running (see :data:`RUNNING`); False if it failed."""
        name = h5.stem
        previous_failure = record.failures.get(step)
        record.steps[step], record.failures[step], record.status = (
            inputs_hash,
            RUNNING,
            FAILED,
        )
        write_run(self.con, record)
        t0 = time.perf_counter()
        try:
            self.run_step(step, h5, record)
        except Exception as e:  # noqa: BLE001 - one run must not stop the others
            logger.exception("%s: %s failed", name, step)
            record.failures[step] = repr(e)[:2000]
            record.status = FAILED
            write_run(self.con, record)
            summary.failed.append((name, step, repr(e)))
            self.report(f"{name}: {step} FAILED: {e!r}")
            return False
        except (
            BaseException
        ):  # interrupted (Ctrl-C): not failed, done again the next time
            del record.steps[step]
            if previous_failure is None:
                del record.failures[step]
            else:
                record.failures[step] = previous_failure
            record.status = FAILED if record.failures else DONE
            write_run(self.con, record)
            raise
        del record.failures[step]
        self.report(f"{name}: {step} ({time.perf_counter() - t0:.0f} s)")
        return True

    def _hashes(self, rt_stop: float | None) -> dict[str, str]:
        from esper.provenance import input_hash

        return {
            step: input_hash(inputs)
            for step, inputs in step_inputs(self.config, self.gcwerks, rt_stop).items()
        }


def _check_data_dir(data_dir: Path, config: UpdateConfig):
    """The config of the GCwerks files (None: no ``gcwerks`` step); raises if the data directory
    cannot be updated (:class:`UpdateConfigError`, :class:`UpdateError`)."""
    from esper.gcwerks_chromatograms import read_config as read_gcwerks_config
    from esper.processing import METHODS
    from esper.processing.config import read_processing_config
    from esper.sources import TOFWERK, declared_instrument

    try:
        instrument = declared_instrument(data_dir)
        method = read_processing_config(data_dir).method
        gcwerks = read_gcwerks_config(data_dir)
    except ValueError as e:  # the esper.yaml
        raise UpdateConfigError(str(e)) from e
    if instrument not in (None, TOFWERK):
        raise UpdateConfigError(
            f"{data_dir} has the runs of {instrument}, esper update makes runs of {TOFWERK}"
        )
    if (
        method is None
    ):  # the peaks of the runs are found by esper (no alpinac extraction)
        raise UpdateConfigError(
            f"{data_dir / db.CONFIG_FILENAME}: no processing: method: ({' or '.join(METHODS)})"
        )
    if gcwerks.peakid is None or gcwerks.output_dir is None:
        gcwerks = None  # no GCwerks files
    # not there (a share not mounted): all the outputs would be missing, all the runs done again
    for directory in (config.output_dir, gcwerks and gcwerks.output_dir):
        if directory is not None and not directory.is_dir():
            raise UpdateError(
                f"output directory {directory} missing (not mounted?); create it for a new one"
            )
    return gcwerks


def _process_failures(con, process_summary, summary: UpdateSummary) -> None:
    """The processing errors of the runs of the update, in ``update_run``; the new ones in ``summary``."""
    errors: dict[str, list[str]] = {}
    for kind, label in _PROCESS_FAILURES.items():
        for name, error in getattr(process_summary, kind):
            errors.setdefault(name, []).append(f"{label}: {error}")
    for name, record in read_runs(con).items():
        error = "; ".join(errors.get(name, ())) or None
        if error != record.process_error:
            if error is not None:
                summary.process_failed.append((name, error))
            record.process_error = error
            write_run(con, record)


def update(
    data_dir: str | PathLike,
    force: Iterable[str] = (),
    retry: bool = False,
    runs: Iterable[str] | None = None,
    process: bool = True,
    workers: int | None = None,
    report: Callable[[str], None] = logger.info,
) -> UpdateSummary:
    """Bring a data directory up to date with the h5 files of its runs (see the module).

    :param force: steps done again on all the runs (and the steps that depend on them); not on the bad
        runs, nor the steps that failed (``retry``).
    :param retry: the steps that failed and the bad runs are tried again.
    :param runs: only these runs (names); default all those of ``h5_dirs`` since ``since``.
    :param process: ``esper process`` of the data directory after the runs.
    :param workers: processes of the fit (None: the number of CPUs).
    :param report: the progress, one line each.
    :raises UpdateConfigError: without ``update: h5_dirs:`` or a processing method, a step unknown, ...
    :raises UpdateError: another update running, an output directory missing.
    """
    from esper.process import process as process_runs

    data_dir = Path(data_dir)
    config = read_config(data_dir)
    if not config.h5_dirs:
        raise UpdateConfigError(
            f"{data_dir / db.CONFIG_FILENAME}: no {CONFIG_KEY}: h5_dirs:"
        )
    force = set(force)
    if force - set(STEPS):
        raise UpdateConfigError(
            f"unknown steps {', '.join(sorted(force - set(STEPS)))} (expected {', '.join(STEPS)})"
        )
    summary = UpdateSummary()
    with _lock(data_dir):  # not reported: the update running reports
        try:
            gcwerks = _check_data_dir(data_dir, config)
            con = db.connect(data_dir, create=True)
            try:
                updater = _Updater(
                    data_dir, config, gcwerks, con, force, retry, workers, report
                )
                records = read_runs(con)
                files = h5_files(config)
                if runs is not None:
                    wanted = set(runs)
                    files = [f for f in files if f.stem in wanted]
                for h5 in files:
                    updater.update(h5, records.get(h5.stem), summary)
            finally:
                con.close()
            if process:
                summary.process = process_runs(data_dir, report=report, workers=workers)
                con = db.connect(data_dir)
                try:
                    _process_failures(con, summary.process, summary)
                finally:
                    con.close()
        except Exception as e:
            summary.error = str(e) or repr(e)
            raise
        finally:  # also what failed before an error
            text = summary.message(data_dir) if config.mattermost_webhook else None
            if text:
                post_mattermost(config.mattermost_webhook, text)
    return summary


def post_mattermost(webhook: str, text: str) -> bool:
    """Post ``text`` to a Mattermost incoming webhook; False (logged) if it failed."""
    import urllib.request

    request = urllib.request.Request(
        webhook,
        data=json.dumps({"text": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
        return True
    except Exception as e:  # noqa: BLE001 - the report must not fail the update
        logger.error("Mattermost message not sent: %r", e)
        return False


__all__ = [
    "BAD_STATUSES",
    "CONFIG_KEY",
    "DEPENDS",
    "STEPS",
    "UpdateConfig",
    "UpdateConfigError",
    "UpdateError",
    "UpdateRun",
    "UpdateSummary",
    "alpinac_folder",
    "config_from",
    "h5_files",
    "post_mattermost",
    "read_config",
    "read_runs",
    "step_inputs",
    "update",
]
