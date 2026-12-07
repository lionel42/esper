"""esper update: the steps of each run, done again only when needed (the steps themselves faked)."""

from __future__ import annotations

import os
from datetime import datetime

import pytest

import esper.update as up
from esper import db
from esper.cli.main import main
from esper.process import ProcessSummary

GOOD, FAILED_FILAMENT, OFF, BROKEN = (
    "261101.0100.air.1",
    "261101.0300.air.1",
    "261101.0500.air.1",
    "261101.0700.air.1",
)
QC = {
    GOOD: ("ok", None),
    FAILED_FILAMENT: ("filament_failed", 196.6),
    OFF: ("filament_off", None),
    BROKEN: ("ok", None),
}
ALL_STEPS = list(up.STEPS)
NO_GCWERKS = [s for s in up.STEPS if s != up.GCWERKS]


class Fake:
    """The steps: record the calls and make the outputs; those of ``fail`` raise (BROKEN at calibrate)."""

    def __init__(self):
        self.calls: list[tuple[str, str, float | None]] = []
        self.outputs: set[tuple[str, str]] = set()
        self.fail: dict[tuple[str, str], BaseException] = {
            (BROKEN, up.CALIBRATE): ValueError("no calibrant")
        }
        self.during = None  # called during each step: (updater, step, h5)

    def run_step(self, updater, step, h5, record):
        self.calls.append((h5.stem, step, record.rt_stop_s))
        if step == up.CHECK:
            status, rt_failure = QC[h5.stem]
            record.qc_status, record.qc_message = status, "lost" if rt_failure else None
            record.rt_stop_s = rt_failure
        if self.during is not None:
            self.during(updater, step, h5)
        if (h5.stem, step) in self.fail:
            raise self.fail[h5.stem, step]
        self.outputs.add((h5.stem, step))

    def output_exists(self, updater, step, h5):
        return step == up.CHECK or (h5.stem, step) in self.outputs

    def steps(self, name=None):
        calls = [(n, s) for n, s, _ in self.calls if name is None or n == name]
        self.calls.clear()
        return calls


@pytest.fixture
def fake(monkeypatch):
    fake = Fake()
    monkeypatch.setattr(
        up._Updater, "run_step", lambda self, *a: fake.run_step(self, *a)
    )
    monkeypatch.setattr(
        up._Updater, "output_exists", lambda self, *a: fake.output_exists(self, *a)
    )
    return fake


@pytest.fixture
def data_dir(tmp_path):
    h5 = tmp_path / "h5"
    h5.mkdir()
    for name in (*QC, "251231.2300.air.1"):  # the last one before since
        (h5 / f"{name}.h5").write_bytes(b"x")
    old = datetime(2026, 11, 1).timestamp()
    for path in h5.iterdir():
        os.utime(path, (old, old))
    data = tmp_path / "data"
    data.mkdir()
    (data / "esper.yaml").write_text(
        f"processing:\n  method: suspect\nupdate:\n  h5_dirs: [{h5}]\n  since: 2026-01-01\n"
    )
    return data


def run(data_dir, **kwargs):
    return up.update(data_dir, process=False, report=lambda line: None, **kwargs)


def test_first_update(data_dir, fake):
    summary = run(data_dir)
    assert summary.done == [GOOD, FAILED_FILAMENT]
    assert summary.bad == [(OFF, "filament_off")]
    assert summary.stopped == [(FAILED_FILAMENT, "filament_failed (lost)")]
    assert summary.failed == [(BROKEN, up.CALIBRATE, "ValueError('no calibrant')")]
    assert [
        s for n, s, _ in fake.calls if n == GOOD
    ] == NO_GCWERKS  # no gcwerks_chromatograms: section
    # the steps after the check until the failure of the filament
    assert {
        rt for n, s, rt in fake.calls if n == FAILED_FILAMENT and s != up.CHECK
    } == {196.6}
    assert fake.steps(OFF) == [(OFF, up.CHECK)]
    con = db.connect(data_dir)
    runs = up.read_runs(con)
    con.close()
    assert runs[OFF].status == up.BAD and runs[OFF].qc_status == "filament_off"
    assert runs[BROKEN].status == up.FAILED and list(runs[BROKEN].failures) == [
        up.CALIBRATE
    ]
    assert "no calibrant" in runs[BROKEN].failures[up.CALIBRATE]
    assert runs[FAILED_FILAMENT].rt_stop_s == 196.6 and set(runs[GOOD].steps) == set(
        NO_GCWERKS
    )
    text = summary.message(data_dir)
    assert (
        f"{BROKEN}: failed at calibrate" in text
        and f"{OFF}: not processed, filament_off" in text
    )
    assert f"{FAILED_FILAMENT}: processed until the failure" in text


def test_nothing_again(data_dir, fake):
    run(data_dir)
    fake.steps()
    summary = run(data_dir)
    assert fake.steps() == []
    assert summary.up_to_date == [GOOD, FAILED_FILAMENT]
    assert summary.left_bad == [OFF] and summary.left_failed == [BROKEN]
    assert summary.message(data_dir) is None


def test_retry(data_dir, fake):
    run(data_dir)
    fake.steps()
    fake.fail.clear()
    summary = run(data_dir, retry=True)
    calls = fake.steps()
    assert [s for n, s in calls if n == BROKEN] == NO_GCWERKS[
        1:
    ]  # from the step that failed
    assert [s for n, s in calls if n == OFF] == [up.CHECK]
    assert BROKEN in summary.done and summary.bad == [(OFF, "filament_off")]


def test_changed_file_starts_again(data_dir, fake):
    run(data_dir)
    fake.steps()
    (data_dir.parent / "h5" / f"{BROKEN}.h5").write_bytes(b"xx")
    old = datetime(2026, 11, 1).timestamp()
    os.utime(data_dir.parent / "h5" / f"{BROKEN}.h5", (old, old))
    run(data_dir)
    assert fake.steps() == [(BROKEN, up.CHECK), (BROKEN, up.CALIBRATE)]


def test_changed_inputs_and_missing_outputs(data_dir, fake, monkeypatch):
    run(data_dir)
    fake.steps()
    # an option of a step: that step and the next ones on the runs done, and the run that failed at it
    # (its inputs changed: tried again); not the bad one (its check is the same)
    yaml = data_dir / "esper.yaml"
    yaml.write_text(yaml.read_text() + "  calibrate:\n    averaging: 60\n")
    run(data_dir)
    assert fake.steps() == [
        (n, s) for n in (GOOD, FAILED_FILAMENT) for s in NO_GCWERKS[1:]
    ] + [(BROKEN, up.CALIBRATE)]
    # the version of the code of a step
    monkeypatch.setattr(up, "UPLOAD_VERSION", 2)
    run(data_dir)
    assert fake.steps() == [(GOOD, up.UPLOAD), (FAILED_FILAMENT, up.UPLOAD)]
    # an output missing
    fake.outputs.discard((GOOD, up.CHROMATOGRAMS))
    run(data_dir)
    assert fake.steps() == [(GOOD, up.CHROMATOGRAMS), (GOOD, up.UPLOAD)]


def test_gcwerks_step_added(data_dir, fake):
    run(data_dir)
    fake.steps()
    yaml = data_dir / "esper.yaml"
    yaml.write_text(
        yaml.read_text()
        + f"gcwerks_chromatograms:\n  peakid: /p\n  output_dir: {data_dir}\n"
    )
    run(data_dir)
    assert fake.steps() == [
        (GOOD, up.GCWERKS),
        (FAILED_FILAMENT, up.GCWERKS),
    ]  # upload does not use them


def test_force_runs(data_dir, fake):
    run(data_dir)
    fake.steps()
    run(data_dir, force=[up.CHROMATOGRAMS])  # not BROKEN: its calibration failed
    assert fake.steps() == [
        (n, s) for n in (GOOD, FAILED_FILAMENT) for s in (up.CHROMATOGRAMS, up.UPLOAD)
    ]
    run(data_dir, force=[up.UPLOAD], runs=[GOOD])
    assert fake.steps() == [(GOOD, up.UPLOAD)]


def test_too_recent(data_dir, fake):
    os.utime(data_dir.parent / "h5" / f"{GOOD}.h5")  # now
    summary = run(data_dir)
    assert summary.too_recent == [GOOD] and fake.steps(GOOD) == []


def test_mattermost(data_dir, fake, monkeypatch):
    sent = []
    monkeypatch.setattr(
        up, "post_mattermost", lambda url, text: sent.append((url, text))
    )
    yaml = data_dir / "esper.yaml"
    yaml.write_text(
        yaml.read_text() + "  mattermost_webhook: https://example.org/hooks/x\n"
    )
    run(data_dir)
    assert (
        len(sent) == 1
        and sent[0][0] == "https://example.org/hooks/x"
        and BROKEN in sent[0][1]
    )
    run(data_dir)  # nothing new to report
    assert len(sent) == 1


def test_lock(data_dir, fake):
    with up._lock(data_dir), pytest.raises(RuntimeError, match="another esper update"):
        run(data_dir)


def test_config(tmp_path):
    config = up.config_from(
        {
            "h5_dirs": "h5",
            "since": "2026-11-25",
            "output_dir": "/out",
            "min_age": 60,
            "calibrate": {"calibrants": "cal.yml", "mode": "sqrt"},
        },
        tmp_path,
    )
    assert config.h5_dirs == (tmp_path / "h5",) and config.since == datetime(
        2026, 11, 25
    )
    assert (
        config.calibrate == {"calibrants": tmp_path / "cal.yml", "mode": "sqrt"}
        and config.min_age == 60
    )
    with pytest.raises(up.UpdateConfigError, match="unknown"):
        up.config_from({"h5_dir": "x"})
    with pytest.raises(up.UpdateConfigError, match="calibrate: unknown"):
        up.config_from({"calibrate": {"averagin": 60}})
    # the content of a calibrants file is an input of calibrate
    (tmp_path / "cal.yml").write_text("a")
    before = up.step_inputs(config, None, None)[up.CALIBRATE]
    (tmp_path / "cal.yml").write_text("b")
    assert up.step_inputs(config, None, None)[up.CALIBRATE] != before


def test_cli(data_dir, fake, capsys):
    assert main(["update", str(data_dir), "--no-process"]) == 1  # a run failed
    out = capsys.readouterr()
    assert "Runs: 2 updated, 0 up to date, 1 bad, 0 flagged, 1 failed" in out.out
    assert f"FAILED {BROKEN} at calibrate" in out.err
    assert main(["update", str(data_dir), "--no-process"]) == 0  # nothing new
    assert "left out: 1 bad, 1 failed before (--retry)" in capsys.readouterr().out
    (data_dir / "esper.yaml").write_text("instrument: tofwerk\n")
    assert main(["update", str(data_dir)]) == 2  # no update: section


def add_gcwerks(data_dir):
    yaml = data_dir / "esper.yaml"
    yaml.write_text(
        yaml.read_text()
        + f"gcwerks_chromatograms:\n  peakid: /p\n  output_dir: {data_dir}\n"
    )


def test_gcwerks_independent_of_chromatograms(data_dir, fake):
    add_gcwerks(data_dir)
    fake.fail[GOOD, up.CHROMATOGRAMS] = ValueError("no spectra")
    summary = run(data_dir, runs=[GOOD])
    # the GCwerks file made all the same, the upload not (it needs the chromatograms)
    assert fake.steps() == [
        (GOOD, s) for s in (up.CHECK, up.CALIBRATE, up.CHROMATOGRAMS, up.GCWERKS)
    ]
    assert summary.failed == [(GOOD, up.CHROMATOGRAMS, "ValueError('no spectra')")]
    summary = run(data_dir, runs=[GOOD])
    assert fake.steps() == [] and summary.left_failed == [GOOD]


def test_failed_step_tried_again_when_a_step_before_changes(data_dir, fake):
    fake.fail[GOOD, up.CHROMATOGRAMS] = ValueError("no spectra")
    run(data_dir, runs=[GOOD])
    fake.steps()
    # an option of calibrate: the calibration made again, then the chromatograms that failed with the old one
    yaml = data_dir / "esper.yaml"
    yaml.write_text(yaml.read_text() + "  calibrate:\n    averaging: 60\n")
    run(data_dir, runs=[GOOD])
    assert fake.steps() == [(GOOD, up.CALIBRATE), (GOOD, up.CHROMATOGRAMS)]


def test_killed_during_a_step(data_dir, fake):
    during = {}

    def snapshot(updater, step, h5):  # what is in the database while the step runs
        if (h5.stem, step) == (GOOD, up.CALIBRATE):
            during["record"] = up.read_runs(updater.con)[GOOD]

    fake.during = snapshot
    run(data_dir)
    record = during["record"]
    assert record.failures == {up.CALIBRATE: up.RUNNING} and record.status == up.FAILED
    # killed there (out of memory): the database as it was then
    con = db.connect(data_dir)
    up.write_run(con, record)
    con.close()
    fake.during = None
    fake.steps()
    summary = run(data_dir)
    assert (
        summary.failed == [(GOOD, up.CALIBRATE, up.KILLED)] and fake.steps(GOOD) == []
    )
    summary = run(data_dir)  # reported once, then left
    assert summary.failed == [] and GOOD in summary.left_failed


def test_interrupted(data_dir, fake):
    fake.fail[GOOD, up.CALIBRATE] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run(data_dir, runs=[GOOD])
    con = db.connect(data_dir)
    record = up.read_runs(con)[GOOD]
    con.close()
    assert (
        record.status == up.DONE
        and record.failures == {}
        and up.CALIBRATE not in record.steps
    )
    del fake.fail[GOOD, up.CALIBRATE]
    fake.steps()
    summary = run(data_dir, runs=[GOOD])  # not failed: done the next time
    assert fake.steps() == [
        (GOOD, s) for s in (up.CALIBRATE, up.CHROMATOGRAMS, up.UPLOAD)
    ]
    assert summary.done == [GOOD]


def test_switched_off_during_the_whole_run(data_dir, fake, monkeypatch):
    monkeypatch.setitem(QC, GOOD, ("switched_off", None))
    summary = run(data_dir, runs=[GOOD])
    assert summary.bad == [(GOOD, "switched_off")] and fake.steps() == [
        (GOOD, up.CHECK)
    ]


def test_low_signal_processed_and_flagged(data_dir, fake, monkeypatch):
    # trap 2 not heated (2026-12-04): nothing eluted, the run processed all the same, reported
    monkeypatch.setitem(QC, GOOD, ("low_signal", None))
    summary = run(data_dir, runs=[GOOD])
    assert fake.steps() == [(GOOD, s) for s in NO_GCWERKS]
    assert summary.flagged == [(GOOD, "low_signal")] and summary.done == [GOOD]
    assert f"{GOOD}: processed, but low_signal" in summary.message(data_dir)
    con = db.connect(data_dir)
    record = up.read_runs(con)[GOOD]
    con.close()
    assert record.status == up.DONE and record.qc_status == "low_signal"
    summary = run(data_dir, runs=[GOOD])  # reported once
    assert fake.steps() == [] and summary.flagged == []


def test_new_check_does_not_redo_the_next_steps(data_dir, fake, monkeypatch):
    run(data_dir, runs=[GOOD, FAILED_FILAMENT])
    fake.steps()
    # a new version of the check (twutils): only the check, the next steps if its rt_stop changed
    monkeypatch.setattr(up, "CHECK_VERSION", up.CHECK_VERSION + 1)
    monkeypatch.setitem(QC, FAILED_FILAMENT, ("filament_failed", 150.0))
    run(data_dir, runs=[GOOD, FAILED_FILAMENT])
    assert fake.steps() == [(GOOD, up.CHECK)] + [
        (FAILED_FILAMENT, s) for s in NO_GCWERKS
    ]


def test_process_failures_reported_once(data_dir, fake, monkeypatch):
    import esper.process

    results = [ProcessSummary(processing_failed=[(GOOD, "boom")])]
    monkeypatch.setattr(esper.process, "process", lambda *a, **k: results[0])

    def update():
        return up.update(data_dir, report=lambda line: None)

    summary = update()
    assert summary.process_failed == [
        (GOOD, "peaks: boom")
    ] and "processing failed: peaks: boom" in summary.message(data_dir)
    assert update().process_failed == []  # the same error
    results[0] = ProcessSummary()
    assert update().process_failed == []
    results[0] = ProcessSummary(processing_failed=[(GOOD, "boom")])
    assert update().process_failed == [
        (GOOD, "peaks: boom")
    ]  # failed again after it worked
    results[0] = ProcessSummary(
        fit_failed=[("old.run", "x")]
    )  # not a run of the update
    assert update().process_failed == []


def test_stopped_on_an_error_reported(data_dir, fake, monkeypatch):
    sent = []
    monkeypatch.setattr(up, "post_mattermost", lambda url, text: sent.append(text))
    yaml = data_dir / "esper.yaml"
    yaml.write_text(
        yaml.read_text() + "  mattermost_webhook: https://example.org/hooks/x\n"
        f"  output_dir: {data_dir / 'not_mounted'}\n"
    )
    with pytest.raises(up.UpdateError, match="not mounted"):
        run(data_dir)
    assert (
        fake.calls == []
        and len(sent) == 1
        and "the update stopped: output directory" in sent[0]
    )
    # another update running: not reported (that one reports)
    with (
        up._lock(data_dir),
        pytest.raises(up.UpdateError, match="another esper update"),
    ):
        run(data_dir)
    assert len(sent) == 1


def test_data_dir_without_method(data_dir, fake):
    (data_dir / "esper.yaml").write_text(
        (data_dir / "esper.yaml").read_text().replace("method: suspect", "{}")
    )
    with pytest.raises(up.UpdateConfigError, match="no processing: method:"):
        run(data_dir)


def test_steps(data_dir, monkeypatch):
    """The steps as they call esper (not faked): their arguments."""
    import twutils

    import esper.calibrate
    import esper.chromatograms
    import esper.gcwerks_chromatograms
    import esper.upload
    from esper.upload import UploadSummary

    calls = {}

    def record(step, result=None):
        def call(*args, **kwargs):
            calls[step] = (args, kwargs)
            return result

        return call

    class QCResult:
        status = type("Status", (), {"value": "filament_failed"})()
        message, rt_failure = "lost", 196.6

    add_gcwerks(data_dir)
    monkeypatch.setattr(twutils, "check", record(up.CHECK, QCResult()))
    monkeypatch.setattr(esper.calibrate, "calibrate_to_file", record(up.CALIBRATE))
    monkeypatch.setattr(
        esper.chromatograms, "chromatograms_to_file", record(up.CHROMATOGRAMS)
    )
    monkeypatch.setattr(
        esper.gcwerks_chromatograms, "gcwerks_chromatograms_to_file", record(up.GCWERKS)
    )
    # a processing failure of the upload is left to esper process: not a failure of the upload
    monkeypatch.setattr(
        esper.upload,
        "upload",
        record(up.UPLOAD, UploadSummary(processing_failed=[(GOOD, "x")])),
    )
    summary = run(data_dir, runs=[GOOD])
    assert (
        summary.failed == []
        and summary.done == [GOOD]
        and list(calls) == list(up.STEPS)
    )
    h5 = data_dir.parent / "h5" / f"{GOOD}.h5"
    folder = h5.parent / f"{GOOD}.alpinac"
    calibration = folder / f"{GOOD}.seg0_mc.json"
    assert calls[up.CALIBRATE] == (
        (h5,),
        {"output": calibration, "plots": False, "rt_stop": 196.6},
    )
    assert calls[up.CHROMATOGRAMS] == (
        (h5,),
        {"output_dir": folder, "calibration": calibration, "rt_stop": 196.6},
    )
    args, kwargs = calls[up.GCWERKS]
    assert args[0] == h5 and args[1].output_dir == data_dir
    assert kwargs == {"force": True, "calibration": calibration, "rt_stop": 196.6}
    assert calls[up.UPLOAD] == (
        (folder, data_dir),
        {"force": True, "workers": None, "instrument": "tofwerk"},
    )
    # an import failure is
    monkeypatch.setattr(
        esper.upload,
        "upload",
        record(up.UPLOAD, UploadSummary(failed=[(GOOD, "bad folder")])),
    )
    summary = run(data_dir, runs=[GOOD], force=[up.UPLOAD])
    assert summary.failed == [(GOOD, up.UPLOAD, "RuntimeError('bad folder')")]
