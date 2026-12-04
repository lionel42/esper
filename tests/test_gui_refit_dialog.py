"""The refit dialog: which override it edits, and the run it previews."""

from __future__ import annotations

import os
from contextlib import contextmanager

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("pyqtgraph")

from test_fitting import T0, _measurement  # noqa: E402  (the synthetic run)

from esper import db  # noqa: E402
from esper.fit_overrides import FitOverride, save_fit_override  # noqa: E402
from esper.gui.data import EsperData  # noqa: E402
from esper.gui.refit_dialog import RefitDialog  # noqa: E402

TARGET = "E-target"
FIRST, SECOND = "2026-01-01T00:00:00", "2026-02-01T00:00:00"


@contextmanager
def db_connection(data):
    """A connection that writes to the data directory (the GUI's is read-only)."""
    con = db.connect(data.data_dir)
    try:
        with con:
            yield con
    finally:
        con.close()


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def data(tmp_path):
    """Two air runs, 'm' (1) then 'm2' (2), and a target expected in both; override
    #a applies to the first only, #b (older) to the second only."""
    con = _measurement(tmp_path)
    con.execute(
        "UPDATE measurement SET name = 'm', acq_datetime = ?, sample_type = 'air'",
        (FIRST,),
    )
    con.execute(
        "INSERT INTO measurement (measurement_id, name, acq_datetime, sample_type,"
        " chromatogram_file, source_dir, source_mtime, source_size, imported_at)"
        " VALUES (2, 'm2', ?, 'air', 'chromatograms/m.parquet', '', 0, 0, '')",
        (SECOND,),
    )
    con.execute(
        "INSERT INTO target (name, rt_ref_s) VALUES (?, ?)", (TARGET, T0 + 140.0)
    )
    con.commit()
    older = save_fit_override(con, FitOverride(TARGET, 31, -5, 5, valid_from=SECOND))
    edited = save_fit_override(con, FitOverride(TARGET, 31, -10, 10, valid_to=FIRST))
    con.close()
    data = EsperData(tmp_path)
    data.ids = {"older": older, "edited": edited}
    yield data
    data.close()


def test_override_edited_does_not_follow_the_preview_run(app, data):
    """The override saved or deleted is the one of the run opened: previewing another
    run (where another override applies, or none) does not change it."""
    dialog = RefitDialog(data, 1, mass=31, target=TARGET)
    assert dialog._existing(31).fit_override_id == data.ids["edited"]
    dialog._set_run(2)  # #b applies to it, #a not
    assert dialog.measurement_id == 2
    assert dialog._existing(31).fit_override_id == data.ids["edited"]
    assert dialog.delete_button.isEnabled()


def test_override_saved_by_the_dialog_stays_edited(app, data):
    """Once saved by the dialog, an override is edited by the next save, even if its
    scope no longer covers the run opened."""
    dialog = RefitDialog(data, 1, mass=31, target=TARGET)
    dialog._saved_ids[(TARGET, 31.0)] = data.ids["older"]
    assert dialog._existing(31).fit_override_id == data.ids["older"]


def test_typed_preview_run_is_shown(app, data):
    dialog = RefitDialog(data, 1, mass=31, target=TARGET)
    # the scope of #a (to the first run), to the last: the second run offered too
    dialog.to_open.setChecked(True)
    dialog._on_preview_run_text("m2")
    assert dialog.measurement_id == 2
    assert dialog.preview_run.combo.currentData() == 2
    dialog._on_preview_run_text("no such run")  # nothing matches: the run shown kept
    assert dialog.measurement_id == 2
    assert dialog.preview_run.combo.currentData() == 2


def test_override_loaded_without_reference_rt(app, data):
    """The run opened has no reference rt for the target: the override that applies is
    loaded all the same (its scope; its window placed in the run previewed)."""
    dialog = RefitDialog(data, 1, mass=31, target=TARGET)
    assert dialog.reference is None
    assert not dialog.to_open.isChecked()  # #a: up to the first run
    assert dialog._relative == (-10.0, 10.0, [])


def test_another_target_resets_the_dialog(app, data):
    """Another target: its own override or none (the scope of all the runs), not the
    window or scope of the previous one."""
    with db_connection(data) as con:
        con.execute("INSERT INTO target (name, rt_ref_s) VALUES ('other', 10.0)")
    data.reload()
    dialog = RefitDialog(data, 1, mass=31, target=TARGET)
    assert not dialog.to_open.isChecked()
    dialog.target_box.setCurrentText("other")
    assert dialog.to_open.isChecked() and dialog.from_all.isChecked()
    assert dialog._relative is None
    assert dialog.masses() == [31]


def test_min_peaks_at_most_max_peaks(app, data):
    dialog = RefitDialog(data, 1, mass=31, target=TARGET)
    dialog.max_peaks.setValue(2)
    dialog.min_peaks.setValue(3)
    assert dialog.max_peaks.value() == 3
    dialog.max_peaks.setValue(1)
    assert dialog.min_peaks.value() == 1
    dialog.max_peaks.setValue(0)  # no maximum: any minimum
    dialog.min_peaks.setValue(4)
    assert dialog.max_peaks.value() == 0
