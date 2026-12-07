"""Recent files: the runs shown in the chromatograms, listed by a right click on the
File box."""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from esper.gui.settings import MAX_RECENT_RUNS, Settings, SettingsManager  # noqa: E402
from esper.gui.views.chromatograms import recent_files  # noqa: E402
from esper.gui.widgets import StepCombo  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_remember_run(tmp_path):
    manager = SettingsManager(tmp_path / "settings.json")
    for name in ["a", "b", "c", "a"]:
        manager.remember_run(name)
    assert manager.settings.recent_runs == ["a", "c", "b"]
    # saved and read back
    assert SettingsManager(manager.path).settings.recent_runs == ["a", "c", "b"]
    for i in range(MAX_RECENT_RUNS + 5):
        manager.remember_run(f"run{i}")
    assert len(manager.settings.recent_runs) == MAX_RECENT_RUNS
    assert manager.settings.recent_runs[0] == f"run{MAX_RECENT_RUNS + 4}"


def test_recent_runs_from_json():
    assert Settings.from_json("{}").recent_runs == []
    loaded = Settings.from_json(json.dumps({"recent_runs": ["a", 3, None, "b"]}))
    assert loaded.recent_runs == ["a", "b"]
    assert Settings.from_json(json.dumps({"recent_runs": "a"})).recent_runs == []


def test_recent_files():
    names = pd.Series({10: "air.1", 11: "std.1", 12: "tank.1"}, name="name")
    recent = ["std.1", "gone.1", "air.1", "tank.1"]
    # in the order of the recent runs, without the run shown nor the ones not here
    assert recent_files(recent, names, current=12) == [("std.1", 11), ("air.1", 10)]
    assert recent_files([], names, current=None) == []


def texts(menu) -> list[str]:
    return [a.text() for a in menu.actions()]


def test_step_combo_menu(app):
    box = StepCombo("File:")
    chosen = []
    box.selected.connect(chosen.append)
    box.menu_title = "Recent files"
    box.menu_items = lambda: [("std.1", 11), ("air.1", 10)]
    menu = box.context_menu()
    actions = menu.actions()
    assert texts(menu)[:3] == ["Recent files", "std.1", "air.1"]
    assert not actions[0].isEnabled()
    # the edit actions of the text follow, after a separator
    assert actions[3].isSeparator()
    assert any("Copy" in t for t in texts(menu)[4:])
    actions[2].trigger()
    assert chosen == [10]


def test_step_combo_menu_empty(app):
    box = StepCombo("File:", editable=False)
    box.menu_title = "Recent files"
    box.menu_items = lambda: []
    menu = box.context_menu()
    assert texts(menu) == ["Recent files", "none"]
    assert not menu.actions()[1].isEnabled()
    # without menu items: no menu (not editable) or only the edit actions
    assert StepCombo("Runtype:", editable=False).context_menu().actions() == []
    assert "Recent files" not in texts(StepCombo("Cmp:").context_menu())
