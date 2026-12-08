"""The GUI settings: their choices (enums) and the panels shown, kept across sessions."""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")

from esper.gui import settings as settings_module  # noqa: E402
from esper.gui.panels.base import BasePanel  # noqa: E402
from esper.gui.settings import (  # noqa: E402
    CurveStyle,
    Integration,
    Intensity,
    PeakLabels,
    RtWindow,
    Settings,
    SettingsManager,
)
from esper.gui.views.base import BaseView  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def manager(tmp_path, monkeypatch):
    """The settings of the application, in a temporary file."""
    manager = SettingsManager(tmp_path / "settings.json")
    monkeypatch.setattr(settings_module, "_manager", manager)
    return manager


def test_choices_from_json():
    loaded = Settings.from_json(
        json.dumps(
            {
                "chromatogram_integration": "ips",  # name of an earlier version
                "chromatogram_style": "bogus",
                "spectrum_intensity": "fit_area",
                "chromatogram_labels": "all",
            }
        )
    )
    assert loaded.chromatogram_integration is Integration.EXTRACTION
    assert loaded.chromatogram_style is CurveStyle.LINES  # the default
    assert loaded.spectrum_intensity is Intensity.FIT_AREA
    assert loaded.chromatogram_labels is PeakLabels.ALL
    assert Settings().chromatogram_labels is PeakLabels.MAIN  # as before the choice
    assert Settings.from_json(loaded.to_json()) == loaded


def test_rt_window_from_json():
    default = Settings().chromatogram_rt_window
    assert default is RtWindow.D1  # one peak duration before and after the peak
    assert default.durations == 1.0 and default.half_width is None
    loaded = Settings.from_json(json.dumps({"chromatogram_rt_window": "120"}))
    assert loaded.chromatogram_rt_window is RtWindow.S120
    assert loaded.chromatogram_rt_window.half_width == 120.0
    assert loaded.chromatogram_rt_window.durations is None
    assert RtWindow.D05.durations == 0.5
    loaded = Settings.from_json(json.dumps({"chromatogram_rt_window": "all"}))
    window = loaded.chromatogram_rt_window
    assert window.half_width is None and window.durations is None
    assert Settings.from_json(loaded.to_json()) == loaded
    bogus = Settings.from_json(json.dumps({"chromatogram_rt_window": "7"}))
    assert bogus.chromatogram_rt_window is RtWindow.D1  # the default


def test_panels_from_json():
    loaded = Settings.from_json(
        json.dumps({"panels": {"View": {"A": False, "B": "yes"}, "Other": 3}})
    )
    assert loaded.panels == {"View": {"A": False}}
    assert Settings.from_json(json.dumps({"panels": []})).panels == {}


class _Selection(QtCore.QObject):
    changed = QtCore.Signal(object)


class _Panel(BasePanel):
    def __init__(self, title: str, selection) -> None:
        self.title = title
        super().__init__(None, selection)

    def redraw(self) -> None:
        pass


class _View(BaseView):
    title = "View"

    def __init__(self) -> None:
        selection = _Selection()
        super().__init__(None, selection)
        self.main = self.add_panel(_Panel("Main", selection))
        self.shown = self.add_panel(_Panel("Shown", selection), optional=True)
        self.hidden = self.add_panel(
            _Panel("Hidden", selection), optional=True, visible=False
        )


def test_panels_remembered(app, manager):
    view = _View()
    assert not view.shown.isHidden() and view.hidden.isHidden()  # the defaults
    shown, hidden = view.panel_actions()
    shown.setChecked(False)
    hidden.setChecked(True)
    assert manager.settings.panels == {"View": {"Shown": False, "Hidden": True}}

    # Saved: the next session starts with them
    settings_module._manager = SettingsManager(manager.path)
    again = _View()
    assert again.shown.isHidden() and not again.hidden.isHidden()
    assert [a.isChecked() for a in again.panel_actions()] == [False, True]


def test_chromatogram_info_from_json():
    """The details of the chromatogram: the items changed from their default, the others
    following it (also the items added later)."""
    from esper.gui.panels.chromatogram_info import INFO_ITEMS, shown_items

    loaded = Settings.from_json(
        json.dumps({"chromatogram_info": {"port": False, "flatness": True, "x": 1}})
    )
    assert loaded.chromatogram_info == {"port": False, "flatness": True}
    shown = shown_items(loaded.chromatogram_info)
    assert "port" not in shown and "flatness" in shown
    assert {i.key for i in INFO_ITEMS if i.default} - {"port"} <= shown
    assert (
        Settings.from_json(json.dumps({"chromatogram_info": []})).chromatogram_info
        == {}
    )


def test_settings_dialog_chromatogram_info(app, manager):
    from esper.gui.settings_dialog import SettingsDialog

    dialog = SettingsDialog()
    dialog.info_checks["port"].setChecked(False)
    dialog.info_checks["flatness"].setChecked(True)
    assert dialog.settings().chromatogram_info == {"port": False, "flatness": True}
    dialog._fill(Settings())  # restore defaults
    assert dialog.settings().chromatogram_info == {}


def test_unreadable_settings_kept(tmp_path, caplog):
    """Settings that cannot be read: the defaults, the file kept aside (not replaced by
    the next save)."""
    path = tmp_path / "settings.json"
    path.write_text('{"libraries": [{"name": "no path"}]}')
    manager = SettingsManager(path)
    assert manager.settings == Settings()
    kept = tmp_path / "settings.json.bad"
    assert kept.read_text() == '{"libraries": [{"name": "no path"}]}'
    manager.save()
    assert Settings.from_json(path.read_text()) == Settings()
    assert kept.is_file() and not (tmp_path / "settings.json.tmp").exists()


def test_library_not_read_is_not_read_again(app, manager, monkeypatch):
    """A library that cannot be read is tried once (not again after each ``loaded``),
    and again once the libraries change."""
    from esper.gui.library_loader import LibraryLoader
    from esper.libraries import Library

    manager.update(replace(manager.settings, libraries=[Library("broken", "/none")]))
    tries = []

    def load(name, progress=None):
        tries.append(name)
        raise OSError("stale file handle")

    monkeypatch.setattr(manager.libraries, "load", load)
    loader = LibraryLoader()
    loaded = []
    loader.loaded.connect(lambda: loaded.append(loader.ensure()))
    assert not loader.ensure()
    deadline = time.monotonic() + 5
    while not loaded and time.monotonic() < deadline:
        app.processEvents()
    app.processEvents()
    assert loaded == [True]  # nothing more to read: no new thread
    assert tries == ["broken"] and loader.has_failed("broken")
    manager.update(replace(manager.settings, libraries=[Library("other", "/none")]))
    assert not loader.has_failed("broken")
    loader.wait()


def test_settings_dialog_info_all_or_none(app, manager):
    """Show / hide all the items, or those of a group (its buttons); the defaults."""
    from esper.gui.panels.chromatogram_info import INFO_ITEMS, MINIMAL_ITEMS, PEAK
    from esper.gui.settings_dialog import SettingsDialog

    dialog = SettingsDialog()
    buttons = {b.text(): b for b in dialog.findChildren(QtWidgets.QPushButton)}
    buttons["Hide all"].click()
    assert not any(c.isChecked() for c in dialog.info_checks.values())
    peak_box = next(
        b for b in dialog.findChildren(QtWidgets.QGroupBox) if b.title() == PEAK
    )
    all_peak = next(
        b for b in peak_box.findChildren(QtWidgets.QPushButton) if b.text() == "all"
    )
    all_peak.click()
    shown = {k for k, c in dialog.info_checks.items() if c.isChecked()}
    assert shown == {i.key for i in INFO_ITEMS if i.group == PEAK}
    buttons["Show all"].click()
    assert all(c.isChecked() for c in dialog.info_checks.values())
    buttons["Defaults"].click()
    assert dialog.settings().chromatogram_info == {}
    buttons["Minimal"].click()
    shown = {k for k, c in dialog.info_checks.items() if c.isChecked()}
    assert shown == set(MINIMAL_ITEMS) and shown <= {i.key for i in INFO_ITEMS}
