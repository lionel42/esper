"""The overlays of the chromatogram panels: one state, a 'Masses' menu in each plot."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pg = pytest.importorskip("pyqtgraph")
QtCore = pytest.importorskip("PySide6.QtCore")

from esper.gui.panels.chromatogram import DEFAULT_OVERLAYS, OverlayOptions  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_rank3_checks_rank2():
    overlays = OverlayOptions()
    assert overlays.checked == DEFAULT_OVERLAYS
    changes = []
    overlays.changed.connect(lambda: changes.append(set(overlays.checked)))
    overlays.set("rank3", True)
    assert {"rank2", "rank3"} <= overlays.checked
    # The 2nd mass can then be unchecked alone
    overlays.set("rank2", False)
    assert "rank3" in overlays and "rank2" not in overlays
    # No change, no signal
    overlays.set("rank2", False)
    assert len(changes) == 2


def test_menus_in_sync(app):
    overlays = OverlayOptions()
    plots = [pg.PlotWidget(), pg.PlotWidget()]
    first, second = (overlays.add_menu(plot) for plot in plots)
    second["all"].setChecked(True)
    assert "all" in overlays
    assert first["all"].isChecked()
    first["rank3"].setChecked(True)
    assert second["rank2"].isChecked() and second["rank3"].isChecked()


def test_menu_of_a_deleted_plot(app):
    overlays = OverlayOptions()
    kept = pg.PlotWidget()
    checks = overlays.add_menu(kept)
    gone = pg.PlotWidget()
    overlays.add_menu(gone)
    gone.deleteLater()
    del gone
    QtWidgets.QApplication.sendPostedEvents(None, 0)  # deleteLater
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    overlays.set("tic", True)  # no RuntimeError from the deleted checkboxes
    assert checks["tic"].isChecked()


def test_centered_text_lines(app):
    """The lines of a peak label are centered on its position (Qt centers them only in a
    fixed text width)."""
    from esper.gui.plotting import centered_text

    item = centered_text("a long first line<br>x")
    document = item.textItem.document()
    assert item.textItem.textWidth() == pytest.approx(document.idealWidth())
    rect = item.textItem.mapRectToParent(item.textItem.boundingRect())
    assert rect.center().x() == pytest.approx(0, abs=1)


def test_masses_instead_of_main():
    """The masses of a compound drawn as the main one when it has no peak there (a target
    found on another of its ions), most prominent first."""
    import pandas as pd

    from esper.gui.panels.chromatogram import masses_instead_of_main

    peaks = pd.DataFrame(
        {
            "compound_idx": [0, 0, 1, 1],
            "mass": [117.0, 119.0, 82.0, 117.0],
            "prominence": [100.0, 300.0, 50.0, 200.0],
        }
    )
    # compound 0: no peak on the main ion 82
    assert masses_instead_of_main(peaks, (0,), {82}) == [119, 117]
    # compound 1 has one: nothing instead
    assert masses_instead_of_main(peaks, (1,), {82}) == []
    # a GCwerks scan: the main unit mass stands for the masses measured around it
    assert masses_instead_of_main(peaks, (0,), {117, 116.9, 117.1}) == []
    assert masses_instead_of_main(peaks, (2,), {82}) == []


def test_masses_instead_of_main_several_compounds():
    """Several compounds selected (ctrl click): each without a peak on the main ion (of
    the first) drawn on its most prominent mass, so that the peaks of all are shown."""
    import pandas as pd

    from esper.gui.panels.chromatogram import masses_instead_of_main

    peaks = pd.DataFrame(
        {
            "compound_idx": [0, 0, 1, 1, 2, 2],
            "mass": [82.0, 117.0, 117.0, 119.0, 43.0, 57.0],
            "prominence": [100.0, 50.0, 200.0, 300.0, 80.0, 90.0],
        }
    )
    # compound 0 has its peak on 82, 1 and 2 none: their most prominent masses
    assert masses_instead_of_main(peaks, (0, 1, 2), {82}) == [119, 57]
    # compound 1 has one on 117: only compound 2's
    assert masses_instead_of_main(peaks, (0, 1, 2), {117}) == [57]
    # none has one: all the masses of their peaks, as for one compound
    assert masses_instead_of_main(peaks, (1, 2), {82}) == [119, 117, 57, 43]


def test_rt_window_resets_the_view(app, tmp_path, monkeypatch):
    """Choosing another rt range sets the view again (rt_window_changed), it is not a
    redraw keeping the view (changed)."""
    from dataclasses import replace

    from esper.gui import settings as settings_module
    from esper.gui.panels.chromatogram import DrawOptions
    from esper.gui.settings import CurveStyle, RtWindow, SettingsManager

    manager = SettingsManager(tmp_path / "settings.json")
    monkeypatch.setattr(settings_module, "_manager", manager)
    options = DrawOptions()
    assert options.rt_window is RtWindow.D1
    signals = []
    options.changed.connect(lambda: signals.append("changed"))
    options.rt_window_changed.connect(lambda: signals.append("rt"))
    options.set("chromatogram_rt_window", RtWindow.S120)
    assert options.rt_window is RtWindow.S120 and signals == ["rt"]
    manager.update(replace(manager.settings, chromatogram_style=CurveStyle.POINTS))
    assert signals == ["rt", "changed"]


def _peaks(**columns):
    """Peaks of the selected compounds, the columns not given NaN."""
    import numpy as np
    import pandas as pd

    n = len(next(iter(columns.values())))
    names = ["compound_idx", "prominence", "rt_s", "start_s", "stop_s"]
    names += ["left_base_s", "right_base_s", "width_s", "fit_rt_s", "fit_sigma_s"]
    return pd.DataFrame({c: columns.get(c, [np.nan] * n) for c in names})


def test_rt_range():
    import numpy as np
    import pandas as pd

    from esper.gui.panels.chromatogram import (
        FALLBACK_HALF_WINDOW,
        FWHM_PER_SIGMA,
        rt_range,
    )
    from esper.gui.settings import RtWindow
    from esper.integration import N_HWHM

    # A peak of the extraction: its integration bounds (3 half widths, within the
    # prominence bases), 100-1 .. 100+2 s: 3 s long; of its compound the most prominent
    extraction = _peaks(
        compound_idx=[1, 1],
        prominence=[10.0, 50.0],
        rt_s=[100.0, 100.0],
        start_s=[99.0, 99.0],
        stop_s=[101.0, 101.0],
        left_base_s=[0.0, 99.0],
        right_base_s=[200.0, 102.0],
    )
    assert rt_range(extraction, RtWindow.D1, 100.0) == (96.0, 105.0)
    assert rt_range(extraction, RtWindow.D2, 100.0) == (93.0, 108.0)
    assert rt_range(extraction, RtWindow.S30, 100.0) == (70.0, 130.0)
    assert rt_range(extraction, RtWindow.ALL, 100.0) is None
    # A peak split by the fit: N_HWHM half widths of its fitted shape
    fit = _peaks(compound_idx=[2], prominence=[5.0], rt_s=[0.0])
    fit["fit_rt_s"], fit["fit_sigma_s"] = 200.0, 1.0
    half = N_HWHM * FWHM_PER_SIGMA / 2
    np.testing.assert_allclose(
        rt_range(fit, RtWindow.D05, 200.0), (200 - 2 * half, 200 + 2 * half)
    )
    # Several compounds: around all, widened by the longest duration
    lo, hi = rt_range(pd.concat([extraction, fit]), RtWindow.D1, 100.0)
    np.testing.assert_allclose((lo, hi), (99 - 2 * half, 200 + 3 * half))
    # A half width around all the selected compounds (their most prominent peak)
    assert rt_range(pd.concat([extraction, fit]), RtWindow.S30, 100.0) == (70.0, 230.0)
    # No duration known (a target not found, no width): the fallback half width
    assert rt_range(None, RtWindow.D1, 50.0) == (
        50.0 - FALLBACK_HALF_WINDOW,
        50.0 + FALLBACK_HALF_WINDOW,
    )
    assert rt_range(
        _peaks(compound_idx=[3], prominence=[1.0], rt_s=[50.0]), RtWindow.D1, 50.0
    ) == (20.0, 80.0)
    # A time typed (or the rt of a link) outside the range of the compound: shown, in a
    # range as wide
    assert rt_range(extraction, RtWindow.D1, 500.0) == (495.5, 504.5)
    assert rt_range(extraction, RtWindow.S30, 500.0) == (470.0, 530.0)
    assert rt_range(extraction, RtWindow.S30, 120.0) == (70.0, 130.0)  # inside: kept


def test_hidden_panel_shows_the_new_selection(app, tmp_path, monkeypatch):
    """An option changed while the panel is hidden (the chromatogram of another view)
    keeps the view only until the selection changes: when shown, the panel shows the
    compound selected since."""
    from test_gui_unit_masses import RT, scan_data

    from esper.gui import settings as settings_module
    from esper.gui.panels.chromatogram import ChromatogramPanel
    from esper.gui.selection import Selection
    from esper.gui.settings import SettingsManager

    monkeypatch.setattr(
        settings_module, "_manager", SettingsManager(tmp_path / "settings.json")
    )
    data = scan_data(tmp_path)
    selection = Selection(data)
    panel = ChromatogramPanel(data, selection)
    panel._redraw_keeping_view()  # e.g. Integration changed in another panel
    selection.select_compound(1, 0)
    panel.resize(600, 400)
    panel.show()
    app.processEvents()
    lo, hi = panel.plot.viewRange()[0]
    assert lo < RT < hi and hi - lo < 100
    panel.close()
    data.close()


def test_rt_range_menus_in_sync(app, tmp_path, monkeypatch):
    """An rt range chosen in the menu of one plot is checked in the others."""
    from esper.gui import settings as settings_module
    from esper.gui.panels.chromatogram import DrawOptions
    from esper.gui.settings import RtWindow, SettingsManager

    monkeypatch.setattr(
        settings_module, "_manager", SettingsManager(tmp_path / "settings.json")
    )
    options = DrawOptions()
    plots = [pg.PlotWidget(), pg.PlotWidget()]
    for plot in plots:
        options.add_menus(plot)

    def checked(plot):
        menu = next(
            m
            for m in plot.getViewBox().menu.findChildren(QtWidgets.QMenu)
            if m.title() == "rt range"
        )
        return [a.text() for a in menu.actions() if a.isChecked()]

    options.set("chromatogram_rt_window", RtWindow.S120)
    assert checked(plots[0]) == checked(plots[1]) == [RtWindow.S120.text]


def test_mass_hidden_in_both_chromatograms(app, tmp_path, monkeypatch):
    """A mass hidden from the legend of the chromatogram or of the relative one is
    hidden in both, with its peaks; kept through a redraw, all shown again for another
    compound."""
    from test_gui_unit_masses import RT, scan_data

    from esper.gui import settings as settings_module
    from esper.gui.panels.chromatogram import ChromatogramPanel
    from esper.gui.panels.relative_chromatogram import RelativeChromatogramPanel
    from esper.gui.selection import Selection
    from esper.gui.settings import SettingsManager

    monkeypatch.setattr(
        settings_module, "_manager", SettingsManager(tmp_path / "settings.json")
    )
    data = scan_data(tmp_path)
    selection = Selection(data)
    window = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(window)
    panel = ChromatogramPanel(data, selection)
    relative = RelativeChromatogramPanel(panel)
    layout.addWidget(panel)
    layout.addWidget(relative)
    window.resize(600, 800)
    window.show()

    def redrawn():
        """The chromatogram redrawn, then the relative one (from its curves)."""
        for _ in range(3):
            app.processEvents()

    selection.select_compound(1, 0)  # m/z 69: the masses measured 69.4 and 69.6
    redrawn()

    def click(legend, label):
        """A click on the legend entry (what pyqtgraph's ItemSample does)."""
        sample = next(s for s, text in legend.items if text.text == label)
        sample.item.setVisible(not sample.item.isVisible())
        sample.sigClicked.emit(sample.item)

    def shown(mass):
        """Visibility of the items of a mass in the chromatogram, in the relative one."""
        items = panel._items_of_mass[mass]
        curves = (relative._main, *relative._overlays)
        i = next(i for i, c in enumerate(curves) if c.mass == mass)
        in_relative = [relative._items[i], *relative._peak_items[i]]
        return {i.isVisible() for i in items}, {i.isVisible() for i in in_relative}

    assert shown(69.6) == ({True}, {True})
    click(panel.legend, "m/z 69.6")
    assert panel.overlays.hidden == {69.6}
    assert shown(69.6) == ({False}, {False}) and shown(69.4) == ({True}, {True})
    panel._redraw_keeping_view()  # e.g. another integration: still hidden
    redrawn()
    assert shown(69.6) == ({False}, {False})
    click(relative.legend, "m/z 69.6")  # shown again from the relative one
    assert shown(69.6) == ({True}, {True})
    click(relative.legend, "m/z 69.4")
    assert shown(69.4) == ({False}, {False})
    # one curve (m/z 85 alone): no legend to show it again, all shown
    selection.select_mass(85)
    redrawn()
    assert not panel.legend.items and panel.overlays.hidden == set()
    selection.select_mass(69)
    redrawn()
    click(panel.legend, "m/z 69.6")
    selection.select_position(1, RT + 10)  # no compound: all shown
    redrawn()
    assert panel.overlays.hidden == set()
    assert all(i.isVisible() for items in panel._items_of_mass.values() for i in items)
    window.close()
    data.close()


def test_other_compound_peaks():
    """The compounds not labeled on the main mass: on the masses shown (their most
    prominent peak there), or all of them (a mass shown first), by rt."""
    import pandas as pd

    from esper.gui.panels.chromatogram import other_compound_peaks
    from esper.gui.settings import PeakLabels

    peaks = pd.DataFrame(
        {
            "compound_idx": pd.array([0, 1, 1, 2, 2, None], dtype="Int64"),
            "mass": [69.0, 85.0, 101.0, 43.0, 57.0, 85.0],
            "prominence": [100.0, 50.0, 200.0, 80.0, 90.0, 500.0],
            "rt_s": [300.0, 320.0, 320.0, 280.0, 280.0, 310.0],
        }
    )

    def compounds(labels, shown):
        found = other_compound_peaks(peaks, {0}, shown, labels)
        return list(zip(found["compound_idx"], found["mass"]))

    # 1 on 85 (shown, though less prominent than on 101); 2 on no mass shown
    assert compounds(PeakLabels.SHOWN, {69, 85, None}) == [(1, 85.0)]
    assert compounds(PeakLabels.ALL, {69, 85}) == [(2, 57.0), (1, 85.0)]
    assert compounds(PeakLabels.ALL, {69}) == [(2, 57.0), (1, 101.0)]
    assert compounds(PeakLabels.MAIN, {69, 85}) == []
    assert compounds(PeakLabels.NONE, {69, 85}) == []


def test_compound_labels(app, tmp_path, monkeypatch):
    """A compound without a peak on the main mass is labeled (with the mass of its peak)
    when its mass is shown, or always with 'all compounds'; none labeled with 'none'.
    A click on its label selects it.
    The choice is in the menu of the chromatogram, not of the relative one."""
    from test_gui_unit_masses import scan_data

    from esper import db
    from esper.gui import settings as settings_module
    from esper.gui.panels.chromatogram import ChromatogramPanel
    from esper.gui.panels.relative_chromatogram import RelativeChromatogramPanel
    from esper.gui.selection import Selection
    from esper.gui.settings import PeakLabels, SettingsManager

    monkeypatch.setattr(
        settings_module, "_manager", SettingsManager(tmp_path / "settings.json")
    )
    data = scan_data(tmp_path)
    # compound 1: one peak, on m/z 85 only
    con = db.connect(tmp_path)
    con.execute(
        "INSERT INTO compound (measurement_id, compound_idx, rt_mean_s, prominence_sum)"
        " VALUES (1, 1, 320, 1)"
    )
    con.execute(
        "INSERT INTO peak (measurement_id, peak_idx, compound_idx, mass, rt_s, height,"
        " prominence) VALUES (1, 3, 1, 85, 320, 5, 5)"
    )
    con.commit()
    con.close()
    selection = Selection(data)
    panel = ChromatogramPanel(data, selection)
    relative = RelativeChromatogramPanel(panel)
    panel.resize(600, 400)
    panel.show()
    selection.select_compound(1, 0)
    selection.select_mass(69)

    def labels(choice):
        panel.draw_options.set("chromatogram_labels", choice)
        panel.redraw()
        return [
            item.textItem.toPlainText()
            for item in panel._annotations
            if isinstance(item, pg.TextItem)
        ]

    def other_labels(choice):
        return [text for text in labels(choice) if "#1" in text]

    assert other_labels(PeakLabels.MAIN) == []
    assert other_labels(PeakLabels.SHOWN) == []  # m/z 85 not overlaid
    assert other_labels(PeakLabels.ALL) == ["320.0\n#1\nm/z 85"]
    panel.overlays.set("compound", True)  # m/z 85 overlaid
    assert other_labels(PeakLabels.SHOWN) == ["320.0\n#1\nm/z 85"]
    assert labels(PeakLabels.NONE) == []

    # a click on the label of compound 1 selects it
    from types import SimpleNamespace

    other_labels(PeakLabels.ALL)
    (label,) = [
        item
        for item in panel._annotations
        if isinstance(item, pg.TextItem) and "#1" in item.textItem.toPlainText()
    ]
    click = SimpleNamespace(
        button=lambda: QtCore.Qt.MouseButton.LeftButton, accept=lambda: None
    )
    label.mouseClickEvent(click)
    assert selection.compound_idx == 1

    def menus(plot):
        return [m.title() for m in plot.getViewBox().menu.findChildren(QtWidgets.QMenu)]

    assert "Compound labels" in menus(panel.plot)
    assert "Compound labels" not in menus(relative.plot)
    panel.close()
    data.close()


def test_label_under_the_mouse_in_front(app):
    """Of overlapping labels under the mouse, the topmost (the first to get the hover
    event) comes to the front, in bold on a background; back when the mouse leaves."""
    from types import SimpleNamespace

    from esper.gui.panels.chromatogram import peak_label

    first, second = peak_label(["#1"], False), peak_label(["#2"], False)

    def hover(exit=False):
        event = SimpleNamespace(isExit=lambda: exit, acceptClicks=lambda button: None)
        for label in (first, second):
            label.hoverEvent(event)

    hover()
    assert first.zValue() > second.zValue() == 0
    assert first.fill.style() != QtCore.Qt.BrushStyle.NoBrush
    assert second.fill.style() == QtCore.Qt.BrushStyle.NoBrush
    assert first.textItem.font().bold() and not second.textItem.font().bold()
    hover()  # still under the mouse
    assert first.zValue() > 0
    hover(exit=True)
    assert first.zValue() == second.zValue() == 0
    assert first.fill.style() == QtCore.Qt.BrushStyle.NoBrush
    assert not first.textItem.font().bold()
