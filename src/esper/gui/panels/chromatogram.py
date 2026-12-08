"""Chromatogram panel: the selected mass of a measurement, with its peaks and overlays."""

from __future__ import annotations

import html
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QCheckBox, QVBoxLayout, QWidgetAction

from esper.gui.chromatogram_store import column_mass, mass_column
from esper.gui.data import TIC, EsperData
from esper.gui.labels import (
    NO_COMPOUND,
    mass_label,
    peak_compound_label,
)
from esper.gui.panels.base import BasePanel
from esper.gui.panels.chromatogram_info import (
    info_html,
    info_lines,
    shown_items,
)
from esper.gui.panels.chromatogram_items import (
    fit_fill_items,
    integration_items,
    lowest_near,
)
from esper.gui.plotting import add_curve, centered_text, make_plot
from esper.gui.selection import Selection
from esper.gui.settings import (
    CurveStyle,
    Integration,
    PeakLabels,
    RtWindow,
    settings_manager,
)
from esper.gui.style import OTHER_MASS_LABEL_COLOR, TARGET_COLOR, overlay_colors
from esper.integration import N_HWHM, integration_bounds

# Headroom above the selected peak
Y_ZOOM = 1.5
# Overlays: key -> menu text. 'rankN' is the Nth most prominent mass of the selected compound
# (checking the 3rd checks the 2nd too, which can then be unchecked alone).
OVERLAYS = {
    "rank2": "2nd mass",
    "rank3": "3rd mass",
    "compound": "all compound masses",
    "peaking": "masses peaking here",
    "all": "all masses",
    "target": "target ions",
    "tic": "TIC",
}
# Overlays checked at start: the qualifier ions of the target
DEFAULT_OVERLAYS = {"target"}
# Half width of the window used for the y zoom around a target not found [s]
TARGET_HALF_WINDOW = 10.0
# Half width of the rt range shown when the peak duration is unknown (a target not found,
# a peak without width) [s]
FALLBACK_HALF_WINDOW = 30.0
# FWHM of a gaussian, in sigmas
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
# Above this number of overlaid curves, no legend
MAX_LEGEND_ENTRIES = 12
# Above this number of overlaid curves, the whole chromatogram file is read at once
READ_ALL_ABOVE = 20
# Delay before updating the masses peaking in the view after a pan/zoom [ms]
PEAKING_DELAY_MS = 300
# Choices of the right click menu, saved in the settings (for all the chromatogram
# panels): setting -> (menu, its choices)
CHOICE_MENUS = {
    "chromatogram_integration": ("Integration", Integration),
    "chromatogram_style": ("Draw as", CurveStyle),
    "chromatogram_rt_window": ("rt range", RtWindow),
    "chromatogram_labels": ("Compound labels", PeakLabels),
}
# Labels of the peaks: of the selected compounds, of the others
SELECTED_LABEL_COLOR = "#0050c8"
# Lines of the labels on the main mass (at most), the labels of the compounds without a
# peak on it are below them, after a gap of this many lines
MAIN_LABEL_LINES = 4
LABEL_GAP_LINES = 0.3


@dataclass
class Curve:
    """A chromatogram drawn in a chromatogram panel, as the other panels draw it too
    (``draw_curve``)."""

    mass: int | float | None  # None: TIC
    label: str
    t: np.ndarray  # without NaN: to compute with
    y: np.ndarray
    drawn_t: np.ndarray  # with one NaN in each gap where the mass was not measured
    drawn_y: np.ndarray
    color: object = "k"
    width: float = 1
    z: float = -1


def chromatogram_curve(series: pd.Series, drawn: pd.Series, mass) -> Curve:
    """The Curve of a chromatogram (``series``: without NaN; ``drawn``: with breaks,
    ``chromatogram_store.with_breaks``)."""
    return Curve(
        mass,
        mass_label(mass),
        series.index.to_numpy(dtype=float),
        series.to_numpy(dtype=float),
        drawn.index.to_numpy(dtype=float),
        drawn.to_numpy(dtype=float),
    )


def draw_curve(
    plot: pg.PlotWidget,
    curve: Curve,
    y: np.ndarray | None = None,
    style: CurveStyle = CurveStyle.LINES,
):
    """Draw a Curve, with a break in each gap (``y``: other values of ``drawn_y``, e.g.
    scaled)."""
    return add_curve(
        plot,
        curve.drawn_t,
        curve.drawn_y if y is None else y,
        curve.color,
        z=curve.z,
        width=curve.width,
        style=style,
    )


def peak_apexes(peaks: pd.DataFrame) -> np.ndarray:
    """rt of the apex of each peak [s]: of the fit, else of the extraction."""
    fit_rt = peaks["fit_rt_s"].to_numpy(dtype=float)
    return np.where(np.isfinite(fit_rt), fit_rt, peaks["rt_s"].to_numpy(dtype=float))


def peak_bounds(peaks: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Start and end of each peak [s]: its integration bounds (``integration_bounds``),
    else (a peak split by the fit) ``N_HWHM`` half widths of its fitted shape on each side
    of its apex; NaN when neither is known."""
    start, stop = integration_bounds(peaks)
    rt = peak_apexes(peaks)
    width = peaks["width_s"].to_numpy(dtype=float)
    sigma = peaks["fit_sigma_s"].to_numpy(dtype=float)
    hwhm = 0.5 * np.where(np.isfinite(width), width, FWHM_PER_SIGMA * sigma)
    missing = ~(np.isfinite(start) & np.isfinite(stop))
    start = np.where(missing, rt - N_HWHM * hwhm, start)
    stop = np.where(missing, rt + N_HWHM * hwhm, stop)
    return start, stop


def rt_range(
    peaks: pd.DataFrame | None, rt_window: RtWindow, rt: float
) -> tuple[float, float] | None:
    """The rt range shown around the selected compound at ``rt``, with ``peaks`` its
    peaks (of all the selected compounds; None: no compound, e.g. a target not found);
    None: the whole chromatogram.

    From the start of the most prominent peak of each selected compound to the end of
    the last, widened on each side by that many peak durations (of the longest), or by
    the apexes widened by the half width; the half width around ``rt`` when no duration
    is known. An ``rt`` outside that range (a time typed, the rt of a link) is shown
    instead, in a range as wide.
    """
    if rt_window.half_width is None and rt_window.durations is None:
        return None
    main = None
    if peaks is not None and not peaks.empty:
        main = peaks.sort_values("prominence", ascending=False, kind="stable")
        main = main.groupby("compound_idx", sort=False).head(1)
    half_width = rt_window.half_width or FALLBACK_HALF_WINDOW
    shown = None
    if main is not None and rt_window.half_width is not None:
        apexes = peak_apexes(main)
        apexes = apexes[np.isfinite(apexes)]
        if len(apexes):
            shown = float(apexes.min()) - half_width, float(apexes.max()) + half_width
    elif main is not None:
        start, stop = peak_bounds(main)
        ok = np.isfinite(start) & np.isfinite(stop) & (stop > start)
        if ok.any():
            start, stop = start[ok], stop[ok]
            margin = rt_window.durations * float(np.max(stop - start))
            shown = float(start.min()) - margin, float(stop.max()) + margin
    if shown is None:
        return rt - half_width, rt + half_width
    lo, hi = shown
    if not lo <= rt <= hi:
        return rt - (hi - lo) / 2, rt + (hi - lo) / 2
    return lo, hi


def masses_instead_of_main(peaks: pd.DataFrame, compound_idxs, main_masses) -> list:
    """The masses drawn for the selected compounds without a peak on the main masses, by
    decreasing prominence: when none has one (e.g. a target whose main ion was not
    detected in the run, found on another of its ions), the masses of all their peaks;
    else the most prominent mass of each compound without one (several compounds
    selected, e.g. with ctrl click, each of its own main ion)."""
    own = peaks[peaks["compound_idx"].isin(compound_idxs)]
    if own.empty:
        return []
    own = own.sort_values("prominence", ascending=False, kind="stable")
    on_main = own["mass"].isin(list(main_masses))
    if on_main.any():
        missing = ~own["compound_idx"].isin(own.loc[on_main, "compound_idx"])
        own = own[missing].groupby("compound_idx", sort=False).head(1)
    return [column_mass(f"{m:g}") for m in own["mass"].drop_duplicates()]


def other_compound_peaks(
    peaks: pd.DataFrame, labeled, shown_masses, labels: PeakLabels
) -> pd.DataFrame:
    """The peak labeling each compound not ``labeled`` yet (none on the main mass), by
    rt: its most prominent peak on the ``shown_masses`` (``PeakLabels.SHOWN``), else
    (``PeakLabels.ALL``) on any mass, one shown first."""
    if labels not in (PeakLabels.SHOWN, PeakLabels.ALL):
        return peaks.iloc[:0]
    own = peaks[
        peaks["compound_idx"].notna() & ~peaks["compound_idx"].isin(list(labeled))
    ]
    on_shown = own["mass"].isin([m for m in shown_masses if m is not None])
    if labels is PeakLabels.SHOWN:
        own, on_shown = own[on_shown], on_shown[on_shown]
    own = own.assign(_shown=on_shown).sort_values(
        ["_shown", "prominence"], ascending=False, kind="stable"
    )
    own = own.groupby("compound_idx", sort=False).head(1).drop(columns="_shown")
    return own.sort_values("rt_s", kind="stable")


def peak_label(
    lines: list[str], selected: bool, color="#000", lines_above: float = 0
) -> pg.TextItem:
    """Label of a peak, centered below its position, after ``lines_above`` lines
    (the selected compounds in bold blue); in front of the others, in bold, under the
    mouse (``HoverText``)."""
    color = SELECTED_LABEL_COLOR if selected else color
    # no weight but for the selected compounds: bold when hovered
    weight = " font-weight:bold;" if selected else ""
    return centered_text(
        f'<span style="color:{color};{weight} font-size:8pt">'
        f"{'<br>'.join(lines)}</span>",
        anchor=(0.5, -lines_above / len(lines)),
        hover=True,
    )


class OverlayOptions(QObject):
    """The overlays checked (keys of ``OVERLAYS``), with a 'Masses' menu in several plots.

    Checking the 3rd mass checks the 2nd too (which can then be unchecked alone).

    Also the masses hidden (a click on their legend entry), in all the plots of the
    overlays (a chromatogram panel and its relative one).
    """

    changed = Signal()
    hidden_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.checked: set[str] = set(DEFAULT_OVERLAYS)
        self.hidden: set = set()  # masses (None: TIC)

    def __contains__(self, key: str) -> bool:
        return key in self.checked

    def set(self, key: str, value: bool) -> None:
        keys = {key, "rank2"} if key == "rank3" and value else {key}
        checked = self.checked | keys if value else self.checked - keys
        if checked != self.checked:
            self.checked = checked
            self.changed.emit()

    def set_hidden(self, mass, hidden: bool) -> None:
        """Hide (or show again) a mass in the plots."""
        new = self.hidden | {mass} if hidden else self.hidden - {mass}
        if new != self.hidden:
            self.hidden = new
            self.hidden_changed.emit()

    def show_all(self) -> None:
        if self.hidden:
            self.hidden = set()
            self.hidden_changed.emit()

    def add_legend_entry(self, legend: pg.LegendItem, item, mass, label: str) -> None:
        """A legend entry of a curve: a click hides (or shows) its mass in all the
        plots."""
        legend.addItem(item, label)
        sample = legend.items[-1][0]
        # the sample shows or hides the curve itself, then emits
        sample.sigClicked.connect(
            lambda item, mass=mass: self.set_hidden(mass, not item.isVisible())
        )

    def add_menu(self, plot: pg.PlotWidget) -> dict[str, QCheckBox]:
        """Add the 'Masses' submenu to the right click menu of a plot (checkboxes keep
        the menu open), kept in sync with the others."""
        menu = plot.getViewBox().menu
        menu.addSeparator()
        submenu = menu.addMenu("Masses")
        checks: dict[str, QCheckBox] = {}
        for key, text in OVERLAYS.items():
            check = QCheckBox(text)
            check.setChecked(key in self.checked)
            check.setStyleSheet("QCheckBox { padding: 3px 12px; }")
            check.toggled.connect(lambda value, key=key: self.set(key, value))
            action = QWidgetAction(submenu)
            action.setDefaultWidget(check)
            submenu.addAction(action)
            checks[key] = check
        _MenuSync(self, checks, submenu)
        return checks


class _MenuSync(QObject):
    """Keeps the checkboxes of one 'Masses' menu in sync; owned by the menu, so that
    the connection goes with it."""

    def __init__(
        self, overlays: OverlayOptions, checks: dict[str, QCheckBox], menu
    ) -> None:
        super().__init__(menu)
        self.overlays = overlays
        self.checks = checks
        overlays.changed.connect(self.sync)

    def sync(self) -> None:
        for key, check in self.checks.items():
            check.blockSignals(True)
            check.setChecked(key in self.overlays)
            check.blockSignals(False)


class DrawOptions(QObject):
    """How the chromatograms are drawn: the integration of their peaks and the style of
    their curves (``CHOICE_MENUS``), with their submenus in several plots.

    Saved in the settings, for all the chromatogram panels; ``changed`` is emitted when
    they change (from any menu, or the settings of another panel).
    """

    changed = Signal()
    # The rt range changed: the view is set again
    rt_window_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings_manager()
        self.integration, self.curve_style, self.rt_window, self.labels = (
            self._current()
        )
        self.settings.changed.connect(self._on_settings_changed)

    def _current(self) -> tuple[Integration, CurveStyle, RtWindow, PeakLabels]:
        """The integration, curve style, rt range and compound labels of the settings
        (as members, also when set as plain strings)."""
        settings = self.settings.settings
        return (
            Integration(settings.chromatogram_integration),
            CurveStyle(settings.chromatogram_style),
            RtWindow(settings.chromatogram_rt_window),
            PeakLabels(settings.chromatogram_labels),
        )

    def shown_integration(self, fitted: bool) -> Integration:
        """The integration drawn for a measurement: none of the fit when it is not
        ``fitted`` (the title of the panel says so)."""
        if self.integration.of_fit and not fitted:
            return Integration.NONE
        return self.integration

    def set(self, name: str, key: StrEnum) -> None:
        """Set a setting of ``CHOICE_MENUS`` (``changed`` follows)."""
        self.settings.update(replace(self.settings.settings, **{name: key}))

    def _on_settings_changed(self) -> None:
        integration, style, rt_window, labels = self._current()
        if rt_window != self.rt_window:
            self.rt_window = rt_window
            self.rt_window_changed.emit()
        if (integration, style, labels) != (
            self.integration,
            self.curve_style,
            self.labels,
        ):
            self.integration, self.curve_style, self.labels = integration, style, labels
            self.changed.emit()

    def add_menus(self, plot: pg.PlotWidget, labels: bool = True) -> None:
        """The submenus of ``CHOICE_MENUS`` in the right click menu of a plot, kept in
        sync with the others; without the compound labels for a plot without them."""
        for name, (title, choices) in CHOICE_MENUS.items():
            if name == "chromatogram_labels" and not labels:
                continue
            submenu = plot.getViewBox().menu.addMenu(title)
            group = QActionGroup(submenu)
            actions = {}
            for key in choices:
                action = QAction(key.text, submenu, checkable=True)
                action.setChecked(key == getattr(self.settings.settings, name))
                action.triggered.connect(
                    lambda _=False, name=name, key=key: self.set(name, key)
                )
                group.addAction(action)
                submenu.addAction(action)
                actions[key] = action
            _ChoiceSync(self, name, actions, submenu)


class _ChoiceSync(QObject):
    """Keeps the actions of one choice submenu in sync; owned by the menu, so that the
    connection goes with it."""

    def __init__(
        self, options: DrawOptions, name: str, actions: dict[StrEnum, QAction], menu
    ) -> None:
        super().__init__(menu)
        self.options, self.name, self.actions = options, name, actions
        options.changed.connect(self.sync)
        options.rt_window_changed.connect(self.sync)  # changes alone

    def sync(self) -> None:
        self.actions[getattr(self.options.settings.settings, self.name)].setChecked(
            True
        )


class ChromatogramPanel(BasePanel):
    """Chromatogram of the selected measurement and mass, with the peaks found at that mass.

    The peaks of the selected compounds (several can be) are highlighted. Other masses can be overlaid from the right click menu (Masses).
    """

    title = "Chromatogram"

    # After each redraw: main Curve (or None) and list of overlaid Curves
    curves_changed = Signal(object, object)

    def __init__(
        self, data: EsperData, selection: Selection, show_info: bool = True, parent=None
    ) -> None:
        super().__init__(data, selection, parent)
        self.show_info = show_info
        self._keep_range = False
        self._annotations: list = []
        self._curve_items: list = []
        # the items of each mass drawn (curve, peaks): hidden with it
        self._items_of_mass: dict = {}
        # the masses of the selected compounds drawn as the main one, which has no
        # peak of them (``masses_instead_of_main``)
        self.instead_of_main: list = []

        self.plot = make_plot()

        self.info_label = pg.LabelItem(justify="left", color="k", size="9pt")
        self.info_label.setParentItem(self.plot.getViewBox())
        self.info_label.anchor(itemPos=(0, 0), parentPos=(0, 0), offset=(10, 5))
        self.title_label = pg.LabelItem(color="k", size="10pt")
        self.title_label.setParentItem(self.plot.getViewBox())
        self.title_label.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-10, 5))
        self.legend = self.plot.addLegend(offset=(-10, 30))

        self.overlays = OverlayOptions(self)
        self.overlay_checks = self.overlays.add_menu(self.plot)
        self.overlays.changed.connect(self._redraw_keeping_view)
        self.overlays.hidden_changed.connect(self._apply_hidden)
        self.draw_options = DrawOptions(self)
        self.draw_options.add_menus(self.plot)
        self.draw_options.changed.connect(self._redraw_keeping_view)
        self.draw_options.rt_window_changed.connect(self.invalidate)
        settings_manager().changed.connect(self._on_settings_changed)
        # Masses overlaid now, to redraw only when "peaking here" changes them after a pan/zoom
        self._overlaid: list = []
        self._peaking_timer = QTimer(self, singleShot=True, interval=PEAKING_DELAY_MS)
        self._peaking_timer.timeout.connect(self._update_peaking)
        self.plot.sigXRangeChanged.connect(self._on_x_range_changed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot)

    # --- overlays -------------------------------------------------------------------

    def _redraw_keeping_view(self) -> None:
        self._keep_range = True
        self.invalidate()

    def on_selection_changed(self, fields: set) -> None:
        # the range of the new selection: not the view kept for an option changed before
        # (while hidden, e.g. the chromatogram of the Results view, it is only redrawn
        # when shown, after any number of selections)
        self._keep_range = False
        # another run or compound: its masses all shown
        if fields & {"measurement_id", "compound_idx", "compound_idxs"}:
            self.overlays.show_all()
        super().on_selection_changed(fields)

    def _apply_hidden(self) -> None:
        """Hide the items of the masses hidden (in this plot and the relative one)."""
        for mass, items in self._items_of_mass.items():
            for item in items:
                item.setVisible(mass not in self.overlays.hidden)
        for sample, _ in self.legend.items:
            sample.update()

    def _overlay_masses(self, x_range=None) -> list[int | None]:
        """Masses to overlay on the main one (None: TIC), in display order; "peaking
        here": in ``x_range`` (the view if None)."""
        sel = self.selection
        checked = self.overlays.checked
        compound_masses = (
            []
            if sel.compound_idx is None
            else self.data.compound_masses(sel.measurement_id, sel.compound_idxs)
        )

        masses: list = []
        if "all" in checked:
            columns = self.data.chromatogram_columns(sel.measurement_id)
            masses = sorted(m for m in map(column_mass, columns) if m is not None)
        elif "compound" in checked:
            masses = compound_masses
        else:
            for rank in (2, 3):
                if f"rank{rank}" in checked and len(compound_masses) >= rank:
                    masses.append(compound_masses[rank - 1])
        if "peaking" in checked and "all" not in checked:
            masses.extend(self._peaking_masses(x_range))
        # Expected ions of the target; always when the target is not found in the measurement
        if sel.target is not None and ("target" in checked or sel.compound_idx is None):
            masses.extend(self.data.target_masses(sel.measurement_id, sel.target))
        if "tic" in checked:
            masses.append(TIC)
        # the masses with the peaks of the compound, when the main one has none
        masses.extend(self._masses_instead_of_main())
        # a unit mass: the masses measured for it (GCwerks), each its own curve
        measured = [
            m
            for mass in masses
            for m in self.data.measured_masses(sel.measurement_id, mass)
        ]
        shown = set(self.data.measured_masses(sel.measurement_id, sel.mass)) | {
            sel.mass
        }
        return [m for m in dict.fromkeys(measured) if m not in shown]

    def _masses_instead_of_main(self) -> list:
        """``masses_instead_of_main`` of the selection (none for the TIC)."""
        sel = self.selection
        if sel.compound_idx is None or sel.mass is TIC:
            return []
        measured = self.data.measured_masses(sel.measurement_id, sel.mass)
        return masses_instead_of_main(
            self.data.peaks(sel.measurement_id),
            sel.compound_idxs,
            {sel.mass, *measured},
        )

    def _peaking_masses(self, x_range=None) -> list[int]:
        """Masses with a peak apex in the rt range (the view if None), most prominent
        first."""
        lo, hi = self.plot.viewRange()[0] if x_range is None else x_range
        peaks = self.data.peaks(self.selection.measurement_id)
        here = peaks[(peaks["rt_s"] >= lo) & (peaks["rt_s"] <= hi)]
        return [
            column_mass(f"{m:g}")
            for m in here.groupby("mass")["prominence"]
            .max()
            .sort_values(ascending=False)
            .index
        ]

    def _on_x_range_changed(self, *_) -> None:
        if "peaking" in self.overlays:
            self._peaking_timer.start()

    def _update_peaking(self) -> None:
        """After a pan/zoom: redraw (keeping the view) if other masses peak in it."""
        if not self.isVisible():
            return
        if (
            self.selection.measurement_id is not None
            and self._overlay_masses() != self._overlaid
        ):
            self._keep_range = True
            self.invalidate()

    # --- drawing --------------------------------------------------------------------

    def redraw(self) -> None:
        keep_range, self._keep_range = self._keep_range, False
        sel = self.selection
        view_range = self.plot.viewRange()
        self._clear()
        self.instead_of_main = []
        if sel.measurement_id is None:
            self.info_label.setText("")
            self.title_label.setText("")
            self.curves_changed.emit(None, [])
            return

        title = mass_label(sel.mass)
        if not self.show_info:
            name = self.data.measurements.loc[sel.measurement_id, "name"]
            title = f"{name}   {html.escape(sel.label or '')}   {title}"
        # the masses measured for the selected one (GCwerks: 69.2 ... 69.6, 69.5)
        measured = self.data.measured_masses(sel.measurement_id, sel.mass)
        selected = [c for m in measured if (c := self._curve(m)) is not None]
        if len(selected) == 1 and selected[0].mass != sel.mass:
            title += f" ({selected[0].mass:g})"
        if not selected:
            title += " (no chromatogram)"
        elif self.draw_options.integration.of_fit and not self.data.is_fitted(
            sel.measurement_id
        ):
            title = f"{title} (peaks not fitted)"
        self.title_label.setText(title)
        if self.show_info:
            self._update_info()
        else:
            self.info_label.setText("")
        if not selected:
            self.curves_changed.emit(None, [])
            return

        # main: the selected mass itself, else its largest measured mass, drawn on top
        main = next(
            (c for c in selected if c.mass == sel.mass),
            max(selected, key=lambda c: c.y.max()),
        )
        selected.remove(main)
        selected.insert(0, main)
        # "peaking here": in the range about to be shown, not in the previous view
        shown_range = view_range[0] if keep_range else self._x_range()
        overlay_masses = self._overlaid = self._overlay_masses(shown_range)
        frame = (
            self.data.chromatogram_frame(sel.measurement_id)
            if len(overlay_masses) > READ_ALL_ABOVE
            else None
        )
        overlays = [
            c for m in overlay_masses if (c := self._curve(m, frame)) is not None
        ]
        # the selected masses in color when several (thicker than the overlays)
        several = len(selected) > 1
        colors = overlay_colors(len(selected) * several + len(overlays))
        for i, curve in enumerate(selected):
            curve.color = colors[i] if several else "k"
            curve.width = 1.5 if several else 1
            curve.z = 1 if curve is main else 0
        for curve, color in zip(overlays, colors[len(selected) * several :]):
            curve.color = color
        self.instead_of_main = self._masses_instead_of_main()
        instead = [c for c in overlays if c.mass in self.instead_of_main]
        curves = selected + overlays
        show_legend = (
            len(curves) > 1 and len(curves) - (not several) <= MAX_LEGEND_ENTRIES
        )
        if not show_legend:  # no legend entry to show a hidden mass again
            self.overlays.show_all()

        peaks = self.data.peaks(sel.measurement_id)
        for curve in curves:
            item = draw_curve(self.plot, curve, style=self.draw_options.curve_style)
            self._curve_items.append(item)
            self._items_of_mass.setdefault(curve.mass, []).append(item)
            if show_legend:
                self.overlays.add_legend_entry(
                    self.legend, item, curve.mass, curve.label
                )
            # Fitted peaks of the overlaid masses, unless there are too many
            if (
                curve in overlays
                and curve not in instead  # annotated below
                and self.draw_options.integration == Integration.FIT_SHAPES
                and curve.mass is not TIC
                and show_legend
            ):
                with self._items_of(curve.mass):
                    self._add_all(
                        fit_fill_items(
                            curve.t, peaks[peaks["mass"] == curve.mass], curve.color
                        )
                    )
        labeled: set[int] = set()
        with self._items_of(main.mass):
            self._annotate(main.t, main.y, sel.mass, labeled=labeled)
        # the main mass has no peak of the compound: its peaks on the other masses
        # (each compound labeled once, on its most prominent mass)
        for curve in instead:
            with self._items_of(curve.mass):
                self._annotate(
                    curve.t, curve.y, curve.mass, color=curve.color, labeled=labeled
                )
        # the compounds without a peak on these masses (Compound labels)
        self._label_others(main, curves, labeled)
        self._apply_hidden()
        self._mark_target()
        if keep_range:
            self.plot.setRange(xRange=view_range[0], yRange=view_range[1], padding=0)
        else:
            # the range of all the selected masses (and of those drawn instead)
            self._set_range(selected + instead)
        self.curves_changed.emit(main, curves[1:])

    def _curve(self, mass, frame: pd.DataFrame | None = None) -> Curve | None:
        """The Curve of a chromatogram of the selected measurement (None: none); from
        ``frame`` (the whole file, to read many masses at once) if given."""
        mid = self.selection.measurement_id
        if frame is None:
            series = self.data.chromatogram(mid, mass)
            drawn = self.data.chromatogram_drawn(mid, mass)
        else:
            column = "tic" if mass is TIC else mass_column(mass)
            series = frame[column].dropna() if column in frame else None
            drawn = (
                None
                if series is None
                else self.data.chromatograms.to_draw(mid, frame[column])
            )
        if series is None or series.empty:
            return None
        return chromatogram_curve(series, drawn, mass)

    @contextmanager
    def _items_of(self, mass):
        """The annotations added in the block are items of ``mass`` (hidden with it)."""
        first = len(self._annotations)
        yield
        self._items_of_mass.setdefault(mass, []).extend(self._annotations[first:])

    def _clear(self) -> None:
        for item in self._annotations + self._curve_items:
            self.plot.removeItem(item)
        self._annotations = []
        self._curve_items = []
        self._items_of_mass = {}
        self.legend.clear()

    def _update_info(self) -> None:
        """The details of the selection (the items of ``chromatogram_info`` shown in the
        settings)."""
        sel = self.selection
        if sel.measurement_id is None:
            self.info_label.setText("")
            return
        integration = self.draw_options.shown_integration(
            self.data.is_fitted(sel.measurement_id)
        )
        shown = shown_items(settings_manager().settings.chromatogram_info)
        groups = info_lines(self.data, sel, integration, shown)
        self.info_label.setText(info_html(groups))

    def _on_settings_changed(self) -> None:
        if self.show_info and self.isVisible():
            self._update_info()

    def _mark_target(self) -> None:
        """Dashed line where the selected target is expected, and its identification
        window if it has one (GCwerks peakid)."""
        sel = self.selection
        if sel.target is None:
            return
        rt = self.data.expected_rt(sel.measurement_id, sel.target)
        if rt is None:
            return
        window = self.data.target_window(sel.measurement_id, sel.target)
        if window is not None:
            color = pg.mkColor(TARGET_COLOR)
            color.setAlpha(40)
            region = pg.LinearRegionItem(
                values=window,
                movable=False,
                brush=pg.mkBrush(color),
                pen=pg.mkPen(None),
            )
            region.setZValue(-10)
            self._add(region)
        line = pg.InfiniteLine(
            pos=rt,
            angle=90,
            pen=pg.mkPen(TARGET_COLOR, width=1, style=Qt.PenStyle.DashLine),
            label=f"{sel.target} expected",
            labelOpts={"position": 0.92, "color": TARGET_COLOR},
        )
        self._add(line)

    def _add(self, item) -> None:
        self.plot.addItem(item)
        self._annotations.append(item)

    def _add_all(self, items) -> None:
        for item in items:
            self._add(item)

    def _annotate(
        self,
        t: np.ndarray,
        y: np.ndarray,
        mass,
        color="k",
        labeled: set[int] | None = None,
    ) -> None:
        """Integration (``self.draw_options``; the fitted shapes filled in ``color``),
        apex marker and label of each peak at this mass.

        ``labeled``: the compounds already labeled on another mass, not labeled again
        (updated with those labeled here)."""
        sel = self.selection
        if mass is TIC:
            return
        peaks = self.data.peaks(sel.measurement_id)
        peaks = peaks[peaks["mass"] == mass]
        if peaks.empty:
            return
        names = self.data.compounds(sel.measurement_id)["main_name"]
        rt = peaks["rt_s"].to_numpy(dtype=float)
        y_apex = np.interp(rt, t, y)
        # Labels below the baseline, under the lowest signal near the peak if none is drawn
        y_label = lowest_near(t, y, rt)
        integration = self.draw_options.shown_integration(
            self.data.is_fitted(sel.measurement_id)
        )
        fitted = integration == Integration.FIT
        items, areas, y_base = integration_items(
            t, y, peaks, integration, selected=sel.compound_idxs, color=color
        )
        self._add_all(items)
        y_label = np.where(np.isfinite(y_base), y_base, y_label)

        # Invisible markers at the apex to select a compound by clicking on its peak
        compound_idxs = peaks["compound_idx"].fillna(NO_COMPOUND).to_numpy(dtype=int)
        apex = pg.ScatterPlotItem(
            rt,
            y_apex,
            data=compound_idxs,
            symbol="o",
            size=14,
            pen=None,
            brush=pg.mkBrush(0, 0, 0, 0),
            hoverable=True,
            hoverBrush=pg.mkBrush(0, 120, 255, 80),
            tip=lambda x, y, data: f"{peak_compound_label(names, data)}\nrt {x:.1f}",
        )
        apex.sigClicked.connect(self._on_apex_clicked)
        self._add(apex)

        if self.draw_options.labels is PeakLabels.NONE:
            return
        for i, p in enumerate(peaks.itertuples()):
            if labeled is not None and compound_idxs[i] != NO_COMPOUND:
                if compound_idxs[i] in labeled:
                    continue
                labeled.add(int(compound_idxs[i]))
            selected = compound_idxs[i] in sel.compound_idxs
            if fitted:
                lines = self._fit_label_lines(p, names, compound_idxs[i])
            else:
                lines = [
                    f"{p.rt_s:.1f}",
                    html.escape(peak_compound_label(names, compound_idxs[i])),
                    f"H = {p.height:.0f}",
                ]
                if integration != Integration.NONE:
                    lines.append(
                        "A = –" if np.isnan(areas[i]) else f"A = {areas[i]:.0f}"
                    )
            label = peak_label(lines, selected)
            self._select_on_click(label, compound_idxs[i])
            # centered below the apex drawn: of the fit when the fit is drawn
            x = p.fit_rt_s if fitted and np.isfinite(p.fit_rt_s) else rt[i]
            label.setPos(x, y_label[i])
            self._add(label)

    def _label_others(self, main: Curve, curves: list[Curve], labeled: set[int]):
        """Labels of the compounds not ``labeled`` (``other_compound_peaks``), with the
        mass of their peak, below the main mass at their rt, under the row of its labels
        (a click on the main mass there selects the compound); hidden with the mass of
        their peak, or with the main one."""
        sel = self.selection
        drawn = {c.mass for c in curves}
        peaks = other_compound_peaks(
            self.data.peaks(sel.measurement_id),
            labeled,
            drawn,
            self.draw_options.labels,
        )
        if peaks.empty:
            return
        names = self.data.compounds(sel.measurement_id)["main_name"]
        rt = peaks["rt_s"].to_numpy(dtype=float)
        compound_idxs = peaks["compound_idx"].to_numpy(dtype=int)
        y_label = lowest_near(main.t, main.y, rt)
        with self._items_of(main.mass):
            apex = pg.ScatterPlotItem(
                rt,
                np.interp(rt, main.t, main.y),
                data=compound_idxs,
                symbol="o",
                size=14,
                pen=None,
                brush=pg.mkBrush(0, 0, 0, 0),
                hoverable=True,
                hoverBrush=pg.mkBrush(0, 120, 255, 80),
                tip=lambda x, y, data: (
                    f"{peak_compound_label(names, data)}\nrt {x:.1f}"
                ),
            )
            apex.sigClicked.connect(self._on_apex_clicked)
            self._add(apex)
        for i, p in enumerate(peaks.itertuples()):
            mass = column_mass(f"{p.mass:g}")
            lines = [
                f"{p.rt_s:.1f}",
                html.escape(peak_compound_label(names, compound_idxs[i])),
                mass_label(mass),
            ]
            label = peak_label(
                lines,
                compound_idxs[i] in sel.compound_idxs,
                OTHER_MASS_LABEL_COLOR,
                lines_above=MAIN_LABEL_LINES + LABEL_GAP_LINES,
            )
            self._select_on_click(label, compound_idxs[i])
            label.setPos(rt[i], y_label[i])
            with self._items_of(mass if mass in drawn else main.mass):
                self._add(label)

    @staticmethod
    def _fit_label_lines(p, names, compound_idx: int) -> list[str]:
        """Label of a peak in the integration view: rt, compound, height and area of
        its fit (the other values: in the details of the panel)."""
        compound = html.escape(peak_compound_label(names, compound_idx))
        if pd.isna(p.fit_rt_s):
            return [f"{p.rt_s:.1f}", compound, f"H = {p.height:.0f}", "A = –"]
        area = f"A = {p.fit_area:.0f}"
        if np.isfinite(p.fit_area_u):
            area += f" ± {p.fit_area_u:.0f}"
        return [
            f"{p.fit_rt_s:.2f}",
            compound,
            f"H = {p.height:.0f}",
            area,
        ]

    def _on_apex_clicked(self, item, points, ev=None) -> None:
        if not len(points) or self.selection.measurement_id is None:
            return
        self._select_compound(int(points[0].data()))

    def _select_on_click(self, label, compound_idx: int) -> None:
        """A click on the label of a peak selects its compound."""
        label.sigClicked.connect(
            lambda _, compound_idx=int(compound_idx): self._select_compound(
                compound_idx
            )
        )

    def _select_compound(self, compound_idx: int) -> None:
        if compound_idx != NO_COMPOUND and self.selection.measurement_id is not None:
            self.selection.select_compound(self.selection.measurement_id, compound_idx)

    def _compound_peaks(self) -> pd.DataFrame | None:
        sel = self.selection
        if sel.compound_idx is None:
            return None
        return self.data.compound_peaks(sel.measurement_id, sel.compound_idxs)

    def _x_range(self) -> tuple[float, float]:
        """The rt range of the selection (``rt_range``; the whole run: infinite)."""
        sel = self.selection
        x_range = (
            None
            if sel.rt is None
            else rt_range(self._compound_peaks(), self.draw_options.rt_window, sel.rt)
        )
        return (-np.inf, np.inf) if x_range is None else x_range

    def _set_range(self, curves: list[Curve]) -> None:
        """The range of the curves: around the selected compound, zoomed on its peaks on
        them (the whole chromatogram without one)."""
        sel = self.selection
        t = np.concatenate([c.t for c in curves])
        order = np.argsort(t, kind="stable")
        t, y = t[order], np.concatenate([c.y for c in curves])[order]
        peaks = self._compound_peaks()
        x_range = self._x_range()
        if not np.isfinite(x_range).all():
            # the whole chromatogram: from the data, not autoRange (the curves are
            # clipped to the view, their bounds would be those of the previous view)
            bottom, top = float(np.min(y)), float(np.max(y))
            span = max(top - bottom, 1.0)
            self.plot.setXRange(float(np.min(t)), float(np.max(t)), padding=0.02)
            self.plot.setYRange(bottom - 0.02 * span, top + 0.05 * span, padding=0)
            return
        x0, x1 = x_range
        mask = (t >= x0) & (t <= x1)
        if not mask.any():
            self.plot.setXRange(x0, x1, padding=0)
            return
        bottom, top = float(y[mask].min()), float(y[mask].max())

        # Target not found: zoom on the signal close to where it is expected
        if sel.compound_idx is None and sel.target is not None:
            near = mask & (np.abs(t - sel.rt) <= TARGET_HALF_WINDOW)
            if near.any():
                top = float(y[near].max())

        # Zoom on the selected compounds' peaks on these curves, if any in the range
        # (not when it is around another rt: a time typed)
        if peaks is not None and sel.mass is not TIC:
            in_range = peaks[peaks["rt_s"].between(x0, x1)]
            apexes = [
                float(np.interp(on["rt_s"], c.t, c.y).max())
                for c in curves
                if c.mass is not TIC
                and not (on := in_range[in_range["mass"] == c.mass]).empty
            ]
            if apexes:
                top = bottom + Y_ZOOM * (max(apexes) - bottom)

        span = max(top - bottom, 1.0)
        self.plot.setXRange(x0, x1, padding=0)
        self.plot.setYRange(bottom - 0.35 * span, top + 0.05 * span, padding=0)
