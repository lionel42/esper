"""Helpers to build the plots of the panels consistently."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal

from esper.gui.settings import CurveStyle
from esper.gui.style import CROSS, HOVER_LABEL_FILL

# Fixed width so that stacked plots stay aligned
LEFT_AXIS_WIDTH = 75
# z of a HoverText under the mouse
HOVER_Z = 100


def make_plot() -> pg.PlotWidget:
    plot = pg.PlotWidget()
    plot.getAxis("left").setWidth(LEFT_AXIS_WIDTH)
    for axis in ("bottom", "left"):
        plot.getAxis(axis).enableAutoSIPrefix(False)
    return plot


def make_highlight() -> pg.ScatterPlotItem:
    """Large cyan cross marking the selected point."""
    item = pg.ScatterPlotItem(
        symbol=CROSS, size=50, pen=pg.mkPen("c", width=2), brush=None
    )
    item.setZValue(10)
    return item


# Size of the symbols of a curve drawn as points or crosses [px]
POINT_SIZE = 3
CROSS_SIZE = 6


def curve_style(color, width: float = 1, style=CurveStyle.LINES) -> dict:
    """The options of a PlotDataItem drawn as ``style``: lines, or each value as a point
    or a cross."""
    if style == CurveStyle.POINTS:
        return dict(
            pen=None,
            symbol="o",
            symbolSize=POINT_SIZE,
            symbolPen=None,
            symbolBrush=pg.mkBrush(color),
        )
    if style == CurveStyle.CROSSES:
        return dict(
            pen=None,
            symbol="x",
            symbolSize=CROSS_SIZE,
            symbolPen=pg.mkPen(color, width=width),
            symbolBrush=None,
        )
    return dict(pen=pg.mkPen(color, width=width), symbol=None)


def add_curve(
    plot: pg.PlotWidget,
    t,
    y,
    color,
    z: float = -1,
    width: float = 1,
    style: CurveStyle = CurveStyle.LINES,
) -> pg.PlotDataItem:
    """A curve (``style``: see ``curve_style``)."""
    # connect "finite": NaN breaks the curve (gaps of chromatogram_store.with_breaks)
    item = plot.plot(t, y, connect="finite", **curve_style(color, width, style))
    # Only once in the plot: pyqtgraph fails if set before
    item.setClipToView(True)
    item.setDownsampling(auto=True, method="peak")
    item.setZValue(z)
    return item


def set_x_axis(plot: pg.PlotWidget, time: bool) -> None:
    """Date x axis for acquisition times, plain axis otherwise."""
    set_time_axis(plot, "bottom", time)


def set_time_axis(plot: pg.PlotWidget, side: str, time: bool) -> None:
    """Date axis (``side``: bottom, left) for times, plain axis otherwise.

    Replaced only when the kind changes: a new axis shows 0-1 until the view range changes.
    """
    if isinstance(plot.getAxis(side), pg.DateAxisItem) == time:
        return
    axis = pg.DateAxisItem(orientation=side, utcOffset=0) if time else pg.AxisItem(side)
    plot.setAxisItems({side: axis})


def time_values(df: pd.DataFrame, column: str = "acq_datetime") -> np.ndarray:
    """A time column (default: the acquisition time) as seconds since epoch, for a
    DateAxisItem."""
    times = df[column].to_numpy(dtype="datetime64[ns]")
    return (times - np.datetime64(0, "ns")) / np.timedelta64(1, "s")


class HoverText(pg.TextItem):
    """A TextItem brought to the front, in bold on an opaque background, while the mouse
    is over it, to read it among overlapping ones; ``sigClicked`` on a left click on it
    then."""

    sigClicked = Signal(object)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._z_behind: float | None = None  # its z when in front

    def hoverEvent(self, ev) -> None:
        # the event goes to every item under the mouse, the topmost first: only the
        # first label comes to the front (and gets the click)
        front = not ev.isExit() and not getattr(ev, "label_in_front", False)
        if front:
            ev.label_in_front = True
            ev.acceptClicks(Qt.MouseButton.LeftButton)
        self.set_front(front)

    def mouseClickEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            self.sigClicked.emit(self)

    def set_front(self, front: bool) -> None:
        if front == (self._z_behind is not None):
            return
        if front:
            self._z_behind = self.zValue()
            self.setZValue(HOVER_Z)
            self.fill = pg.mkBrush(HOVER_LABEL_FILL)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setZValue(self._z_behind)
            self._z_behind = None
            self.fill = pg.mkBrush(None)
            self.unsetCursor()
        # bold where the html sets no weight
        font = self.textItem.font()
        font.setBold(front)
        self.textItem.setFont(font)
        fit_text_width(self)
        self.update()


def fit_text_width(item: pg.TextItem) -> None:
    """The text width of ``item``: the widest of its lines (see ``centered_text``)."""
    item.textItem.setTextWidth(-1)
    item.textItem.setTextWidth(item.textItem.document().idealWidth())
    item.updateTextPos()


def centered_text(html: str, anchor=(0.5, 0), hover: bool = False) -> pg.TextItem:
    """A TextItem of several lines of ``html``, each line centered: Qt centers the lines
    (text-align) only in a fixed text width, the widest of them. ``hover``: a
    HoverText."""
    item = (HoverText if hover else pg.TextItem)(
        html=f'<div style="text-align:center">{html}</div>', anchor=anchor
    )
    fit_text_width(item)
    return item
