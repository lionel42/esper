"""Plot items of the peaks in a chromatogram: integrations and fitted peak shapes.

The functions return the items; the panel adds them to its plot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt

from esper.fitting import peak_baseline, peak_shape
from esper.gui.settings import Integration
from esper.integration import integration_bounds, peak_area

# Fitted peaks: drawn where above this fraction of their height, filled with this
# opacity (0-255; peaks of the selected compounds: FIT_ALPHA_SELECTED)
FIT_VISIBLE = 1e-3
FIT_ALPHA = 40
FIT_ALPHA_SELECTED = 90
# Integration view: bases of a fitted peak where it falls to this fraction of its height
FIT_BASE_FRACTION = 0.01
INTEGRATION_COLOR = "#c80000"
# Sum of the fitted peaks of a group of overlapping peaks, on their background
SUM_COLOR = "#7b1fa2"
# Integration of the extraction (ips)
IPS_COLOR = "r"
# Peak labels without a baseline: below the lowest signal within this of the apex [s]
LABEL_HALF_WINDOW = 5.0


def pairs(a0, a1) -> np.ndarray:
    """Points of segments (a0[i], a1[i]), for ``connect="pairs"``."""
    return np.column_stack([a0, a1]).ravel()


def fitted_shapes(t: np.ndarray, peaks, fraction: float):
    """(peak, slice of t, shape above the baseline) of the fitted peaks of one mass,
    where the shape is above ``fraction`` of its height."""
    fitted = peaks[peaks["fit_rt_s"].notna() & (peaks["fit_height"] > 0)]
    for p in fitted.itertuples():
        shape = peak_shape(t, p)
        inside = np.flatnonzero(shape > fraction * p.fit_height)
        if len(inside) < 2:
            continue
        part = slice(inside[0], inside[-1] + 1)
        yield p, part, shape[part]


def lowest_near(t: np.ndarray, y: np.ndarray, rt: np.ndarray) -> np.ndarray:
    """Lowest signal within LABEL_HALF_WINDOW of each rt (the signal at rt if no sample is)."""
    out = np.interp(rt, t, y)
    for i, r in enumerate(rt):
        near = y[(t >= r - LABEL_HALF_WINDOW) & (t <= r + LABEL_HALF_WINDOW)]
        if len(near):
            out[i] = near.min()
    return out


def integration_marks(start, stop, y_start, y_stop, rt, y_base, y_apex, color) -> list:
    """Baseline of each peak (start to stop), its bounds ("|") and a line from the
    baseline to the apex."""
    return [
        pg.PlotDataItem(
            pairs(start, stop),
            pairs(y_start, y_stop),
            connect="pairs",
            pen=pg.mkPen(color, width=1),
        ),
        pg.PlotDataItem(
            pairs(rt, rt),
            pairs(y_base, y_apex),
            connect="pairs",
            pen=pg.mkPen("k", width=0.5),
        ),
        pg.ScatterPlotItem(
            np.concatenate([start, stop]),
            np.concatenate([y_start, y_stop]),
            symbol="|",
            size=20,
            pen=pg.mkPen(color, width=1.5),
        ),
    ]


def fit_integration_items(t: np.ndarray, peaks) -> list:
    """Outline, bases, baseline and apex line of the fitted peaks of one mass."""
    items = []
    starts, stops, start_bases, stop_bases, bases, rts, tops = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for p, part, shape in fitted_shapes(t, peaks, FIT_BASE_FRACTION):
        base = peak_baseline(t[part], p)
        starts.append(t[part][0])
        stops.append(t[part][-1])
        start_bases.append(base[0])
        stop_bases.append(base[-1])
        bases.append(p.fit_baseline)
        rts.append(p.fit_rt_s)
        tops.append(p.fit_baseline + p.fit_height)
        outline = pg.PlotCurveItem(
            t[part],
            base + shape,
            pen=pg.mkPen(INTEGRATION_COLOR, width=1, style=Qt.PenStyle.DashLine),
        )
        outline.setZValue(-1)
        items.append(outline)
    if starts:
        items += integration_marks(
            starts, stops, start_bases, stop_bases, rts, bases, tops, INTEGRATION_COLOR
        )
    return items


def fit_sum_items(t: np.ndarray, peaks, color=SUM_COLOR) -> list:
    """The sum of the fitted peaks of one mass on their background, where two or more
    overlap (where their shapes are above ``FIT_VISIBLE`` of their height): one curve
    per group of overlapping peaks. The background at each time is the one of the
    nearest apex (each peak has the background of its group at its apex)."""
    shapes = sorted(fitted_shapes(t, peaks, FIT_VISIBLE), key=lambda s: s[1].start)
    groups: list[list] = []
    for shape in shapes:
        if groups and shape[1].start < max(s[1].stop for s in groups[-1]):
            groups[-1].append(shape)
        else:
            groups.append([shape])
    items = []
    for group in groups:
        if len(group) < 2:
            continue
        lo = min(part.start for _, part, _ in group)
        hi = max(part.stop for _, part, _ in group)
        tt = t[lo:hi]
        total = np.zeros(len(tt))
        for _, part, shape in group:
            total[part.start - lo : part.stop - lo] += shape
        rts = np.array([p.fit_rt_s for p, _, _ in group])
        bases = np.array([peak_baseline(tt, p) for p, _, _ in group])
        nearest = np.abs(tt[:, None] - rts[None, :]).argmin(axis=1)
        base = bases[nearest, np.arange(len(tt))]
        curve = pg.PlotCurveItem(tt, base + total, pen=pg.mkPen(color, width=1.5))
        curve.setZValue(-1)
        items.append(curve)
    return items


def ips_items(
    t: np.ndarray, y: np.ndarray, peaks
) -> tuple[list, np.ndarray, np.ndarray]:
    """Integration of the peaks with ips (straight baseline between their bounds).

    Returns the items, the areas and the baselines below the apex (NaN without ips).
    """
    rt = peaks["rt_s"].to_numpy(dtype=float)
    start, stop = integration_bounds(peaks)
    valid = np.isfinite(start) & np.isfinite(stop)
    areas = np.full(len(peaks), np.nan)
    y_base = np.full(len(peaks), np.nan)
    if not valid.any():
        return [], areas, y_base
    rt, start, stop = rt[valid], start[valid], stop[valid]
    y_start, y_stop, y_apex = (
        np.interp(start, t, y),
        np.interp(stop, t, y),
        np.interp(rt, t, y),
    )
    y_base[valid] = y_start + (y_stop - y_start) * (rt - start) / np.where(
        stop > start, stop - start, 1
    )
    areas[valid] = [peak_area(t, y, a, b) for a, b in zip(start, stop)]
    items = integration_marks(
        start, stop, y_start, y_stop, rt, y_base[valid], y_apex, IPS_COLOR
    )
    return items, areas, y_base


def fit_fill_items(t: np.ndarray, peaks, color, selected=()) -> list:
    """Fitted peaks of one mass, filled between the baseline and the peak, in the
    color of the mass (more opaque for the ``selected`` compounds)."""
    items = []
    for p, part, shape in fitted_shapes(t, peaks, FIT_VISIBLE):
        tt = t[part]
        base = peak_baseline(tt, p)
        alpha = (
            FIT_ALPHA_SELECTED
            if not pd.isna(p.compound_idx) and p.compound_idx in selected
            else FIT_ALPHA
        )
        fill_color = pg.mkColor(color)
        fill_color.setAlpha(alpha)
        lower = pg.PlotCurveItem(tt, base)
        upper = pg.PlotCurveItem(tt, base + shape, pen=pg.mkPen(color, width=1))
        fill = pg.FillBetweenItem(lower, upper, brush=pg.mkBrush(fill_color))
        for item in (fill, upper):
            item.setZValue(-2)
            items.append(item)
    return items


def integration_items(
    t: np.ndarray,
    y: np.ndarray,
    peaks,
    integration: Integration,
    selected=(),
    color="k",
) -> tuple[list, np.ndarray, np.ndarray]:
    """Items of the peaks of one mass in an integration view (the fitted shapes filled
    in ``color``).

    Returns the items, the areas and the baselines below the apex (NaN where none).
    """
    if integration == Integration.EXTRACTION:
        return ips_items(t, y, peaks)
    if integration == Integration.FIT:
        items = fit_integration_items(t, peaks) + fit_sum_items(t, peaks)
    elif integration == Integration.FIT_SHAPES:
        items = fit_fill_items(t, peaks, color, selected=selected) + fit_sum_items(
            t, peaks
        )
    else:
        nan = np.full(len(peaks), np.nan)
        return [], nan, nan.copy()
    return (
        items,
        peaks["fit_area"].to_numpy(dtype=float),
        peaks["fit_baseline"].to_numpy(dtype=float),
    )
