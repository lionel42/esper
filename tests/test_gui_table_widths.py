"""The stretched column of a table panel (the names): at least as wide as its longest
text, and the width left by the others."""

from __future__ import annotations

import os

import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")

from esper.gui.panels.table import (  # noqa: E402
    MAX_STRETCH_CONTENT_WIDTH,
    Column,
    TablePanel,
)

NAMES = ["CFC-12", "1,1,2-trichlorotrifluoroethane", "#12"]


class _Selection(QtCore.QObject):
    changed = QtCore.Signal(set)


class _Panel(TablePanel):
    columns = [
        Column("idx", "#", "{:d}"),
        Column("name", "name", stretch=True),
        Column("spectrum", "spectrum"),
    ]
    names = NAMES

    def load(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "idx": range(len(self.names)),
                "name": self.names,
                "spectrum": ["nist_" + "x" * 30] * len(self.names),
            }
        )

    def current_key(self):
        return None

    def select(self, key) -> None:
        pass


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _shown(app, panel, width):
    panel.resize(width, 300)
    panel.show()
    for _ in range(3):
        app.processEvents()
    table = panel.table
    return [table.columnWidth(i) for i in range(3)], table.viewport().width()


def test_names_not_cut_in_a_narrow_table(app):
    """Narrow: the name column keeps its longest name, the others scroll."""
    panel = _Panel(None, _Selection())
    panel.redraw()
    (_, name, _), _ = _shown(app, panel, 200)
    longest = panel.table.fontMetrics().horizontalAdvance(max(NAMES, key=len))
    assert name >= longest
    panel.deleteLater()


def test_names_take_the_width_left(app):
    """Wide: the name column takes all the width the others leave."""
    panel = _Panel(None, _Selection())
    panel.redraw()
    widths, viewport = _shown(app, panel, 1200)
    assert sum(widths) == viewport and widths[1] > 400
    # another column made wider by the user: the names give the width back
    panel.table.setColumnWidth(2, widths[2] + 50)
    app.processEvents()
    assert panel.table.columnWidth(1) == widths[1] - 50
    panel.deleteLater()


def test_very_long_names_capped(app):
    panel = _Panel(None, _Selection())
    panel.names = ["x" * 500]
    panel.redraw()
    (_, name, _), _ = _shown(app, panel, 200)
    assert name == MAX_STRETCH_CONTENT_WIDTH
    panel.deleteLater()
