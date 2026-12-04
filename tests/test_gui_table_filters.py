"""The checkboxes of the table panels that keep only some rows (``RowFilter``)."""

from __future__ import annotations

import os

import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")

from esper.gui.panels.table import Column, RowFilter, TablePanel  # noqa: E402


class _Selection(QtCore.QObject):
    changed = QtCore.Signal(set)


class _Panel(TablePanel):
    columns = [Column("name", "name")]
    filters = [
        RowFilter("valid", "Valid"),
        RowFilter("is_ref", "References"),
    ]

    def load(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "name": ["a", "b", "c", "d"],
                "valid": [1, 1, 0, None],  # missing: not kept
                "is_ref": [True, False, True, True],
            }
        )

    def current_key(self):
        return None

    def select(self, key) -> None:
        pass


@pytest.fixture
def panel():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = _Panel(None, _Selection())
    panel.redraw()
    yield panel
    panel.deleteLater()


def _shown(panel) -> list[str]:
    return list(panel.model._df["name"])


def test_filters_make_checkboxes_in_order(panel):
    assert list(panel.filter_checks) == ["valid", "is_ref"]
    assert panel.filter_checks["valid"].text() == "Valid"
    assert not any(c.isChecked() for c in panel.filter_checks.values())
    assert _shown(panel) == ["a", "b", "c", "d"]


def test_checked_filters_combine(panel):
    panel.filter_checks["valid"].setChecked(True)
    assert _shown(panel) == ["a", "b"]
    panel.filter_checks["is_ref"].setChecked(True)
    assert _shown(panel) == ["a"]
    assert panel.count_label.text() == "1 / 4"
    panel.filter_checks["valid"].setChecked(False)
    assert _shown(panel) == ["a", "c", "d"]


def test_filter_of_empty_frame_without_its_column(panel):
    """A panel without a run loads no rows and none of the filtered columns."""
    panel.load = lambda: pd.DataFrame(columns=["name"])
    panel.filter_checks["valid"].setChecked(True)
    panel.redraw()
    assert _shown(panel) == []


def test_filter_button_shows_the_checked_filters(panel):
    button = panel.filter_button
    assert button.text() == "" and button.toolTip() == "Filter the rows"
    panel.filter_checks["is_ref"].setChecked(True)
    panel.filter_checks["valid"].setChecked(True)
    assert button.checked() == ["valid", "is_ref"]
    assert button.text() == "2"
    assert button.toolTip() == "Showing only: Valid, References"


def test_panel_without_filters_has_no_button():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    class Plain(_Panel):
        filters = []

    panel = Plain(None, _Selection())
    panel.redraw()
    assert panel.filter_checks == {} and not hasattr(panel, "filter_button")
    assert _shown(panel) == ["a", "b", "c", "d"]
    panel.deleteLater()
