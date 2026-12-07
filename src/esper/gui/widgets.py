"""Small reusable widgets."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QAction, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QCompleter,
    QHBoxLayout,
    QLabel,
    QMenu,
    QToolButton,
    QWidget,
    QWidgetAction,
)

from esper.gui.style import funnel_icon


class FilterButton(QToolButton):
    """A funnel button whose menu holds checkboxes, each one a filter (``checks``, by
    key; checkboxes keep the menu open to check several). ``changed`` is emitted when
    one is toggled. With filters checked, the funnel takes the highlight color and
    their number, and its tooltip names them."""

    changed = Signal()

    def __init__(
        self, filters: list[tuple[str, str, str]], title: str = "Show only", parent=None
    ) -> None:
        """``filters``: (key, label, tooltip) of each checkbox, in the order of the menu."""
        super().__init__(parent)
        self.setAutoRaise(True)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        menu = QMenu(self)
        menu.addAction(title).setEnabled(False)
        self.checks: dict[str, QCheckBox] = {}
        for key, label, tooltip in filters:
            check = QCheckBox(label, menu)
            check.setToolTip(tooltip)
            check.setStyleSheet("QCheckBox { padding: 3px 12px; }")
            check.toggled.connect(self._on_toggled)
            action = QWidgetAction(menu)
            action.setDefaultWidget(check)
            menu.addAction(action)
            self.checks[key] = check
        self.setMenu(menu)
        self._update()

    def checked(self) -> list[str]:
        """Keys of the checked filters, in the order of the menu."""
        return [key for key, check in self.checks.items() if check.isChecked()]

    def _on_toggled(self, _) -> None:
        self._update()
        self.changed.emit()

    def _update(self) -> None:
        on = [check.text() for check in self.checks.values() if check.isChecked()]
        role = QPalette.ColorRole.Highlight if on else QPalette.ColorRole.ButtonText
        self.setIcon(funnel_icon(self.palette().color(role)))
        self.setText(str(len(on)) if on else "")
        self.setToolTip(f"Showing only: {', '.join(on)}" if on else "Filter the rows")


class StepCombo(QWidget):
    """Label, combobox and up/down buttons to step through the items.

    ``selected`` is emitted with the data of the chosen item, ``text_entered``
    when typed text does not match any item. With ``menu_items`` set, a right click
    lists those items above the edit actions (choosing one emits ``selected``).
    """

    selected = Signal(object)
    text_entered = Signal(str)

    def __init__(
        self, label: str, editable: bool = True, min_width: int = 120, parent=None
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        # Title and (text, data) of the items of the right click menu, asked when shown
        self.menu_title = ""
        self.menu_items: Callable[[], list[tuple[str, object]]] | None = None

        self.combo = QComboBox(self)
        self.combo.setEditable(editable)
        self.combo.setMinimumWidth(min_width)
        self.combo.setMaxVisibleItems(30)
        self.combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        if editable:
            self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            completer = self.combo.completer()
            completer.setFilterMode(Qt.MatchFlag.MatchContains)
            completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
            completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            self.combo.lineEdit().returnPressed.connect(self._on_return)
        self.combo.activated.connect(self._on_activated)
        # the line edit of an editable combo has its own menu: replaced by ours
        for widget in filter(None, [self.combo, self.combo.lineEdit()]):
            widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            widget.customContextMenuRequested.connect(
                lambda pos, w=widget: self._show_menu(w, pos)
            )

        up = QToolButton(self)
        up.setArrowType(Qt.ArrowType.UpArrow)
        up.clicked.connect(lambda: self.step(-1))
        down = QToolButton(self)
        down.setArrowType(Qt.ArrowType.DownArrow)
        down.clicked.connect(lambda: self.step(1))

        layout.addWidget(QLabel(label, self))
        layout.addWidget(self.combo, 1)
        layout.addWidget(up)
        layout.addWidget(down)

    def set_items(self, items: list[tuple[str, object]], current=None) -> None:
        self.combo.blockSignals(True)
        self.combo.clear()
        for text, data in items:
            self.combo.addItem(text, data)
        self.combo.blockSignals(False)
        self.set_current(current)

    def set_current(self, data, text: str | None = None) -> None:
        """Select the item with that data, or show ``text`` if there is none."""
        self.combo.blockSignals(True)
        index = self.find(data)
        self.combo.setCurrentIndex(index)
        if index < 0 and self.combo.isEditable():
            self.combo.setEditText(text or "")
        self.combo.blockSignals(False)

    def find(self, data) -> int:
        for i in range(self.combo.count()):
            if self.combo.itemData(i) == data:
                return i
        return -1

    def step(self, delta: int) -> None:
        if self.combo.count() == 0:
            return
        index = self.combo.currentIndex()
        index = 0 if index < 0 else min(max(index + delta, 0), self.combo.count() - 1)
        self.combo.setCurrentIndex(index)
        self.selected.emit(self.combo.itemData(index))

    def _on_activated(self, index: int) -> None:
        self.selected.emit(self.combo.itemData(index))

    def context_menu(self) -> QMenu:
        """The right click menu: ``menu_items`` under ``menu_title``, above the edit
        actions of the text (editable combo)."""
        line_edit = self.combo.lineEdit()
        menu = line_edit.createStandardContextMenu() if line_edit else QMenu(self)
        if self.menu_items is None:
            return menu
        actions = []
        if self.menu_title:
            actions.append(QAction(self.menu_title, menu, enabled=False))
        for text, data in self.menu_items() or [("none", None)]:
            action = QAction(text, menu, enabled=data is not None)
            action.triggered.connect(lambda _=False, d=data: self.selected.emit(d))
            actions.append(action)
        first = menu.actions()[0] if menu.actions() else None
        menu.insertActions(first, actions)
        if first is not None:
            menu.insertSeparator(first)
        return menu

    def _show_menu(self, widget: QWidget, pos: QPoint) -> None:
        menu = self.context_menu()
        if menu.actions():
            menu.exec(widget.mapToGlobal(pos))
        menu.deleteLater()

    def _on_return(self) -> None:
        text = self.combo.currentText().strip()
        if self.combo.findText(text) < 0:
            self.text_entered.emit(text)


# Item of the runtype boxes: all the run types
ALL = "all"


class RuntypeBox(StepCombo):
    """Run type filter of the plots across the measurements: ``ALL`` or a sample type."""

    def __init__(self, parent=None) -> None:
        super().__init__("Runtype:", editable=False, min_width=90, parent=parent)

    def fill(self, sample_types: list[str], current: str = ALL) -> None:
        self.set_items([(ALL, ALL)] + [(t, t) for t in sample_types], current)
