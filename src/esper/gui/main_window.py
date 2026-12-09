"""Main window of the esper GUI."""

from __future__ import annotations

import os
import sqlite3
import sys
from dataclasses import replace
from importlib import resources
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QWidget,
)

from esper import __version__, db
from esper.gui.data import EsperData
from esper.gui.data_dir_dialog import DataDirDialog, copy_path, show_in_file_manager
from esper.gui.library_loader import library_loader
from esper.gui.links import LinkServer, apply_link, send_to_running
from esper.gui.open_dialog import OpenDataDialog, ask_data_dir, is_data_dir
from esper.gui.selection import Selection
from esper.gui.settings import settings_manager
from esper.gui.views.base import BaseView
from esper.gui.views.chromatograms import ChromatogramsView
from esper.gui.views.mass_cal import MassCalView
from esper.gui.views.results import ResultsView
from esper.gui.views.search import SearchView
from esper.link import Link, LinkError, parse_link

# Tabs, in order; the first one shows the chromatogram of the selection
VIEWS: list[type[BaseView]] = [ChromatogramsView, ResultsView, SearchView, MassCalView]
# A link received while a dialog is open: tried again every [ms]
LINK_RETRY_MS = 500
# The mouse buttons going back and forward through the selections
NAVIGATION_BUTTONS = (Qt.MouseButton.BackButton, Qt.MouseButton.ForwardButton)


class MainWindow(QMainWindow):
    def __init__(self, data_dir: Path | None = None) -> None:
        super().__init__()
        self.data: EsperData | None = None
        self.selection: Selection | None = None
        # A link received while a dialog is open, opened when it is closed
        self._pending_link: str | None = None
        self._link_timer = QTimer(self, interval=LINK_RETRY_MS)
        self._link_timer.timeout.connect(self._open_pending_link)
        self.setWindowTitle("esper")
        self.resize(1350, 900)

        self.stack = QStackedWidget(self)
        self.setCentralWidget(self.stack)
        self._build_menus()
        self._build_statusbar()
        # the back and forward buttons of the mouse, over any widget (eventFilter)
        QApplication.instance().installEventFilter(self)

        if data_dir is not None:
            self.open_data(data_dir)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_action = QAction(
            "&Open data directory…", self, shortcut=QKeySequence.StandardKey.Open
        )
        open_action.triggered.connect(self._ask_data_dir)
        file_menu.addAction(open_action)
        self.recent_menu = file_menu.addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        # The open data directory (enabled by open_data)
        self.data_dir_menu = file_menu.addMenu("&Data directory")
        self.data_dir_menu.setEnabled(False)
        info_action = self.data_dir_menu.addAction("&Info…")
        info_action.triggered.connect(self._show_data_dir_info)
        copy_action = self.data_dir_menu.addAction("&Copy path")
        copy_action.triggered.connect(self._copy_data_dir)
        show_action = self.data_dir_menu.addAction("&Show in file manager")
        show_action.triggered.connect(lambda: show_in_file_manager(self.data.data_dir))
        file_menu.addSeparator()
        settings_action = QAction("&Settings…", self, shortcut=QKeySequence("Ctrl+,"))
        settings_action.triggered.connect(self._open_settings)
        file_menu.addAction(settings_action)
        quit_action = QAction("&Quit", self, shortcut=QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # Panels of the current view, filled by show_view
        self.view_menu = self.menuBar().addMenu("&View")
        self._fill_view_menu()

        # Switch views with Ctrl+1, Ctrl+2, ...
        for i in range(len(VIEWS)):
            action = QAction(self, shortcut=QKeySequence(f"Ctrl+{i + 1}"))
            action.triggered.connect(lambda _=False, i=i: self.show_view(i))
            self.addAction(action)
        # Back to what was selected before (and forward again), also with the mouse
        # (not the platform's StandardKey.Back: it may hold Backspace)
        for keys, step in (
            (("Alt+Left", "Back"), self.go_back),
            (("Alt+Right", "Forward"), self.go_forward),
        ):
            action = QAction(self)
            action.setShortcuts([QKeySequence(key) for key in keys])
            action.triggered.connect(step)
            self.addAction(action)

        help_menu = self.menuBar().addMenu("&Help")
        about = QAction("&About", self)
        about.triggered.connect(
            lambda: QMessageBox.about(
                self, "esper", f"esper {__version__}\nPeaks extracted by alpinac."
            )
        )
        help_menu.addAction(about)

    def _fill_view_menu(self) -> None:
        self.view_menu.clear()
        view = self.stack.currentWidget()
        actions = view.panel_actions() if view is not None else []
        for action in actions:
            self.view_menu.addAction(action)
        if not actions:
            empty = self.view_menu.addAction("No panels for this view")
            empty.setEnabled(False)

    def _build_statusbar(self) -> None:
        self.status_label = QLabel()
        self.statusBar().addWidget(self.status_label, 1)
        # Background reading of the spectral libraries
        self.library_progress = QProgressBar()
        self.library_progress.setMaximumWidth(260)
        self.library_progress.setFormat("%v / %m")
        self.library_progress.hide()
        self.library_label = QLabel()
        self.library_label.hide()
        self.statusBar().addPermanentWidget(self.library_label)
        self.statusBar().addPermanentWidget(self.library_progress)
        loader = library_loader()
        loader.progress.connect(self._on_library_progress)
        loader.busy.connect(self._on_library_busy)

        self.view_buttons = QButtonGroup(self)
        for i, view_class in enumerate(VIEWS):
            button = QPushButton(view_class.title)
            button.setCheckable(True)
            button.setFlat(True)
            self.view_buttons.addButton(button, i)
            self.statusBar().addPermanentWidget(button)
        self.view_buttons.idClicked.connect(self.show_view)

    def _on_library_progress(self, library: str, done: int, total: int) -> None:
        self.library_label.setText(f"Loading library {library}")
        self.library_progress.setMaximum(total)
        self.library_progress.setValue(done)

    def _on_library_busy(self, busy: bool) -> None:
        self.library_label.setVisible(busy)
        self.library_progress.setVisible(busy)
        if busy:
            self.library_label.setText("Loading libraries")
            self.library_progress.setValue(0)

    def _open_settings(self) -> None:
        from esper.gui.settings_dialog import SettingsDialog

        SettingsDialog(self).exec()

    def _ask_data_dir(self) -> None:
        path = ask_data_dir(self, "Open esper data directory")
        if path is not None:
            self.open_data(path)

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = settings_manager().settings.recent_data_dirs
        for path in recent:
            action = self.recent_menu.addAction(path)
            action.setEnabled(is_data_dir(Path(path)))
            action.triggered.connect(lambda _=False, p=path: self.open_data(Path(p)))
        if not recent:
            self.recent_menu.addAction("No recent data directory").setEnabled(False)

    def choose_data_dir(self) -> bool:
        """Ask which data directory to open (recent ones or browse); False if cancelled."""
        dialog = OpenDataDialog(self)
        if dialog.exec() and dialog.data_dir is not None:
            self.open_data(dialog.data_dir)
            return self.data is not None
        return False

    def open_data(self, data_dir: Path) -> bool:
        """Open a data directory; False (and the one open kept) if it cannot be."""
        try:
            data = EsperData(data_dir)
        except (OSError, ValueError, sqlite3.Error, db.SchemaVersionError) as e:
            QMessageBox.critical(self, "esper", f"Cannot open {data_dir}: {e}")
            return False

        while self.stack.count():
            widget = self.stack.widget(0)
            self.stack.removeWidget(widget)
            widget.deleteLater()
        if self.data is not None:
            self.data.close()
        settings_manager().remember_data_dir(data_dir)

        self.data = data
        self.selection = Selection(data)
        self.selection.changed.connect(self._update_status)
        self.views: list[BaseView] = []
        for view_class in VIEWS:
            view = view_class(data, self.selection)
            view.open_chromatogram.connect(lambda: self.show_view(0))
            self.stack.addWidget(view)
            self.views.append(view)
        self.setWindowTitle(f"esper - {data_dir}")
        self.data_dir_menu.setEnabled(True)

        if not data.measurements.empty:
            self.selection.select_measurement(int(data.measurements.index[-1]))
        self.show_view(0)
        return True

    def open_link_url(self, url: str) -> None:
        """Open an ``esper://`` link (received from another ``esper gui``); when a
        dialog is open (an edit, a refit running), once it is closed: the link may open
        another data directory, closing the data the dialog uses."""
        if QApplication.activeModalWidget() is not None:
            self._pending_link = url  # the last one
            self._link_timer.start()
            self.statusBar().showMessage(
                "Link received: shown when the dialog is closed", 5000
            )
            return
        try:
            link = parse_link(url)
        except LinkError as e:
            QMessageBox.warning(self, "esper", str(e))
            return
        self.open_link(link)

    def _open_pending_link(self) -> None:
        if QApplication.activeModalWidget() is not None:
            return
        self._link_timer.stop()
        url, self._pending_link = self._pending_link, None
        if url is not None:
            self.open_link_url(url)

    def open_link(self, link: Link) -> None:
        """Show the run and compound of a link, opening its data directory if needed."""
        self._raise()
        if link.data_dir is not None and (
            self.data is None
            or Path(link.data_dir).resolve() != Path(self.data.data_dir).resolve()
        ):
            if not self.open_data(link.data_dir):
                return  # not shown in the directory open: another run or compound
        elif self.data is None:
            default = default_data_dir()
            if default is not None:
                self.open_data(default)
            else:
                self.choose_data_dir()
        if self.data is None:
            return
        try:
            note = apply_link(self.selection, link)
        except LinkError as e:
            QMessageBox.warning(self, "esper", str(e))
            return
        self.show_view(0)
        self.statusBar().showMessage(note or f"Opened {link.describe()}", 8000)

    def _raise(self) -> None:
        """Bring the window to the front (the desktop may only flash it)."""
        self.setWindowState(
            (self.windowState() & ~Qt.WindowState.WindowMinimized)
            | Qt.WindowState.WindowActive
        )
        self.show()
        self.raise_()
        self.activateWindow()

    def _show_data_dir_info(self) -> None:
        DataDirDialog(self.data.data_dir, self.data.con, self).exec()

    def _copy_data_dir(self) -> None:
        path = copy_path(self.data.data_dir)
        self.statusBar().showMessage(f"Copied {path}", 3000)

    def show_view(self, index: int) -> None:
        if self.stack.count() == 0:
            return
        self.stack.setCurrentIndex(index)
        self.view_buttons.button(index).setChecked(True)
        self._fill_view_menu()

    def go_back(self) -> None:
        if self.selection is not None and not self.selection.back():
            self.statusBar().showMessage("Nothing to go back to", 2000)

    def go_forward(self) -> None:
        if self.selection is not None and not self.selection.forward():
            self.statusBar().showMessage("Nothing to go forward to", 2000)

    def eventFilter(self, watched, event) -> bool:
        # Only the widgets of this window: not its dialogs nor menus (the event also
        # goes to the QWindow first, not a QWidget)
        # A quick second press comes as a press, then a double click: the double click
        # is only kept from the widgets
        if (
            event.type()
            in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick)
            and isinstance(watched, QWidget)
            and watched.window() is self
            and event.button() in NAVIGATION_BUTTONS
        ):
            if event.type() == QEvent.Type.MouseButtonPress:
                if event.button() == Qt.MouseButton.BackButton:
                    self.go_back()
                else:
                    self.go_forward()
            return True
        return super().eventFilter(watched, event)

    def _update_status(self, fields=None) -> None:
        sel = self.selection
        if sel.measurement_id is None:
            self.status_label.setText("")
            return
        name = self.data.measurements.loc[sel.measurement_id, "name"]
        label = sel.label
        self.status_label.setText(f"{name} ({label})" if label else name)


def _default_platform_theme() -> None:
    """On GNOME, use the built-in GNOME theme of Qt unless QT_QPA_PLATFORMTHEME is set.

    Qt picks its GTK3 theme on GNOME (also under the xdg-desktop-portal theme), which calls
    gtk_init, and GTK3 aborts the process on Wayland with the newer GNOME schemas
    (``GLib-GIO-ERROR: Settings schema 'org.gnome.settings-daemon.plugins.xsettings' does
    not contain a key named 'antialiasing'``: the key was removed). The GNOME theme does
    not load GTK.
    """
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
    if (
        sys.platform.startswith("linux")
        and "gnome" in desktop.split(":")
        and not os.environ.get("QT_QPA_PLATFORMTHEME")
    ):
        os.environ["QT_QPA_PLATFORMTHEME"] = "gnome"


def default_data_dir() -> Path | None:
    """Data directory of a link without ``dir``: $ESPER_DATA_DIR, else the one
    opened last."""
    env = os.environ.get("ESPER_DATA_DIR")
    if env:
        return Path(env)
    for path in settings_manager().settings.recent_data_dirs:
        if is_data_dir(Path(path)):
            return Path(path)
    return None


def run(data_dir: Path | None = None, link: Link | None = None) -> int:
    """Open the GUI (on a data directory, or on what a link points at).

    With a link, the esper already running for this user, if any, shows it and this
    call returns at once. The first esper started receives the links of the next ones.
    """
    _default_platform_theme()
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("esper")
    if link is not None and data_dir is not None and link.data_dir is None:
        link = replace(link, data_dir=Path(data_dir).resolve())
    running = send_to_running(None if link is None else link.url())
    if running and link is not None:
        return 0
    link_server = LinkServer(app)
    if not running:
        link_server.listen()

    # Matches the desktop entry (window grouping, Wayland icon)
    app.setDesktopFileName("esper")
    icon = resources.files("esper") / "resources" / "esper.svg"
    app.setWindowIcon(QIcon(str(icon)))
    pg.setConfigOptions(background="w", foreground="k", antialias=True)
    window = MainWindow(None if link is not None else data_dir)
    link_server.received.connect(window.open_link_url)
    window.show()
    if link is not None:
        window.open_link(link)
        if window.data is None:
            return 0
    elif data_dir is None and not window.choose_data_dir() and window.data is None:
        # Cancelled: nothing to show
        return 0
    return app.exec()
