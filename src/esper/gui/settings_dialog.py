"""Dialog to edit the settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from esper.gui.panels.chromatogram_info import (
    GROUPS,
    INFO_ITEMS,
    MINIMAL_ITEMS,
    shown_items,
)
from esper.gui.settings import Intensity, Settings, settings_manager
from esper.libraries import Library

LIBRARY_ROLE = Qt.ItemDataRole.UserRole


def _parse_masses(text: str) -> list[float]:
    """'20, 50 100;230' -> [20.0, 50.0, 100.0, 230.0] (ValueError if not numbers)."""
    return [
        float(t)
        for t in text.replace(";", ",").replace(" ", ",").split(",")
        if t.strip()
    ]


def _masses_text(masses: list[float]) -> str:
    return ", ".join(f"{m:g}" for m in masses)


def _buttons(*buttons: tuple[str, Callable]) -> QHBoxLayout:
    """A row of small buttons (text, action), on the left; not triggered by Enter (the
    dialog's OK)."""
    row = QHBoxLayout()
    for text, action in buttons:
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.clicked.connect(action)
        row.addWidget(button)
    row.addStretch()
    return row


class SettingsDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("esper settings")
        self.resize(640, 420)
        settings = settings_manager().settings

        tabs = QTabWidget(self)
        tabs.addTab(self._spectrum_tab(settings), "Spectrum")
        tabs.addTab(self._libraries_tab(settings), "Libraries")
        tabs.addTab(self._matching_tab(settings), "Matching")
        tabs.addTab(self._mass_cal_tab(settings), "Mass calibration")
        tabs.addTab(self._chromatogram_tab(settings), "Chromatogram")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            lambda: self._fill(Settings())
        )

        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(buttons)

    # --- tabs -----------------------------------------------------------------------

    def _spectrum_tab(self, settings: Settings) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        self.intensity = QComboBox()
        self.intensity.addItems([i.value for i in Intensity])
        self.intensity.setCurrentText(settings.spectrum_intensity)
        form.addRow("Intensity of the measured peaks:", self.intensity)
        note = QLabel(
            "Used for the spectrum and the best matches. The area is integrated in the "
            "chromatograms (slower). alpinac's stored scores were computed with heights."
        )
        note.setWordWrap(True)
        form.addRow(note)
        return tab

    def _libraries_tab(self, settings: Settings) -> QWidget:
        tab = QWidget()
        self.library_list = QListWidget()
        self._fill_libraries(settings.libraries)

        up = QPushButton("Up")
        down = QPushButton("Down")
        add = QPushButton("Add…")
        remove = QPushButton("Remove")
        up.clicked.connect(lambda: self._move(-1))
        down.clicked.connect(lambda: self._move(1))
        add.clicked.connect(self._add_library)
        remove.clicked.connect(self._remove_library)

        buttons = QVBoxLayout()
        for button in (up, down, add, remove):
            buttons.addWidget(button)
        buttons.addStretch()

        row = QHBoxLayout()
        row.addWidget(self.library_list, 1)
        row.addLayout(buttons)

        layout = QVBoxLayout(tab)
        note = QLabel(
            "Checked libraries are used. When a spectrum is in several libraries, "
            "the first one in this list is shown."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addLayout(row)
        return tab

    def _matching_tab(self, settings: Settings) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0, 1000)
        self.cutoff.setSuffix(" Da")
        self.cutoff.setValue(settings.cutoff_mass)
        self.ignored = QLineEdit(_masses_text(settings.ignored_masses))
        self.ignored.setPlaceholderText("e.g. 28, 32, 40")
        self.normalize = QCheckBox()
        self.normalize.setChecked(settings.normalize)
        self.n_best = QSpinBox()
        self.n_best.setRange(1, 500)
        self.n_best.setValue(settings.n_best_matches)
        form.addRow("Cutoff mass (masses below are removed):", self.cutoff)
        form.addRow("Ignored masses:", self.ignored)
        form.addRow("Normalize intensities:", self.normalize)
        form.addRow("Number of best matches:", self.n_best)
        return tab

    def _mass_cal_tab(self, settings: Settings) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        self.drift_masses = QLineEdit(_masses_text(settings.mass_drift_masses))
        self.drift_masses.setPlaceholderText("e.g. 20, 50, 100, 230")
        form.addRow("Drift of the m/z:", self.drift_masses)
        note = QLabel(
            "m/z whose drift is shown in the mass calibration view, over time and "
            "within the selected run."
        )
        note.setWordWrap(True)
        form.addRow(note)
        return tab

    def _chromatogram_tab(self, settings: Settings) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        note = QLabel(
            "Details shown at the top left of the chromatogram (those that apply to "
            "the selection). Peak: the peak of the selected compound at the selected "
            "mass. Processing: as in the esper.yaml of the data directory now."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        every = [item.key for item in INFO_ITEMS]
        layout.addLayout(
            _buttons(
                ("Show all", lambda: self._check_info(every, True)),
                ("Hide all", lambda: self._check_info(every, False)),
                ("Defaults", lambda: self._fill_info(Settings())),
                ("Minimal", self._minimal_info),
            )
        )
        self.info_checks: dict[str, QCheckBox] = {}
        for group in GROUPS:
            box = QGroupBox(group)
            grid = QGridLayout(box)
            items = [item for item in INFO_ITEMS if item.group == group]
            for i, item in enumerate(items):
                check = QCheckBox(item.label)
                check.setToolTip(item.description)
                grid.addWidget(check, i // 3, i % 3)
                self.info_checks[item.key] = check
            keys = [item.key for item in items]
            grid.addLayout(
                _buttons(
                    ("all", lambda _=False, k=keys: self._check_info(k, True)),
                    ("none", lambda _=False, k=keys: self._check_info(k, False)),
                ),
                0,
                3,
                Qt.AlignmentFlag.AlignTop,
            )
            grid.setColumnStretch(2, 1)  # the buttons on the right
            layout.addWidget(box)
        layout.addStretch()
        self._fill_info(settings)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        return scroll

    def _minimal_info(self) -> None:
        """Only what the rest of the GUI does not show (``MINIMAL_ITEMS``)."""
        for key, check in self.info_checks.items():
            check.setChecked(key in MINIMAL_ITEMS)

    def _check_info(self, keys: list[str], checked: bool) -> None:
        for key in keys:
            self.info_checks[key].setChecked(checked)

    def _fill_info(self, settings: Settings) -> None:
        shown = shown_items(settings.chromatogram_info)
        for key, check in self.info_checks.items():
            check.setChecked(key in shown)

    def _chromatogram_info(self) -> dict[str, bool]:
        """The items shown or hidden unlike their default (the others keep following it)."""
        return {
            item.key: self.info_checks[item.key].isChecked()
            for item in INFO_ITEMS
            if self.info_checks[item.key].isChecked() != item.default
        }

    # --- libraries ------------------------------------------------------------------

    def _fill_libraries(self, libraries: list[Library]) -> None:
        self.library_list.clear()
        for library in libraries:
            self._add_item(library)

    def _add_item(self, library: Library) -> None:
        item = QListWidgetItem(f"{library.name}    {library.path}")
        item.setData(LIBRARY_ROLE, library)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(
            Qt.CheckState.Checked if library.enabled else Qt.CheckState.Unchecked
        )
        if not Path(library.path).is_dir():
            item.setToolTip("Folder not found")
            item.setForeground(Qt.GlobalColor.red)
        self.library_list.addItem(item)

    def _move(self, delta: int) -> None:
        row = self.library_list.currentRow()
        new = row + delta
        if row < 0 or not 0 <= new < self.library_list.count():
            return
        item = self.library_list.takeItem(row)
        self.library_list.insertItem(new, item)
        self.library_list.setCurrentRow(new)

    def _add_library(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Library folder (.jdx or alpinac .txt spectra)"
        )
        if not folder:
            return
        name, ok = QInputDialog.getText(
            self,
            "Library name",
            "Name (prefix before '_' = family, e.g. nist_xyz):",
            text=Path(folder).name.lower(),
        )
        if ok and name:
            self._add_item(Library(name, Path(folder), True))

    def _remove_library(self) -> None:
        row = self.library_list.currentRow()
        if row >= 0:
            self.library_list.takeItem(row)

    def _libraries(self) -> list[Library]:
        libraries = []
        for i in range(self.library_list.count()):
            item = self.library_list.item(i)
            library = item.data(LIBRARY_ROLE)
            enabled = item.checkState() == Qt.CheckState.Checked
            libraries.append(Library(library.name, Path(library.path), enabled))
        return libraries

    # --- result ---------------------------------------------------------------------

    def _fill(self, settings: Settings) -> None:
        self.intensity.setCurrentText(settings.spectrum_intensity)
        self._fill_libraries(settings.libraries)
        self.cutoff.setValue(settings.cutoff_mass)
        self.ignored.setText(_masses_text(settings.ignored_masses))
        self.normalize.setChecked(settings.normalize)
        self.n_best.setValue(settings.n_best_matches)
        self.drift_masses.setText(_masses_text(settings.mass_drift_masses))
        self._fill_info(settings)

    def settings(self) -> Settings:
        """The current settings with the values of the dialog (other fields kept)."""
        ignored = _parse_masses(self.ignored.text())
        return replace(
            settings_manager().settings,
            spectrum_intensity=Intensity(self.intensity.currentText()),
            libraries=self._libraries(),
            cutoff_mass=self.cutoff.value(),
            ignored_masses=ignored,
            normalize=self.normalize.isChecked(),
            n_best_matches=self.n_best.value(),
            mass_drift_masses=_parse_masses(self.drift_masses.text()),
            chromatogram_info=self._chromatogram_info(),
        )

    def accept(self) -> None:
        for edit in (self.ignored, self.drift_masses):
            try:
                _parse_masses(edit.text())
            except ValueError:
                edit.setFocus()
                edit.selectAll()
                return
        settings = self.settings()
        if not settings.mass_drift_masses:
            settings.mass_drift_masses = Settings().mass_drift_masses
        settings_manager().update(settings)
        super().accept()
