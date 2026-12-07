"""Chromatograms of one measurement."""

from __future__ import annotations

import pandas as pd
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit

from esper.gui.chromatogram_store import column_mass
from esper.gui.data import TIC, EsperData
from esper.gui.labels import compound_label
from esper.gui.panels.base import BasePanel
from esper.gui.panels.chromatogram import ChromatogramPanel
from esper.gui.panels.compound_table import CompoundTablePanel
from esper.gui.panels.matches import BestMatchesPanel
from esper.gui.panels.relative_chromatogram import RelativeChromatogramPanel
from esper.gui.panels.spectrum import SpectrumPanel
from esper.gui.panels.target_table import TargetTablePanel
from esper.gui.selection import Selection
from esper.gui.settings import settings_manager
from esper.gui.views.base import BaseView
from esper.gui.widgets import StepCombo
from esper.target_index import unit_mass


def recent_files(
    recent: list[str], names: pd.Series, current: int | None
) -> list[tuple[str, int]]:
    """(name, measurement id) of the ``recent`` runs found in ``names`` (by measurement
    id), in their order, without the ``current`` one."""
    ids = {name: int(mid) for mid, name in names.items()}
    return [(r, ids[r]) for r in recent if r in ids and ids[r] != current]


class ChromatogramToolbar(BasePanel):
    """File, compound, mass and time of the selection.

    A panel so that it is only updated while visible.
    """

    def __init__(self, data: EsperData, selection: Selection, parent=None) -> None:
        super().__init__(data, selection, parent)
        self._cmp_items_mid = None
        self._mass_items_key = None
        self._remembered_mid = None

        self.file_box = StepCombo("File:", min_width=200)
        self.file_box.menu_title = "Recent files"
        self.file_box.menu_items = lambda: recent_files(
            settings_manager().settings.recent_runs,
            self.data.measurements["name"],
            self.selection.measurement_id,
        )
        self.cmp_box = StepCombo("Cmp:", min_width=220)
        self.mass_box = StepCombo("Mass:", min_width=70)
        self.time_edit = QLineEdit()
        self.time_edit.setValidator(QDoubleValidator(0, 1e6, 1))
        self.time_edit.setMaximumWidth(80)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.file_box, 3)
        layout.addSpacing(12)
        layout.addWidget(self.cmp_box, 3)
        layout.addSpacing(12)
        layout.addWidget(self.mass_box, 1)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Time:"))
        layout.addWidget(self.time_edit)
        layout.addStretch()

        self.file_box.selected.connect(self._on_file_selected)
        self.file_box.text_entered.connect(self._on_file_text)
        self.cmp_box.selected.connect(self._on_cmp_selected)
        self.cmp_box.text_entered.connect(self._on_cmp_text)
        self.mass_box.selected.connect(self.selection.select_mass)
        self.mass_box.text_entered.connect(self._on_mass_text)
        self.time_edit.editingFinished.connect(self._on_time)

    def on_selection_changed(self, fields: set) -> None:
        if "identification" in fields:
            # Names edited or compounds merged (with their peaks): items made again
            self._cmp_items_mid = self._mass_items_key = None
        super().on_selection_changed(fields)

    def _on_file_selected(self, measurement_id) -> None:
        if measurement_id is not None:
            self.selection.select_measurement(int(measurement_id))

    def _on_file_text(self, text: str) -> None:
        names = self.data.measurements["name"]
        matching = names[names.str.contains(text, regex=False)]
        if not matching.empty:
            self.selection.select_measurement(int(matching.index[0]))

    def _on_cmp_selected(self, compound_idx) -> None:
        if compound_idx is not None and self.selection.measurement_id is not None:
            self.selection.select_compound(
                self.selection.measurement_id, int(compound_idx)
            )

    def _on_cmp_text(self, text: str) -> None:
        mid = self.selection.measurement_id
        if mid is None:
            return
        compounds = self.data.compounds(mid)
        names = compounds["main_name"].dropna()
        matching = names[names.str.lower() == text.lower()]
        if matching.empty:
            matching = names[names.str.contains(text, case=False, regex=False)]
        if not matching.empty:
            self.selection.select_candidate(matching.iloc[0])

    def _on_mass_text(self, text: str) -> None:
        """A unit mass, or a mass as measured: its unit mass (all its masses drawn)."""
        text = text.strip().lower()
        if text == "tic":
            self.selection.select_mass(TIC)
        elif (mass := column_mass(text)) is not None and mass > 0:
            self.selection.select_mass(unit_mass(mass))

    def _on_time(self) -> None:
        text = self.time_edit.text().strip()
        try:
            rt = float(text)
        except ValueError:
            return
        self.selection.select_rt(rt)

    def redraw(self) -> None:
        sel = self.selection
        meas = self.data.measurements

        if self.file_box.combo.count() != len(meas):
            self.file_box.set_items(
                [(name, int(mid)) for mid, name in meas["name"].items()]
            )
        self.file_box.set_current(sel.measurement_id)
        if (
            sel.measurement_id in meas.index
            and sel.measurement_id != self._remembered_mid
        ):
            self._remembered_mid = sel.measurement_id
            settings_manager().remember_run(meas.at[sel.measurement_id, "name"])

        if self._cmp_items_mid != sel.measurement_id:
            self._cmp_items_mid = sel.measurement_id
            items = []
            if sel.measurement_id is not None:
                compounds = self.data.compounds(sel.measurement_id)
                items = [
                    (
                        f"{compound_label(c.main_name, idx)}  ({c.rt_mean_s:.1f})",
                        int(idx),
                    )
                    for idx, c in compounds.iterrows()
                ]
            self.cmp_box.set_items(items)
        self.cmp_box.set_current(sel.compound_idx, sel.label)

        key = (sel.measurement_id, sel.compound_idx)
        if self._mass_items_key != key:
            self._mass_items_key = key
            masses = []
            if sel.measurement_id is not None and sel.compound_idx is not None:
                masses = self.data.compound_masses(*key)
            elif sel.measurement_id is not None:
                # the unit masses of its chromatograms (GCwerks: of the masses measured)
                masses = self.data.unit_masses(sel.measurement_id)
            if not masses:
                masses = list(range(2, 301))
            self.mass_box.set_items([("tic", TIC)] + [(f"{m:g}", m) for m in masses])
        self.mass_box.set_current(
            sel.mass, "tic" if sel.mass is TIC else f"{sel.mass:g}"
        )

        self.time_edit.setText("" if sel.rt is None else f"{sel.rt:.1f}")


class ChromatogramsView(BaseView):
    title = "Chromatograms"

    def __init__(self, data: EsperData, selection: Selection, parent=None) -> None:
        super().__init__(data, selection, parent)
        self.toolbar = ChromatogramToolbar(data, selection)
        self.add_toolbar(self.toolbar)
        self.chromatogram = self.add_panel(
            ChromatogramPanel(data, selection), stretch=3
        )
        self.relative = self.add_panel(
            RelativeChromatogramPanel(self.chromatogram), stretch=1, optional=True
        )
        self.compounds = self.add_panel(
            CompoundTablePanel(data, selection), optional=True, left=True
        )
        self.targets = self.add_panel(
            TargetTablePanel(data, selection), optional=True, left=True
        )
        self.best_matches = self.add_panel(
            BestMatchesPanel(data, selection), optional=True, left=True
        )
        self.spectrum = self.add_panel(
            SpectrumPanel(data, selection, chromatogram=self.chromatogram),
            stretch=1,
            optional=True,
        )
