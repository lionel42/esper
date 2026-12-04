"""Table of the target compounds, with where they are expected in the selected measurement."""

from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu

from esper.gui.data import EsperData
from esper.gui.panels.table import Column, RowFilter, TablePanel, bool_color
from esper.gui.refit_dialog import RefitDialog
from esper.gui.selection import Selection


class TargetTablePanel(TablePanel):
    """Target compounds (imported with ``esper targets``).

    Choosing a row goes to the compound of the target if it is found in the
    measurement, otherwise to the rt where it is expected, with its expected ions.
    """

    title = "Targets"
    watches = {"measurement_id", "identification"}
    follows = {"target"}
    default_sort = ("name", Qt.SortOrder.AscendingOrder)

    columns = [
        Column("name", "name"),
        Column("ri", "RI", "{:.1f}", "Expected retention index"),
        Column(
            "expected_rt",
            "exp. rt",
            "{:.1f}",
            "rt expected in this measurement [s]: from the identification of the "
            "time of the run (GCwerks peakid), else from the RI",
        ),
        Column(
            "found",
            "found",
            lambda v: "✓" if v else "",
            "A compound of this measurement is identified as the target",
            bool_color,
        ),
        Column("ions", "ions", tooltip="Expected unit masses, main ion first"),
        Column("formula", "formula"),
        Column("cas", "CAS"),
        Column("cmp_class", "class"),
        Column("chemical_name", "chemical name"),
    ]

    filters = [
        RowFilter(
            "is_target",
            "Targets (no suspects)",
            "Only the targets with an expected position (retention index or expected "
            "rt), not the suspects known only by their spectrum",
        ),
        RowFilter("found", "Found in this run", "Only the targets found in this run"),
        RowFilter(
            "is_ref_ri",
            "RI references",
            "Only the retention index references (calibrants) of the data directory"
            " (esper ri-refs)",
        ),
    ]

    def __init__(self, data: EsperData, selection: Selection, parent=None) -> None:
        if not data.ri_reference_targets:
            self.filters = [f for f in self.filters if f.column != "is_ref_ri"]
        super().__init__(data, selection, parent)
        if self.data.targets.empty:
            self.filter_edit.setPlaceholderText(
                "No targets, import them with: esper targets (GCwerks: esper upload)"
            )

    def load(self) -> pd.DataFrame:
        df = self.data.targets.copy()
        df["name"] = df.index
        df["ions"] = df["masses"].apply(lambda m: ", ".join(map(str, m)))
        df["is_ref_ri"] = df.index.isin(self.data.ri_reference_targets)
        mid = self.selection.measurement_id
        if mid is None or df.empty:
            df["expected_rt"] = float("nan")
            df["found"] = False
            # no run to place them in: any retention reference makes a target
            has_rts = [self.data.target_index.has_rts(t) for t in df.index]
            df["is_target"] = df["ri"].notna() | pd.Series(
                has_rts, index=df.index, dtype=bool
            )
            return df
        df["expected_rt"] = self.data.expected_target_rts(mid)
        # a target is expected somewhere: an rt in this run (GCwerks peakid, or from the
        # RI with the RI references of the run), or at least an RI (run without references)
        df["is_target"] = df["expected_rt"].notna() | df["ri"].notna()
        # the ions of the version of the measurement (GCwerks peakid)
        df["ions"] = [
            ", ".join(map(str, self.data.target_masses(mid, t))) for t in df.index
        ]
        df["found"] = df.index.isin(self.data.targets_found(mid))
        return df

    def add_context_actions(self, menu: QMenu, key) -> None:
        mid = self.selection.measurement_id
        if mid is None:
            return
        target = str(key)
        menu.addSeparator()
        refit = menu.addAction("Refit peaks…", lambda: self._refit(mid, target))
        # an override needs where the target is in the run
        row = self._frame.loc[target] if target in self._frame.index else None
        refit.setEnabled(
            row is not None and (bool(row["found"]) or pd.notna(row["expected_rt"]))
        )
        if not refit.isEnabled():
            menu.setToolTipsVisible(True)
            refit.setToolTip("Not found and not expected in this run")

    def _refit(self, measurement_id: int, target: str) -> None:
        """The fit override of a target (from its compound in the run if found)."""
        dialog = RefitDialog(
            self.data,
            measurement_id,
            mass=self.selection.mass,
            parent=self,
            target=target,
        )
        dialog.exec()
        if dialog.saved:  # runs fitted again: their peaks and compounds read again
            self.selection.refitted()

    def current_key(self):
        return self.selection.target

    def select(self, key) -> None:
        self.selection.select_target(str(key))
