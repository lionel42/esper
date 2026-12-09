"""Current selection shared by the views."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal

from esper.fitting import SOURCE_FIT
from esper.gui.data import EsperData

# The fields of the selection, saved in its history
FIELDS = (
    "measurement_id",
    "compound_idx",
    "compound_idxs",
    "candidate",
    "mass",
    "rt",
    "target",
    "reference",
)
# A change of one of these is a step of the history (an rt or a reference alone is not)
STEP_FIELDS = {"measurement_id", "compound_idxs", "candidate", "target", "mass"}
# Steps kept to go back to
HISTORY_SIZE = 200


class Selection(QObject):
    """What is currently looked at: measurement, compound, mass and rt.

    Two kinds of compounds are distinguished:

    - the *compound*: a group of co-eluting peaks detected in the measurement
      (``compound_idx``). ``candidate`` is the name of alpinac's best library
      candidate for it, used to follow the same compound in other measurements.
      An alias is resolved: the candidate is then the name of its target.
    - the *target*: a substance of the target list (``target``), with its
      expected retention index and ions. It is the target of the candidate, or
      a target chosen in the target table, which may not be found in the
      measurement (then ``compound_idx`` and ``candidate`` are None).

    Several compounds can be selected together (``compound_idxs``, e.g. to merge
    them): they are shown combined, ``compound_idx`` is the main one (lowest index).

    ``label`` is the name shown for the selection: the target, else the candidate.

    ``reference`` is the library spectrum compared with the compound, as
    (library, name); None means the default (alpinac's best candidate). It is
    reset when the compound or the measurement changes.

    ``mass`` is a unit mass; the masses measured for it (GCwerks: 69.2 ... 69.6,
    ``EsperData.measured_masses``) are drawn each as a curve.

    ``changed`` is emitted with the set of fields that changed.

    ``back`` and ``forward`` go through the history of what was selected, as in a
    browser: a change of the run, compounds, target, candidate or mass is a step; the
    changes made in one go (one event: a click, a link) are one step.
    """

    changed = Signal(set)

    def __init__(self, data: EsperData) -> None:
        super().__init__()
        self.data = data
        self.measurement_id: int | None = None
        self.compound_idx: int | None = None
        self.compound_idxs: tuple[
            int, ...
        ] = ()  # compound_idx and the others selected with it
        self.candidate: str | None = None
        self.mass: int | None = None  # None: TIC
        self.rt: float | None = None
        self.target: str | None = None
        self.reference: tuple[str, str] | None = None
        # the states before (last one: the previous) and after the current one
        self._back: list[dict] = []
        self._forward: list[dict] = []
        self._restoring = False
        # a step was saved for the current event: its other changes are in it
        self._step_open = False

    def _set(self, **values) -> None:
        if "compound_idx" in values and "compound_idxs" not in values:
            compound_idx = values["compound_idx"]
            values["compound_idxs"] = () if compound_idx is None else (compound_idx,)
        if "reference" not in values and {"measurement_id", "compound_idx"} & {
            k for k, v in values.items() if getattr(self, k) != v
        }:
            values["reference"] = None
        changed = {k for k, v in values.items() if getattr(self, k) != v}
        if changed & STEP_FIELDS and not self._restoring:
            self._save_step()
        for k in changed:
            setattr(self, k, values[k])
        if changed:
            self.changed.emit(changed)

    # --- history ----------------------------------------------------------------------

    def _state(self) -> dict:
        return {k: getattr(self, k) for k in FIELDS}

    def _save_step(self) -> None:
        """Save the state before a change, once for the changes of one event."""
        if self._step_open:
            return
        if self.measurement_id is not None or self.label is not None:
            self._back = [*self._back, self._state()][-HISTORY_SIZE:]
            self._forward = []
        self._open_step()

    def _open_step(self) -> None:
        """No more step saved until the end of the current event (its timer)."""
        # Without an application (scripts, tests) each change is a step
        if QCoreApplication.instance() is not None:
            self._step_open = True
            QTimer.singleShot(0, self, self._close_step)

    def _close_step(self) -> None:
        self._step_open = False

    def can_go_back(self) -> bool:
        return bool(self._back)

    def can_go_forward(self) -> bool:
        return bool(self._forward)

    def back(self) -> bool:
        """Select again what was selected before; False if nothing was."""
        if not self._back:
            return False
        self._forward.append(self._state())
        self._restore(self._back.pop())
        return True

    def forward(self) -> bool:
        """Undo a ``back``; False if there is nothing to go forward to."""
        if not self._forward:
            return False
        self._back.append(self._state())
        self._restore(self._forward.pop())
        return True

    def _restore(self, state: dict) -> None:
        self._restoring = True
        try:
            self._set(**state)
        finally:
            self._restoring = False

    def clear_history(self) -> None:
        """Forget the history, also the selection made next in the same event (the
        compound kept by a merge)."""
        self._back = []
        self._forward = []
        self._open_step()

    @property
    def label(self) -> str | None:
        return self.target if self.target is not None else self.candidate

    def _compound_values(self, measurement_id: int, compound_idx: int) -> dict:
        compound = self.data.compounds(measurement_id).loc[compound_idx]
        return {
            "compound_idx": compound_idx,
            "mass": self.data.main_ion(measurement_id, compound_idx),
            "rt": float(compound["rt_mean_s"]),
        }

    def select_compound(self, measurement_id: int, compound_idx: int) -> None:
        self.select_compounds(measurement_id, [compound_idx])

    def select_compounds(self, measurement_id: int, compound_idxs) -> None:
        """Select compounds together: the one with the lowest index is the main one."""
        idxs = tuple(sorted({int(i) for i in compound_idxs}))
        candidate = self.data.candidate_of(measurement_id, idxs[0])
        self._set(
            measurement_id=measurement_id,
            candidate=candidate,
            target=self.data.target_index.target_of(candidate),
            **self._compound_values(measurement_id, idxs[0]),
            compound_idxs=idxs,
        )

    def _target_values(self, measurement_id: int, target: str, keep_mass: bool) -> dict:
        """Compound of the target in the measurement, or its expected rt and main ion."""
        compound_idx = self.data.find_target(measurement_id, target)
        if compound_idx is not None:
            values = self._compound_values(measurement_id, compound_idx)
            values["candidate"] = self.data.candidate_of(measurement_id, compound_idx)
        else:
            masses = self.data.target_masses(measurement_id, target)
            rt = self.data.expected_rt(measurement_id, target)
            values = {
                "compound_idx": None,
                "candidate": None,
                # No retention index: no position, the whole chromatogram is shown
                "rt": rt,
                "mass": masses[0] if masses else self.mass,
            }
        if keep_mass and self.mass is not None:
            del values["mass"]
        return values

    def select_target(self, target: str) -> None:
        """Go to the compound of the target, or to where it is expected."""
        values = {"target": target}
        if self.measurement_id is not None:
            values.update(
                self._target_values(self.measurement_id, target, keep_mass=False)
            )
        self._set(**values)

    def select_peak(
        self, measurement_id: int, compound_idx: int | None, mass: int, rt: float
    ) -> None:
        """Select the compound of a peak, showing the mass and rt of that peak
        (``compound_idx`` None: a peak of the fit without compound)."""
        candidate = (
            None
            if compound_idx is None
            else self.data.candidate_of(measurement_id, compound_idx)
        )
        self._set(
            measurement_id=measurement_id,
            compound_idx=compound_idx,
            candidate=candidate,
            target=self.data.target_index.target_of(candidate),
            mass=mass,
            rt=rt,
        )

    def select_measurement(self, measurement_id: int) -> None:
        """Change measurement, following the same compound (or target) and keeping the mass."""
        if self.target is not None:
            self._set(
                measurement_id=measurement_id,
                **self._target_values(measurement_id, self.target, keep_mass=True),
            )
            return
        values = {"measurement_id": measurement_id, "compound_idx": None}
        compound_idx = self.data.find_compound(measurement_id, self.candidate, self.rt)
        if compound_idx is not None:
            compound_values = self._compound_values(measurement_id, compound_idx)
            if self.mass is not None:
                del compound_values["mass"]
            values.update(compound_values)
        self._set(**values)

    def select_target_in(self, measurement_id: int, target: str) -> None:
        """Go to a measurement and to the compound of the target there (or to where it
        is expected), whatever was selected before."""
        self._set(
            measurement_id=measurement_id,
            target=target,
            **self._target_values(measurement_id, target, keep_mass=False),
        )

    def select_position(
        self, measurement_id: int, rt: float, mass: int | None = None
    ) -> None:
        """Go to an rt of a measurement, no compound selected (``mass`` None: keep it)."""
        values = {
            "measurement_id": measurement_id,
            "compound_idx": None,
            "candidate": None,
            "target": None,
            "rt": float(rt),
        }
        if mass is not None:
            values["mass"] = int(mass)
        self._set(**values)

    def select_candidate(self, candidate: str | None) -> None:
        """Follow the compounds with that candidate name (and its target, if any)."""
        values = {
            "candidate": candidate,
            "compound_idx": None,
            "target": self.data.target_index.target_of(candidate),
        }
        if self.measurement_id is not None:
            compound_idx = self.data.find_compound(self.measurement_id, candidate)
            if compound_idx is not None:
                values.update(self._compound_values(self.measurement_id, compound_idx))
        self._set(**values)

    def identification_edited(self) -> None:
        """The identification of a compound was edited (or compounds merged): the selected compound may have a new name.

        ``changed`` is emitted with ``"identification"``, for what shows the names to reload.
        The history is cleared: its names and compounds may be no more.
        """
        self.clear_history()
        values = {}
        if self.measurement_id is not None and self.compound_idx is not None:
            candidate = self.data.candidate_of(self.measurement_id, self.compound_idx)
            values = {
                "candidate": candidate,
                "target": self.data.target_index.target_of(candidate),
            }
        changed = {k for k, v in values.items() if getattr(self, k) != v}
        for k in changed:
            setattr(self, k, values[k])
        self.changed.emit(changed | {"identification"})

    def refitted(self) -> None:
        """Runs were fitted again (the data read again): the compounds made by the fit
        are made again, renumbered; a selected one is found again as when changing
        measurement (the compound of its target, else of its candidate near its rt, else
        its rt). Then ``identification_edited``."""
        if self.measurement_id is not None and self.compound_idxs:
            compounds = self.data.compounds(self.measurement_id)
            source = compounds.get("source")
            remade = any(
                i not in compounds.index
                or (source is not None and source.at[i] == SOURCE_FIT)
                for i in self.compound_idxs
            )
            if remade:
                self.select_measurement(self.measurement_id)
        self.identification_edited()

    def select_reference(self, reference: tuple[str, str] | None) -> None:
        self._set(reference=reference)

    def select_mass(self, mass: int | None) -> None:
        self._set(mass=mass)

    def select_rt(self, rt: float | None) -> None:
        self._set(rt=rt)
