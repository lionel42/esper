"""User settings of the GUI, saved as JSON in the user's config directory."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from esper.libraries import Library, LibraryCollection, Processing, default_libraries

logger = logging.getLogger(__name__)

SETTINGS_FILE = (
    Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    / "esper"
    / "settings.json"
)

# Number of data directories remembered
MAX_RECENT_DATA_DIRS = 10
# Number of runs remembered (File box of the chromatograms, right click)
MAX_RECENT_RUNS = 15


class Intensity(StrEnum):
    """Intensity of the measured peaks used for the spectra (a column of the peaks)."""

    PROMINENCE = "prominence"
    HEIGHT = "height"
    AREA = "area"  # integrated in the chromatograms, from the ips
    FIT_AREA = "fit_area"


class Integration(StrEnum):
    """Peak integration drawn in the chromatograms."""

    FIT = "fit_integration"  # of the fit (esper.fitting): bases, baseline and area
    FIT_SHAPES = "fit_shapes"  # the fitted peak shapes, filled
    EXTRACTION = "extraction"  # of the extraction (alpinac), from its ips
    NONE = "none"

    @property
    def of_fit(self) -> bool:
        """Drawn from the fit (none for a measurement not fitted)."""
        return self in (Integration.FIT, Integration.FIT_SHAPES)

    @property
    def text(self) -> str:
        """In the menus."""
        return _INTEGRATION_TEXTS[self]


_INTEGRATION_TEXTS = {
    Integration.FIT: "fit: integration",
    Integration.FIT_SHAPES: "fit: peak shapes",
    Integration.EXTRACTION: "extraction (ips)",
    Integration.NONE: "none",
}
# Names of an earlier version
OLD_INTEGRATIONS = {
    "integration": Integration.FIT,
    "fit": Integration.FIT_SHAPES,
    "ips": Integration.EXTRACTION,
}


class CurveStyle(StrEnum):
    """How the chromatograms are drawn: lines, or each value as a point or a cross."""

    LINES = "lines"
    POINTS = "points"
    CROSSES = "crosses"

    @property
    def text(self) -> str:
        """In the menus."""
        return self.value


class RtWindow(StrEnum):
    """rt range shown in the chromatograms around the selected compound: a number of peak
    durations before and after its peak, a half width [s], or the whole chromatogram."""

    D05 = "0.5d"
    D1 = "1d"
    D2 = "2d"
    D5 = "5d"
    S10 = "10"
    S30 = "30"
    S60 = "60"
    S120 = "120"
    S300 = "300"
    ALL = "all"

    @property
    def durations(self) -> float | None:
        """Peak durations shown before and after the peak, None for the others."""
        return float(self.value[:-1]) if self.value.endswith("d") else None

    @property
    def half_width(self) -> float | None:
        """[s], None for the others."""
        return float(self.value) if self.value.isdigit() else None

    @property
    def text(self) -> str:
        """In the menus."""
        if self is RtWindow.ALL:
            return "whole chromatogram"
        if self.durations is not None:
            n = f"{self.durations:g}"
            return f"± {n} peak duration{'' if self.durations <= 1 else 's'}"
        return f"± {self.value} s"


class PeakLabels(StrEnum):
    """Compounds labeled in the chromatograms: none, those with a peak on the main mass,
    on any mass drawn, or all the compounds of the run (on whatever mass)."""

    NONE = "none"
    MAIN = "main"
    SHOWN = "shown"
    ALL = "all"

    @property
    def text(self) -> str:
        """In the menus."""
        return _PEAK_LABELS_TEXTS[self]


_PEAK_LABELS_TEXTS = {
    PeakLabels.NONE: "none",
    PeakLabels.MAIN: "on the main mass",
    PeakLabels.SHOWN: "on the masses shown",
    PeakLabels.ALL: "all compounds",
}


def _choice(value, default: StrEnum) -> StrEnum:
    """``value`` (of a settings file) as a member of the enum of ``default``, ``default``
    if it is none of them."""
    try:
        return type(default)(value)
    except ValueError:
        return default


@dataclass
class Settings:
    # Spectrum of the measured compounds
    spectrum_intensity: Intensity = Intensity.PROMINENCE
    # Spectra shown without the masses below the cutoff and the ignored masses
    spectrum_cleaned: bool = False
    # Peak integration drawn in the chromatograms
    chromatogram_integration: Integration = Integration.FIT
    # How the chromatograms are drawn
    chromatogram_style: CurveStyle = CurveStyle.LINES
    # rt range shown in the chromatograms around the selected compound
    chromatogram_rt_window: RtWindow = RtWindow.D1
    # Compounds labeled in the chromatograms
    chromatogram_labels: PeakLabels = PeakLabels.MAIN
    # Details shown in the chromatogram panel: item key -> shown (gui.panels.
    # chromatogram_info.INFO_ITEMS; the items not in it have their default)
    chromatogram_info: dict[str, bool] = field(default_factory=dict)
    # Spectral libraries, by priority
    libraries: list[Library] = field(default_factory=default_libraries)
    # Matching (alpinac's processing)
    cutoff_mass: float = 19.0
    ignored_masses: list[float] = field(default_factory=list)
    normalize: bool = True
    n_best_matches: int = 20
    # m/z whose drift is shown in the mass calibration view
    mass_drift_masses: list[float] = field(
        default_factory=lambda: [20.0, 50.0, 100.0, 230.0]
    )
    # Data directories opened before, most recent first
    recent_data_dirs: list[str] = field(default_factory=list)
    # Runs shown in the chromatograms, by name, most recent first
    recent_runs: list[str] = field(default_factory=list)
    # Optional panels shown (true) or hidden (false) by the user: view -> panel ->
    # shown (titles; the panels not in it have their default)
    panels: dict[str, dict[str, bool]] = field(default_factory=dict)
    # Results panels comparing compounds (true), by title
    compare: dict[str, bool] = field(default_factory=dict)

    @property
    def processing(self) -> Processing:
        return Processing(self.cutoff_mass, list(self.ignored_masses), self.normalize)

    def to_json(self) -> str:
        data = asdict(self)
        data["libraries"] = [
            {"name": lib.name, "path": str(lib.path), "enabled": lib.enabled}
            for lib in self.libraries
        ]
        return json.dumps(data, indent=4)

    @classmethod
    def from_json(cls, text: str) -> Settings:
        data = json.loads(text)
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "libraries" in known:
            known["libraries"] = [
                Library(d["name"], Path(d["path"]), d.get("enabled", True))
                for d in known["libraries"]
            ]
        settings = cls(**known)
        if not isinstance(settings.panels, dict):
            settings.panels = {}
        settings.panels = {
            view: {p: v for p, v in shown.items() if isinstance(v, bool)}
            for view, shown in settings.panels.items()
            if isinstance(shown, dict)
        }
        if not isinstance(settings.chromatogram_info, dict):
            settings.chromatogram_info = {}
        settings.chromatogram_info = {
            k: v for k, v in settings.chromatogram_info.items() if isinstance(v, bool)
        }
        if not isinstance(settings.compare, dict):
            settings.compare = {}
        settings.compare = {
            p: v for p, v in settings.compare.items() if isinstance(v, bool)
        }
        if not isinstance(settings.recent_runs, list):
            settings.recent_runs = []
        settings.recent_runs = [r for r in settings.recent_runs if isinstance(r, str)]
        if not settings.mass_drift_masses:
            settings.mass_drift_masses = Settings().mass_drift_masses
        settings.chromatogram_integration = OLD_INTEGRATIONS.get(
            settings.chromatogram_integration, settings.chromatogram_integration
        )
        # the choices (fields with an enum default) as members, their default if invalid
        for f in fields(cls):
            if isinstance(f.default, StrEnum):
                setattr(settings, f.name, _choice(getattr(settings, f.name), f.default))
        return settings


class SettingsManager(QObject):
    """The current settings and the libraries built from them.

    ``changed`` is emitted after ``update``; the libraries are rebuilt (and
    read again lazily) only when the library list or the processing changed.
    """

    changed = Signal()

    def __init__(self, path: Path = SETTINGS_FILE) -> None:
        super().__init__()
        self.path = path
        self.settings = self._load()
        self._libraries: LibraryCollection | None = None

    def _load(self) -> Settings:
        """The settings of the file; the defaults if it cannot be read, the file kept
        as ``<name>.bad`` (the next save replaces it)."""
        if self.path.is_file():
            try:
                return Settings.from_json(self.path.read_text())
            except Exception as e:
                bad = self.path.with_name(self.path.name + ".bad")
                logger.error(
                    f"Could not read the settings {self.path}: {e}; defaults used,"
                    f" the file kept as {bad}"
                )
                try:
                    self.path.replace(bad)
                except OSError as e:
                    logger.error(f"Could not keep the settings as {bad}: {e}")
        return Settings()

    def save(self) -> None:
        """Write the settings (whole: a file written in part is never read)."""
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(self.settings.to_json())
            tmp.replace(self.path)
        except OSError as e:
            logger.error(f"Could not save the settings {self.path}: {e}")

    def remember_data_dir(self, data_dir: Path) -> None:
        """Put a data directory first in the recent ones (saved, no ``changed`` signal)."""
        path = str(Path(data_dir).resolve())
        recent = [p for p in self.settings.recent_data_dirs if p != path]
        self.settings.recent_data_dirs = [path] + recent[: MAX_RECENT_DATA_DIRS - 1]
        self.save()

    def forget_data_dir(self, data_dir: str) -> None:
        self.settings.recent_data_dirs = [
            p for p in self.settings.recent_data_dirs if p != data_dir
        ]
        self.save()

    def remember_run(self, name: str) -> None:
        """Put a run first in the recent ones (saved if it was not first, no
        ``changed`` signal)."""
        recent = self.settings.recent_runs
        if recent[:1] == [name]:
            return
        recent = [r for r in recent if r != name]
        self.settings.recent_runs = [name] + recent[: MAX_RECENT_RUNS - 1]
        self.save()

    def panel_shown(self, view: str, panel: str) -> bool | None:
        """Whether the user showed a panel of a view (None: never toggled it)."""
        return self.settings.panels.get(view, {}).get(panel)

    def remember_panel(self, view: str, panel: str, shown: bool) -> None:
        """Remember that the user showed or hid a panel of a view (saved, no
        ``changed`` signal)."""
        self.settings.panels = {
            **self.settings.panels,
            view: {**self.settings.panels.get(view, {}), panel: shown},
        }
        self.save()

    def compare_compounds(self, panel: str) -> bool:
        """Whether a results panel compares compounds."""
        return self.settings.compare.get(panel, False)

    def remember_compare_compounds(self, panel: str, compare: bool) -> None:
        """Remember whether a results panel compares compounds (saved, no ``changed``
        signal)."""
        if self.compare_compounds(panel) != compare:
            self.settings.compare = {**self.settings.compare, panel: compare}
            self.save()

    def update(self, settings: Settings) -> None:
        old = self.settings
        self.settings = settings
        if self._libraries is not None:
            if [asdict(lib) for lib in old.libraries] != [
                asdict(lib) for lib in settings.libraries
            ]:
                self._libraries = None
            elif old.processing != settings.processing:
                self._libraries = self._libraries.with_processing(settings.processing)
        self.save()
        self.changed.emit()

    @property
    def libraries(self) -> LibraryCollection:
        if self._libraries is None:
            self._libraries = LibraryCollection(
                list(self.settings.libraries), self.settings.processing
            )
        return self._libraries


_manager: SettingsManager | None = None


def settings_manager() -> SettingsManager:
    """The settings of the application (created on first use)."""
    global _manager
    if _manager is None:
        _manager = SettingsManager()
    return _manager
