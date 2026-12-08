"""How the peaks of a data directory are processed: the ``processing:`` of its esper.yaml.

::

    processing:
      method: target          # how the compounds are identified: target | suspect
      retention_index: false  # whether retention indices are used (default: not
                              # with target search)
      baseline:               # peaxart.BaselineConfig, before the detection (false: none)
        lam: 1.0e+6
      detection:              # DetectionConfig (peaxart's legacy keys, + min_snr)
        min_snr: 10
      fit:                    # peaxart.ChromatogramFitConfig
        peak_shape: emg
      target:                 # target search (TargetSearchConfig)
        window_s: 20
      suspect:                # suspect screening (SuspectScreeningConfig)
        min_score: 0.9
        libraries: [nist_ei, mygu]
        targets_only: true    # only the spectra of the targets with an rt
      ri:                     # the references of the runs (RetentionIndexConfig)
        min_score: 0.95
        max_rt_shift_s: 30    # looked for within this of their rt in the reference run
      rules:                  # after the identification (esper.processing.rules)
        noise_merge: true
        saturation_pieces: 10 # a compound with this many pieces in its range takes those of its shape
        drop_unfitted_single_peaks: true
        compounds:            # per target, the instrument's (CompoundRule): merged
          H2O: {tailing_max: 10}  # and named; its fitted tail up to 10 sigma
      coelution:              # suspect screening: an unidentified compound tried as two
        enabled: true         # (CoelutionConfig, esper.processing.coelution)
        ri_window: 10         # both spectra: of targets with an RI within this

Every key is optional: what is not given has its default (peaxart's, and esper's
``FIT_CONFIG`` for the fit). The method is the data directory's, not the instrument's:
``esper process --method`` declares it.

What is used to identify the compounds follows (``uses_library``, ``uses_retention_index``,
e.g. the columns shown in the GUI): the spectral libraries with suspect screening (and
without method: imported with alpinac's identification, suspect screening); the retention
indices if ``retention_index`` says so, else not with target search.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import peaxart as px

from esper import db
from esper.deconvolution import FIT_CONFIG
from esper.processing import METHODS, TARGET
from esper.processing.coelution import CoelutionConfig
from esper.processing.rules import CompoundRule, RulesConfig
from esper.retention_index import RetentionIndexConfig

logger = logging.getLogger(__name__)

PROCESSING_KEY = "processing"


class ProcessingConfigError(ValueError):
    """The ``processing:`` of an esper.yaml is not valid."""


_LEGACY = px.LegacyDeconvolutionConfig()


@dataclass(frozen=True)
class DetectionConfig:
    """The peak detection of esper (:mod:`esper.processing.detection`): the legacy
    detection of alpinac (``peaxart.LegacyDeconvolutionConfig``, same keys) with a
    threshold relative to the noise of each window.

    A peak is kept if its prominence is at least ``max(prominence, min_snr * noise)`` and
    its height at least ``height`` (both after the baseline is removed). ``noise``: the
    standard deviation of the noise around the peak, within ``noise_window_s`` of it in its
    window (``peaxart.chromatogram.noise_std``, from the second differences, before the
    baseline and the smoothing). Local: the counting noise of a TOF grows with the signal,
    and one value for a whole run (its median, of the quiet parts) was 4.5 x too low at the
    peaks (median; 251104.1724.air.1): "10 noise" kept peaks of 2 local noise, the fit
    rejected most of them.
    The absolute thresholds are floors (e.g. a window without noise: integer counts of a
    flat baseline); peaxart's legacy ones (prominence 120 counts, width 9 scans) lost the
    small peaks of quiet masses (e.g. CHBr3 in SIM, 50 x its noise) and narrow peaks (e.g.
    CS2 at ~8 scans of a 6 Hz quadrupole).
    """

    #: minimum width of a peak at half prominence, scans (``find_peaks`` ``width``)
    width: float = 5
    #: minimum height, signal units (``find_peaks`` ``height``)
    height: float = 20
    #: minimum prominence, signal units: floor of the noise-relative threshold
    prominence: float = 20
    #: minimum prominence in noise standard deviations around the peak (0: absolute only)
    min_snr: float = 10
    #: the noise around a peak: within this of it, s (None: of its whole window)
    noise_window_s: float | None = 20.0
    #: grouping of the peaks into compounds (``peaxart.group_peaks_legacy``)
    rt_threshold: float = _LEGACY.rt_threshold
    rt_threshold_start_ip: float = _LEGACY.rt_threshold_start_ip
    rt_threshold_stopp_ip: float = _LEGACY.rt_threshold_stopp_ip

    def min_prominence(self, noise):
        """The prominence a peak needs where the noise is ``noise`` (a value or an array)."""
        out = np.maximum(self.prominence, self.min_snr * np.asarray(noise, dtype=float))
        return float(out) if out.ndim == 0 else out


@dataclass(frozen=True)
class TargetSearchConfig:
    # Full width of the identification window of the targets without one (e.g. a
    # target list: around its rt_ref_s), s
    window_s: float = 20.0


@dataclass(frozen=True)
class SuspectScreeningConfig:
    # Library candidates kept for each compound
    n_candidates: int = 3
    # Spectral score of the best candidate from which the compound is identified
    # (valid_candidate, named by it); below it, it has no name (legacy 0.9)
    min_score: float = 0.9
    # With retention indices: the best candidate is the one of the best combined score
    # (esper.libraries.combined_score), and the compound is identified only if its RI
    # differs from the candidate's by less than this (legacy 10; no RI: not identified)
    max_ri_diff: float = 10.0
    # The spectral libraries matched: names of ``esper.libraries.default_libraries`` (by
    # priority), folders of ``peaksdb`` (legacy: nist_db and myriam_ei)
    libraries: tuple[str, ...] = ("nist_ei", "mygu")
    peaksdb: str = "/shared/data/peaksdb"
    # Only the spectra of the targets with an rt in the reference run, and of their
    # aliases (legacy; no such targets: all the spectra)
    targets_only: bool = True


@dataclass(frozen=True)
class ProcessingConfig:
    method: str | None = None
    # Whether retention indices are used (None: with suspect screening, not with target
    # search; see ``uses_retention_index``)
    retention_index: bool | None = None
    # None: the baseline is not removed before the detection
    baseline: px.BaselineConfig | None = field(default_factory=px.BaselineConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    fit: px.ChromatogramFitConfig = FIT_CONFIG
    target: TargetSearchConfig = field(default_factory=TargetSearchConfig)
    suspect: SuspectScreeningConfig = field(default_factory=SuspectScreeningConfig)
    ri: RetentionIndexConfig = field(default_factory=RetentionIndexConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    coelution: CoelutionConfig = field(default_factory=CoelutionConfig)

    @property
    def uses_library(self) -> bool:
        """Whether the compounds are matched to the spectral libraries: not with target
        search (no method: alpinac's identification, a suspect screening)."""
        return self.method != TARGET

    @property
    def uses_retention_index(self) -> bool:
        """Whether retention indices are used: as ``retention_index`` says, else not with
        target search."""
        if self.retention_index is not None:
            return self.retention_index
        return self.method != TARGET


# Sections of ``processing:`` and their defaults
_DEFAULTS = ProcessingConfig()
SECTIONS = (
    "baseline",
    "detection",
    "fit",
    "target",
    "suspect",
    "ri",
    "rules",
    "coelution",
)


def _value(default, value, where: str):
    """``value`` of the esper.yaml as the type of ``default``."""
    try:
        if isinstance(default, Enum):
            names = ", ".join(str(e.value) for e in type(default))
            if value not in {e.value for e in type(default)}:
                raise ValueError(f"one of {names}")
            return type(default)(value)
        if isinstance(default, tuple):
            if not isinstance(value, list | tuple):
                raise TypeError("a list")
            kinds = [type(d) for d in default]
            return tuple(
                kinds[min(i, len(kinds) - 1)](v) if kinds else v
                for i, v in enumerate(value)
            )
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise TypeError("true or false")
            return value
        if isinstance(default, int | float):
            # YAML reads 1e7 as a string (1.0e+7 is a number)
            number = float(value) if isinstance(value, str) else value
            if isinstance(number, bool) or not isinstance(number, int | float):
                raise TypeError("a number")
            if isinstance(default, int) and float(number).is_integer():
                return int(number)
            return float(number)
        return value
    except (TypeError, ValueError) as e:
        raise ProcessingConfigError(f"{where}: {value!r} is not valid ({e})") from None


def _section(default, values, where: str):
    """The dataclass ``default`` with the ``values`` given."""
    if not isinstance(values, dict):
        raise ProcessingConfigError(f"{where}: expected keys, not {values!r}")
    fields = {f.name for f in dataclasses.fields(default)}
    unknown = sorted(set(values) - fields)
    if unknown:
        raise ProcessingConfigError(
            f"{where}: unknown {', '.join(unknown)} (known: {', '.join(sorted(fields))})"
        )
    # null: None where the field allows it (e.g. ``noise_window_s``)
    optional = {f.name for f in dataclasses.fields(default) if "None" in str(f.type)}
    return dataclasses.replace(
        default,
        **{
            k: None
            if v is None and k in optional
            else _value(getattr(default, k), v, f"{where}.{k}")
            for k, v in values.items()
        },
    )


def _compound_rules(values, where: str) -> dict[str, CompoundRule]:
    """The compound rules of ``rules: compounds:`` (target -> its keys, or nothing)."""
    if not isinstance(values, dict):
        raise ProcessingConfigError(f"{where}: expected targets, not {values!r}")
    return {
        str(target): _section(CompoundRule(), rule or {}, f"{where}.{target}")
        for target, rule in values.items()
    }


def processing_config(section: dict | None, where: str = PROCESSING_KEY):
    """The ProcessingConfig of a ``processing:`` mapping (None: all defaults)."""
    section = section or {}
    if not isinstance(section, dict):
        raise ProcessingConfigError(f"{where}: expected keys, not {section!r}")
    unknown = sorted(set(section) - {"method", "retention_index", *SECTIONS})
    if unknown:
        raise ProcessingConfigError(
            f"{where}: unknown {', '.join(unknown)}"
            f" (known: method, retention_index, {', '.join(SECTIONS)})"
        )
    method = section.get("method")
    if method is not None and method not in METHODS:
        raise ProcessingConfigError(
            f"{where}.method: {method!r}, expected one of {', '.join(METHODS)}"
        )
    retention_index = section.get("retention_index")
    if retention_index is not None and not isinstance(retention_index, bool):
        raise ProcessingConfigError(
            f"{where}.retention_index: {retention_index!r}, expected true or false"
        )
    values = {"method": method, "retention_index": retention_index}
    for name in SECTIONS:
        given = section.get(name)
        default = getattr(_DEFAULTS, name)
        if name == "baseline" and given is False:
            values[name] = None
        elif given is not None:
            values[name] = _section(
                default or px.BaselineConfig(), given, f"{where}.{name}"
            )
    config = dataclasses.replace(_DEFAULTS, **values)
    if config.rules.compounds:
        rules = _compound_rules(config.rules.compounds, f"{where}.rules.compounds")
        config = dataclasses.replace(
            config, rules=dataclasses.replace(config.rules, compounds=rules)
        )
    if config.fit.convention != FIT_CONFIG.convention:
        # The stored widths and areas are of this convention (esper.fitting)
        raise ProcessingConfigError(
            f"{where}.fit.convention: only {FIT_CONFIG.convention!r}"
        )
    return config


def read_processing_config(data_dir: Path) -> ProcessingConfig:
    """The processing of a data directory (its esper.yaml; defaults without it)."""
    where = f"{Path(data_dir) / db.CONFIG_FILENAME}: {PROCESSING_KEY}"
    return processing_config(db.read_config(data_dir).get(PROCESSING_KEY), where)


def resolve_method(
    data_dir: Path, method: str | None = None, declare: bool = True
) -> str | None:
    """The method of a data directory, declared in its esper.yaml if given and not yet
    (``declare``: False, only checked, e.g. a dry run).

    ``method``: as asked (``--method``), must be the declared one. None if neither.
    """
    declared = read_processing_config(data_dir).method
    if method is None:
        return declared
    if method not in METHODS:
        raise ProcessingConfigError(
            f"unknown method {method!r}, expected one of {', '.join(METHODS)}"
        )
    if declared is not None:
        if method != declared:
            raise ProcessingConfigError(
                f"{data_dir} uses {declared} (processing: method: of its"
                f" {db.CONFIG_FILENAME}), not {method}: change it there to change it"
            )
        return declared
    if not declare:
        return method
    try:
        db.add_config_entries(data_dir, PROCESSING_KEY, {"method": method})
    except ValueError as e:  # e.g. processing: written on one line ({...})
        raise ProcessingConfigError(f"{e}; add 'method: {method}' to it") from None
    logger.info(f"{Path(data_dir) / db.CONFIG_FILENAME}: method {method} declared")
    return method
