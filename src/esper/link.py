"""``esper://`` links: open the GUI on a run, a compound, a target or an rt.

A link looks like::

    esper://open?dir=/media/Shuttle/TOF-Data/esper&run=261130.0643.air.1&cmp=229

with the query keys

- ``dir``: the data directory (optional: else the one open in esper, else
  ``$ESPER_DATA_DIR``, else the data directory opened last);
- ``run``: the run (``measurement.name``; optional with ``cmp``: the run shown);
- ``cmp``: a compound of the run (``compound_idx``);
- ``target``: a target (or alias), when there is no ``cmp``: its compound in the run,
  or where it is expected;
- ``rt``: a retention time in s (without ``cmp`` and ``target``: shows that rt);
- ``mass``: a unit mass to show (default: the main ion).

``esper gui <link>`` opens it (in the esper already running, if any), and ``esper install``
makes the desktop open ``esper://`` links with esper.

This module does not need Qt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlsplit

SCHEME = "esper"
# Characters left as they are in a value: readable links that are still valid in
# markdown (no space or parentheses) and in HTML attributes. Not "+": it is a space
# in the query of a form (``parse_link`` keeps a "+" written by hand)
_SAFE = "/,.-_~:"


class LinkError(ValueError):
    """Not a valid esper link."""


@dataclass(frozen=True)
class Link:
    data_dir: Path | None = None
    run: str | None = None
    cmp: int | None = None
    target: str | None = None
    rt: float | None = None
    mass: int | None = None

    def __post_init__(self) -> None:
        if self.run is None and self.cmp is None and self.target is None:
            if self.rt is not None or self.mass is not None:
                raise LinkError("an rt or a mass needs a run (run=...)")

    def url(self) -> str:
        """The ``esper://open?...`` URL of this link."""
        return make_link(
            self.run,
            cmp=self.cmp,
            target=self.target,
            rt=self.rt,
            mass=self.mass,
            data_dir=self.data_dir,
        )

    def describe(self) -> str:
        """Short text for messages: ``261130.0643.air.1 cmp229``."""
        parts = [self.run or "current run"]
        if self.cmp is not None:
            parts.append(f"cmp{self.cmp}")
        elif self.target is not None:
            parts.append(self.target)
        if self.rt is not None:
            parts.append(f"rt {self.rt:g} s")
        if self.mass is not None:
            parts.append(f"m/z {self.mass}")
        return " ".join(parts)


def is_link(text: str) -> bool:
    return text.lower().startswith(f"{SCHEME}:")


def make_link(
    run: str | None,
    cmp: int | None = None,
    target: str | None = None,
    rt: float | None = None,
    mass: int | None = None,
    data_dir: str | Path | None = None,
) -> str:
    """``esper://open?...`` URL (keys in the order dir, run, cmp, target, rt, mass)."""
    query = {
        "dir": None if data_dir is None else str(data_dir),
        "run": run,
        "cmp": None if cmp is None else str(int(cmp)),
        "target": target,
        "rt": None if rt is None else f"{float(rt):g}",
        "mass": None if mass is None else str(int(mass)),
    }
    query = {k: v for k, v in query.items() if v is not None}
    return f"{SCHEME}://open?" + urlencode(query, safe=_SAFE, quote_via=quote)


def parse_link(url: str) -> Link:
    """The ``Link`` of an ``esper://open?...`` URL (``esper:open?...`` also accepted)."""
    parts = urlsplit(url.strip())
    if parts.scheme.lower() != SCHEME:
        raise LinkError(f"not an {SCHEME}:// link: {url}")
    action = (parts.netloc or parts.path.strip("/")).lower()
    if action not in ("", "open"):
        raise LinkError(
            f"unknown action {action!r} in {url} (expected esper://open?...)"
        )
    query: dict[str, list[str]] = {}
    for pair in parts.query.split("&"):
        key, _, text = pair.partition("=")
        if key and text:
            query.setdefault(unquote(key), []).append(unquote(text))
    unknown = set(query) - {"dir", "run", "cmp", "target", "rt", "mass"}
    if unknown:
        raise LinkError(f"unknown key(s) {', '.join(sorted(unknown))} in {url}")

    def value(key: str) -> str | None:
        return query[key][-1] if key in query else None

    def number(key: str, kind):
        text = value(key)
        if text is None:
            return None
        try:
            return kind(text)
        except ValueError:
            raise LinkError(f"{key}={text!r} is not a number in {url}") from None

    data_dir = value("dir")
    return Link(
        data_dir=Path(data_dir).expanduser() if data_dir else None,
        run=value("run"),
        cmp=number("cmp", int),
        target=value("target"),
        rt=number("rt", float),
        mass=number("mass", int),
    )
