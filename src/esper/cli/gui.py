"""``esper gui``: open the GUI (optionally on a run and compound, or an ``esper://`` link)."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path

from esper.cli.common import Command
from esper.link import Link, LinkError, is_link, parse_link

HELP = "Open the GUI"

EPILOG = """\
examples:
  esper gui /media/Shuttle/TOF-Data/esper
  esper gui --run 261130.0643.air.1 --cmp 229
  esper gui --run 261130.0643.air.1 --target H-2402
  esper gui 'esper://open?run=261130.0643.air.1&rt=1693&mass=56'

With a run or a link, the esper already open (if any) shows it. The data directory
defaults to $ESPER_DATA_DIR, else the one opened last.
"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = EPILOG
    parser.add_argument(
        "location",
        nargs="*",
        metavar="DATA_DIR|LINK",
        help="esper data directory (default: $ESPER_DATA_DIR) and/or an esper:// link",
    )
    parser.add_argument("--run", help="run to show (measurement name)")
    parser.add_argument("--cmp", type=int, help="compound of the run (compound_idx)")
    parser.add_argument(
        "--target", help="target to show in the run (when there is no --cmp)"
    )
    parser.add_argument("--rt", type=float, help="retention time to show, in s")
    parser.add_argument("--mass", type=int, help="unit mass to show")


def parse_location(args: argparse.Namespace) -> tuple[Path | None, Link | None]:
    """(data directory, link) of the command line; raises SystemExit if invalid."""
    data_dir: Path | None = None
    link: Link | None = None
    for item in args.location:
        if is_link(item):
            if link is not None:
                raise SystemExit("esper gui: only one link at a time")
            try:
                link = parse_link(item)
            except LinkError as e:
                raise SystemExit(f"esper gui: {e}") from None
        elif data_dir is not None:
            raise SystemExit("esper gui: only one data directory at a time")
        else:
            data_dir = Path(item)

    options = {
        k: getattr(args, k)
        for k in ("run", "cmp", "target", "rt", "mass")
        if getattr(args, k) is not None
    }
    try:
        if options:
            link = replace(link, **options) if link is not None else Link(**options)
    except LinkError as e:
        raise SystemExit(f"esper gui: {e}") from None

    if data_dir is None and link is None:
        env = os.environ.get("ESPER_DATA_DIR")
        data_dir = Path(env) if env else None
    if data_dir is not None:
        data_dir = data_dir.expanduser().resolve()
    # A link without dir goes to the data directory open in esper (else the default,
    # esper.gui.main_window.default_data_dir): only a data directory given here is added
    if link is not None and link.data_dir is None and data_dir is not None:
        link = replace(link, data_dir=data_dir)
    return data_dir, link


def run(args: argparse.Namespace) -> int:
    data_dir, link = parse_location(args)
    try:
        from esper.gui.main_window import run as run_gui
    except ImportError as e:
        if e.name and e.name.split(".")[0] in ("PySide6", "pyqtgraph"):
            raise SystemExit(
                f"esper gui needs {e.name.split('.')[0]}: pip install 'esper[gui]'"
            ) from None
        raise

    return run_gui(data_dir, link)


COMMAND = Command(
    name="gui",
    help=HELP,
    add_arguments=add_arguments,
    run=run,
)
