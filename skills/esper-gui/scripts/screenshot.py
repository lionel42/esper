"""Screenshot of the esper GUI, without a display and without touching the user's state.

    <python> screenshot.py OUT.png [--dir DATA_DIR] [--link 'esper://open?run=...&cmp=...']
        [--view 0-3] [--size 1600x1000] [--wait 3] [--widget CLASS] [--src SRC]

- Qt runs offscreen (no window opens), from the code of ``--src`` (default: the checkout
  this script is in, ``src/``), so a change is seen before it is installed.
- The GUI settings are a copy of the user's (``~/.config/esper/settings.json``) in a
  temporary ``XDG_CONFIG_HOME``: the screenshot sees the user's panels and options, and
  whatever the GUI saves goes to the copy. ``--settings KEY=JSON`` overrides one setting
  in the copy (repeatable), e.g. ``--settings 'integration="fit"'``.
- The database is opened read-only by the GUI (``EsperData``); no link server is started.
- ``--link`` selects a run / compound / target / rt / mass (``esper.link``), as a click on
  an esper link would; ``--view`` then shows a tab (0 Chromatograms, 1 Results, 2 Search,
  3 Mass calibration).
- ``--widget`` grabs only the first visible widget of that class name (e.g.
  ``ChromatogramPanel``, ``CompoundTable``) instead of the whole window.
- ``--wait`` seconds of event loop before the grab (redraws are deferred; libraries load in
  the background).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ESPER_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = "/media/Shuttle/TOF-Data/esper"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--dir", default=DEFAULT_DIR, help="esper data directory")
    parser.add_argument("--link", help="esper://open?run=...&cmp=... to select")
    parser.add_argument("--view", type=int, default=None, help="tab index 0-3")
    parser.add_argument("--size", default="1600x1000")
    parser.add_argument("--wait", type=float, default=3.0)
    parser.add_argument("--widget", help="class name of the widget to grab")
    parser.add_argument("--settings", action="append", default=[], metavar="KEY=JSON")
    parser.add_argument("--src", type=Path, default=ESPER_ROOT / "src")
    args = parser.parse_args()

    # Before any Qt / esper import: offscreen, and a copy of the settings
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    config = Path(tempfile.mkdtemp(prefix="esper-gui-config-"))
    user_settings = (
        Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        / "esper"
        / "settings.json"
    )
    (config / "esper").mkdir()
    settings = {}
    if user_settings.exists():
        settings = json.loads(user_settings.read_text())
    for item in args.settings:
        key, _, value = item.partition("=")
        settings[key] = json.loads(value)
    (config / "esper" / "settings.json").write_text(json.dumps(settings))
    os.environ["XDG_CONFIG_HOME"] = str(config)
    sys.path.insert(0, str(args.src.resolve()))

    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication, QWidget

    import esper
    from esper.gui.main_window import MainWindow
    from esper.link import parse_link

    print(f"esper from {Path(esper.__file__).parent}", file=sys.stderr)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(background="w", foreground="k", antialias=True)
    try:
        window = MainWindow(Path(args.dir))
        width, height = (int(v) for v in args.size.lower().split("x"))
        window.resize(width, height)
        window.show()
        if args.link:
            window.open_link(parse_link(args.link))
        if args.view is not None:
            window.show_view(args.view)

        end = time.monotonic() + args.wait
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)

        target: QWidget = window
        if args.widget:
            found = [
                w
                for w in window.findChildren(QWidget)
                if type(w).__name__ == args.widget and w.isVisible()
            ]
            if not found:
                names = sorted(
                    {
                        type(w).__name__
                        for w in window.findChildren(QWidget)
                        if w.isVisible() and type(w).__module__.startswith("esper")
                    }
                )
                print(
                    f"no visible {args.widget}; esper widgets: {names}", file=sys.stderr
                )
                return 1
            target = found[0]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if not target.grab().save(str(args.out)):
            print(f"could not save {args.out}", file=sys.stderr)
            return 1
        print(args.out)
        return 0
    finally:
        shutil.rmtree(config, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
