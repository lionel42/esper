"""esper without Qt (the gui extra not installed): everything but esper.gui imports and runs (D1)."""

from __future__ import annotations

import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent(
    """
    import importlib, pkgutil, sys

    class Blocked:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ("PySide6", "pyqtgraph", "shiboken6"):
                raise ImportError(f"No module named {name!r} (blocked)", name=name)

    sys.meta_path.insert(0, Blocked())
    import esper
    from esper.cli.main import COMMANDS, build_parser, main

    for module in pkgutil.walk_packages(esper.__path__, "esper."):
        if not module.name.startswith("esper.gui"):
            importlib.import_module(module.name)
    for command in COMMANDS:
        build_parser([command.name])
    try:
        main(["gui"])
    except SystemExit as e:
        print(e)
    """
)


def test_without_qt():
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    assert "pip install 'esper[gui]'" in result.stdout
