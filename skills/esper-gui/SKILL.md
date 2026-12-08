---
name: esper-gui
description: Make a small improvement to the esper GUI (src/esper/gui, PySide6 + pyqtgraph) in the user's checkout ~/gitlabs/esper - a label, tooltip, column, color, menu entry or option, panel layout or sizing, a setting, or a display bug - in the style of the code, with a headless test, a before/after screenshot of the real data (offscreen, read-only, the user's settings copied), docs/GUI.md updated, and ruff + the GUI tests run. Use when the user asks to change, tweak, fix or improve something they see in esper gui. Not for processing changes (detection, fitting, identification: esper-fix) nor new views or database changes (plan those with the user first).
---

# Small GUI improvements in esper

Interactive: the user asks for a change they see (or want to see) in `esper gui`, you make it
in their checkout and show it. Keep it **small**: one request, the fewest files, no refactor
of what is around it. If it turns out to need a new view, a database or schema change, a
change of the processing results, or touching more than ~4 modules, stop and say what it would
take before going on.

## Rules

- Edit `~/gitlabs/esper` in place, on `main` (no branch, no worktree). If it is on another
  branch or has uncommitted changes in the files you need, say so before touching them.
- **Never commit or push**: the user does. End with a suggested commit message.
- Python is always `/home/coli/envs/tof-refactor/bin/python` (also for pytest and ruff:
  `/home/coli/envs/tof-refactor/bin/ruff`), never the bare `python`/`pytest`/`esper` on PATH.
- The data directory (`/media/Shuttle/TOF-Data/esper`) is only read: the GUI opens the
  database read-only, and the screenshot script below does not write anything there. Do not
  click through dialogs that write (identification, refit) on the real data.
- Never edit the user's `~/.config/esper/settings.json`.

## 1. Find the code

Read `docs/GUI.md` (what the user sees, and the "GUI structure" section) and then only the
modules concerned. Map:

| What | Where |
|---|---|
| tabs (toolbar + panel stack, View menu) | `gui/views/` (`base.py`: `add_panel`, `left=True`) |
| one plot / table for the selection | `gui/panels/` (`base.py`: `BasePanel`, `watches`, `invalidate()`, `redraw()`) |
| tables (columns, sort, filter, widths) | `gui/panels/table.py` (`TablePanel`: `columns`, `load()`, `current_key()`, `select()`) |
| chromatogram curves, overlays, labels | `gui/panels/chromatogram.py`, `chromatogram_items.py`, `chromatogram_info.py`, `relative_chromatogram.py`, `gui/plotting.py` |
| axes, ranges, ticks | `gui/plot_axes.py` |
| colors, symbols, thresholds | `gui/style.py` (never hard-code a color in a panel) |
| shared state (run, compound, mass, rt) | `gui/selection.py` (`changed` signal with the set of fields) |
| settings (saved) and their dialog | `gui/settings.py` (`Settings` dataclass, `to_json`/`from_json`), `gui/settings_dialog.py` |
| menus, status bar, startup | `gui/main_window.py` |
| database / chromatogram queries, caches | `gui/data.py` (`EsperData`) |
| esper:// links | `esper/link.py`, `gui/links.py` |

`grep -rn` the text the user sees (a label, a menu entry, a column title) to land on the code.

## 2. Screenshot before

When the change is visible, take a screenshot of the current state first, on a run and
compound that show it (ask the user, or take the newest air run and a found target):

```
/home/coli/envs/tof-refactor/bin/python ~/gitlabs/esper/skills/esper-gui/scripts/screenshot.py \
    SCRATCH/before.png --link 'esper://open?run=RUN&target=CFC-11' [--view 0-3] \
    [--widget ChromatogramPanel] [--size 1600x1000] [--wait 3] [--settings 'key=json']
```

Qt runs offscreen with the code of `src/` (not the installed esper), and a temporary copy of
the user's settings (`--settings` overrides one key of the copy). `--link` takes `run`, `cmp`,
`target`, `rt`, `mass` (`esper.link`); `--view` 0 Chromatograms, 1 Results, 2 Search, 3 Mass
calibration; `--widget` grabs one panel (a wrong name lists the visible esper widgets). Look
at the PNG (Read) before changing anything: check that it shows what the user means.
Menus and dialogs cannot be grabbed this way: test them (step 4) instead.

## 3. Change it in the style of the module

- Read the module docstring and the neighbouring code first; same names, same comment style
  (short, saying why), same structure. Keep the diff to the request.
- Panels: redraw only in `redraw()`; when the panel's own option changes, call
  `self.invalidate()` (not `redraw()` directly). Add to `watches` only the selection fields
  the panel really depends on.
- Tables: a new column goes in `columns` of the `TablePanel` subclass and its value in
  `load()`; widths and sorting are shared in `table.py`.
- A new persistent option: a field with a default in `Settings` (`from_json` drops unknown
  keys, missing ones take the default, and an enum field falls back to its default; a dict or
  list field needs its own type check there, like `panels`), and the widget in
  `settings_dialog.py` or a checkable menu action, as the similar options do.
- Colors / symbols / thresholds: in `style.py`, reused by name.
- Pull the logic you add out of the widget into a plain function when you can (as
  `masses_instead_of_main`, `centered_text`): it is then testable without a database.
- No new dependencies.

## 4. Test

Add or extend a test in `tests/test_gui_<topic>.py` (look for the closest existing one:
`test_gui_overlays.py`, `test_gui_table_widths.py`, `test_gui_table_filters.py`,
`test_gui_settings.py`, `test_plot_axes.py`, `test_selection.py`). Pattern:

```python
import os
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
```

Synthetic data only (no access to the data directory). Test the behaviour the user asked for
(the value shown, the column present, the option saved and read back, the menu in sync), not
Qt itself. A one-line text or color change needs no test. Then:

```
cd ~/gitlabs/esper
/home/coli/envs/tof-refactor/bin/python -m pytest tests/test_gui_*.py tests/test_plot_axes.py tests/test_selection.py tests/test_link.py -q
/home/coli/envs/tof-refactor/bin/ruff check src tests
/home/coli/envs/tof-refactor/bin/ruff format --check src tests
```

(~30 s.) Run the whole `tests/` too if you touched `gui/data.py`, `selection.py` or anything
outside `gui/`. Fix what fails, including formatting (`ruff format` on your files only).

## 5. Screenshot after, and docs

- Same screenshot command to `SCRATCH/after.png`; look at both and check the change is there
  and nothing else moved (clipped labels, empty panels, a column squeezed). Fix and redo if not.
- Also open the GUI headless on another run type (a tank or std run) or an edge case (no
  compound selected, a run not fitted) when the change could break there.
- If the behaviour the user sees changed, update `docs/GUI.md` in its style (short, what you
  see and how to use it, the setting name). A pure fix of a display bug needs no doc.

## 6. Report

Concise, in this order:

- What changed for the user: one or two lines (how to use it, the setting name if any).
- The screenshots **in the chat**, as markdown images with their absolute path, each with a
  one-line caption saying what to look at:
  `![before](/abs/path/before.png)`, then the after one(s) (one per mode or edge case shown).
- Anything you noticed but left alone, and uncommitted changes of the user in the files you
  touched: one line each.
- A suggested commit message in the style of the log (`git log --oneline`: short, lower case,
  e.g. `fix table stretching`).

Do not list the files changed nor the tests run: only say so when a test or ruff fails.
