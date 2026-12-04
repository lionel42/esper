"""esper:// links: made and parsed (esper.link), opened in the GUI (esper.gui.links),
given on the command line (esper gui) and registered by esper install."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pytest

from esper.link import Link, LinkError, make_link, parse_link

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# --- esper.link -------------------------------------------------------------------


def test_make_link_is_readable_and_parses_back():
    url = make_link(
        "261130.0643.air.1", cmp=229, data_dir="/media/Shuttle/TOF-Data/esper"
    )
    assert url == (
        "esper://open?dir=/media/Shuttle/TOF-Data/esper&run=261130.0643.air.1&cmp=229"
    )
    assert parse_link(url) == Link(
        data_dir=Path("/media/Shuttle/TOF-Data/esper"),
        run="261130.0643.air.1",
        cmp=229,
    )


def test_target_names_are_quoted_for_markdown():
    """No space or parentheses in the URL: it stays one markdown link target."""
    url = make_link("r", target="2-/3-methylhexane (+2,3-DMP)", rt=1821.5, mass=43)
    assert " " not in url and "(" not in url and ")" not in url
    link = parse_link(url)
    assert (link.target, link.rt, link.mass) == (
        "2-/3-methylhexane (+2,3-DMP)",
        1821.5,
        43,
    )
    assert (
        Link(run="r", target="x y", rt=2.0).url()
        == "esper://open?run=r&target=x%20y&rt=2"
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://open?run=r",
        "esper://close?run=r",
        "esper://open?run=r&cmp=abc",
        "esper://open?run=r&colour=red",
        "esper://open?rt=12",  # an rt needs a run
    ],
)
def test_invalid_links(url):
    with pytest.raises(LinkError):
        parse_link(url)


def test_short_form_and_empty_link():
    assert parse_link("esper:open?run=r&cmp=3") == Link(run="r", cmp=3)
    assert parse_link("ESPER://open") == Link()


# --- esper gui command line -----------------------------------------------------------


def gui_args(*argv):
    from esper.cli import gui

    parser = argparse.ArgumentParser()
    gui.add_arguments(parser)
    return gui.parse_location(parser.parse_args(list(argv)))


def test_gui_options_make_a_link(monkeypatch, tmp_path):
    monkeypatch.setenv("ESPER_DATA_DIR", str(tmp_path))
    # Without a data directory given, the link has none: the esper already open
    # decides (else $ESPER_DATA_DIR / the last one, in the GUI)
    assert gui_args("--run", "r", "--cmp", "5") == (None, Link(run="r", cmp=5))
    # Without a link, as before: $ESPER_DATA_DIR
    assert gui_args() == (tmp_path.resolve(), None)


def test_gui_data_dir_and_link_as_from_the_desktop_entry(tmp_path):
    """The desktop entry runs ``esper gui [DATA_DIR] %u``."""
    data_dir, link = gui_args(str(tmp_path), "esper://open?run=r&target=CFC-12")
    assert data_dir == tmp_path.resolve()
    assert link == Link(data_dir=tmp_path.resolve(), run="r", target="CFC-12")
    # The link's own dir wins; options complete the link
    _, link = gui_args(str(tmp_path), "esper://open?dir=/x&run=r", "--mass", "69")
    assert link == Link(data_dir=Path("/x"), run="r", mass=69)


def test_gui_rejects_two_links():
    with pytest.raises(SystemExit):
        gui_args("esper://open?run=a", "esper://open?run=b")


# --- esper install ------------------------------------------------------------------


def test_install_registers_the_link_handler(monkeypatch, tmp_path):
    from esper import install

    monkeypatch.setattr(install, "esper_executable", lambda: Path("/opt/bin/esper"))
    calls = []
    monkeypatch.setattr(install, "_run", lambda *command: calls.append(command))
    install.install(False, prefix=tmp_path)
    entry = (tmp_path / "share/applications/esper.desktop").read_text()
    assert "Exec=/opt/bin/esper gui %u\n" in entry
    assert "MimeType=x-scheme-handler/esper;\n" in entry
    # A given prefix does not touch the user's default handler
    assert not [c for c in calls if c[0] == "xdg-mime"]


# --- GUI: apply_link ------------------------------------------------------------------


@pytest.fixture
def selection(tmp_path):
    from esper import db
    from esper.gui.data import EsperData
    from esper.gui.selection import Selection

    con = db.connect(tmp_path, create=True)
    for mid, name in ((1, "240101.1200.air.1"), (2, "240102.1200.air.1")):
        con.execute(
            "INSERT INTO measurement (measurement_id, name, acq_datetime, source_dir,"
            " source_mtime, source_size, imported_at) VALUES (?, ?, ?, '', 0, 0, '')",
            (mid, name, f"2024-01-0{mid}T12:00:00"),
        )
        for idx, (cname, rt, mass) in enumerate(
            [("CFC12", 300.0 + mid, 85), ("Unknown X", 400.0, 57)]
        ):
            con.execute(
                "INSERT INTO compound (measurement_id, compound_idx, rt_mean_s,"
                " valid_candidate, compound_name, prominence_sum) VALUES (?, ?, ?, 1, ?, 1)",
                (mid, idx, rt, cname),
            )
            con.execute(
                "INSERT INTO peak (measurement_id, peak_idx, compound_idx, mass, rt_s,"
                " height, prominence) VALUES (?, ?, ?, ?, ?, 1, 1)",
                (mid, idx, idx, mass, rt),
            )
    con.execute("INSERT INTO target (name, ri) VALUES ('CFC-12', NULL)")
    con.execute("INSERT INTO target_ion (name, rank, mass) VALUES ('CFC-12', 0, 85)")
    con.execute("INSERT INTO target_alias (alias, name) VALUES ('CFC12', 'CFC-12')")
    con.commit()
    con.close()
    data = EsperData(tmp_path)
    sel = Selection(data)
    sel.select_compound(2, 1)  # something selected before the link
    yield sel
    data.close()


def state(sel):
    return (sel.measurement_id, sel.compound_idx, sel.target, sel.mass, sel.rt)


def test_link_to_a_compound(selection):
    from esper.gui.links import apply_link

    assert apply_link(selection, Link(run="240101.1200.air.1", cmp=0)) is None
    assert state(selection) == (1, 0, "CFC-12", 85, 301.0)
    # cmp without run: in the run shown; mass and rt override
    apply_link(selection, Link(cmp=1, mass=43, rt=401.0))
    assert state(selection) == (1, 1, None, 43, 401.0)


def test_link_to_a_target_and_to_an_rt(selection):
    from esper.gui.links import apply_link

    # By alias, in another run than the one shown
    apply_link(selection, Link(run="240101.1200.air.1", target="CFC12"))
    assert state(selection) == (1, 0, "CFC-12", 85, 301.0)
    # An rt: no compound, whatever was selected
    apply_link(selection, Link(run="240102.1200.air.1", rt=1693.0, mass=56))
    assert state(selection) == (2, None, None, 56, 1693.0)
    assert selection.candidate is None
    # Not a target but an rt: goes there, with a note
    note = apply_link(selection, Link(run="240101.1200.air.1", target="Ms_X", rt=5.0))
    assert "not a target" in note
    assert state(selection)[:3] == (1, None, None)


@pytest.mark.parametrize(
    "link",
    [
        Link(run="999999.0000.air.1", cmp=0),
        Link(run="240101.1200.air.1", cmp=99),
        Link(run="240101.1200.air.1", target="Ms_X"),
    ],
)
def test_bad_links_change_nothing(selection, link):
    from esper.gui.links import apply_link

    before = state(selection)
    with pytest.raises(LinkError):
        apply_link(selection, link)
    assert state(selection) == before


# --- GUI: one esper receives the links --------------------------------------------


def test_links_go_to_the_running_esper(monkeypatch):
    from PySide6 import QtWidgets

    from esper.gui import links

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(links, "server_name", lambda: f"esper-test-{os.getpid()}")
    assert not links.send_to_running("esper://open?run=a")  # none running

    server = links.LinkServer()
    assert server.listen()
    received = []
    server.received.connect(received.append)
    assert links.send_to_running(None)  # only checks: nothing received
    assert links.send_to_running("esper://open?run=a&cmp=1")
    deadline = time.monotonic() + 5
    while not received and time.monotonic() < deadline:
        app.processEvents()
    assert received == ["esper://open?run=a&cmp=1"]
    server.server.close()


def test_link_socket_in_the_runtime_dir(tmp_path, monkeypatch):
    """The socket in $XDG_RUNTIME_DIR (only the user can reach it), else a name in the
    temporary directory."""
    pytest.importorskip("PySide6")
    from esper.gui import links

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert links.server_name().startswith(str(tmp_path) + os.sep)
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    assert os.sep not in links.server_name()
