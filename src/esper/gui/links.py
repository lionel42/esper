"""Open ``esper://`` links (``esper.link``) in the GUI.

- ``apply_link``: select the run and compound (target, rt) of a link;
- ``send_to_running`` / ``LinkServer``: one esper per user receives the links, so that
  clicking a link shows it in the esper already open instead of starting another one.
"""

from __future__ import annotations

import getpass
import os

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from esper.gui.selection import Selection
from esper.link import Link, LinkError

TIMEOUT_MS = 2000


def server_name() -> str:
    """The local socket of the user's esper (one per user): in $XDG_RUNTIME_DIR, which
    only the user can reach; without one, a name in the temporary directory (/tmp, where
    another user could create it first)."""
    name = f"esper-links-{getpass.getuser()}"
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime and os.path.isdir(runtime):
        return os.path.join(runtime, name)
    return name


def find_measurement(selection: Selection, run: str) -> int:
    """measurement_id of a run by name (the last one if the name repeats)."""
    data = selection.data
    names = data.measurements["name"]
    ids = names.index[names == run]
    if not len(ids):
        raise LinkError(f"run {run} is not in {data.data_dir}")
    return int(ids[-1])


def apply_link(selection: Selection, link: Link) -> str | None:
    """Select what the link points at; returns a note for the status bar (or None).

    Raises ``LinkError`` when the run or the compound does not exist (nothing changed).
    """
    data = selection.data
    if link.run is not None:
        measurement_id = find_measurement(selection, link.run)
    elif selection.measurement_id is not None:
        measurement_id = selection.measurement_id
    else:
        raise LinkError("the link names no run (run=...)")

    note = None
    if link.cmp is not None:
        if link.cmp not in data.compounds(measurement_id).index:
            name = data.measurements.loc[measurement_id, "name"]
            raise LinkError(f"{name} has no compound {link.cmp}")
        selection.select_compound(measurement_id, link.cmp)
        if link.rt is not None:
            selection.select_rt(link.rt)
    elif link.target is not None:
        target = data.target_index.target_of(link.target)
        if target is None and link.target in data.targets.index:
            target = link.target
        if target is not None:
            selection.select_target_in(measurement_id, target)
            if link.rt is not None:
                selection.select_rt(link.rt)
        elif link.rt is not None:
            note = f"{link.target} is not a target: showing rt {link.rt:g} s"
            selection.select_position(measurement_id, link.rt)
        else:
            raise LinkError(f"{link.target} is not a target (and the link has no rt)")
    elif link.rt is not None:
        selection.select_position(measurement_id, link.rt)
    else:
        selection.select_measurement(measurement_id)
    if link.mass is not None:
        selection.select_mass(link.mass)
    return note


def send_to_running(url: str | None) -> bool:
    """Give a link to the esper already running for this user (``url`` None: only
    check that one runs); False if there is none."""
    socket = QLocalSocket()
    socket.connectToServer(server_name())
    if not socket.waitForConnected(TIMEOUT_MS):
        return False
    if url is not None:
        socket.write(url.encode() + b"\n")
        socket.flush()
        socket.waitForBytesWritten(TIMEOUT_MS)
    socket.disconnectFromServer()
    if socket.state() != QLocalSocket.LocalSocketState.UnconnectedState:
        socket.waitForDisconnected(TIMEOUT_MS)
    return True


class LinkServer(QObject):
    """Receives the links sent by ``send_to_running`` (``received``: one per link)."""

    received = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.server.newConnection.connect(self._on_new_connection)
        self._buffers: dict[QLocalSocket, bytes] = {}

    def listen(self) -> bool:
        """Start receiving; False if not possible (another esper receives them). A
        socket file left by a crashed esper (no esper answers) is removed."""
        name = server_name()
        if self.server.listen(name):
            return True
        # not the socket of an esper started meanwhile (it would then never receive)
        if send_to_running(None):
            return False
        QLocalServer.removeServer(name)
        return self.server.listen(name)

    def _on_new_connection(self) -> None:
        while self.server.hasPendingConnections():
            socket = self.server.nextPendingConnection()
            self._buffers[socket] = b""
            socket.readyRead.connect(lambda s=socket: self._read(s))
            socket.disconnected.connect(lambda s=socket: self._finish(s))
            # Data may have arrived (and the client gone) before the signals were connected
            self._read(socket)
            if socket.state() == QLocalSocket.LocalSocketState.UnconnectedState:
                self._finish(socket)

    def _read(self, socket: QLocalSocket) -> None:
        if socket in self._buffers:
            self._buffers[socket] += bytes(socket.readAll())

    def _finish(self, socket: QLocalSocket) -> None:
        data = self._buffers.pop(socket, None)
        if data is None:
            return
        data += bytes(socket.readAll())
        socket.deleteLater()
        for line in data.decode(errors="replace").splitlines():
            if line.strip():
                self.received.emit(line.strip())
