"""Read the spectral libraries in a background thread, without blocking the GUI."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, QThread, Signal

from esper.gui.settings import settings_manager
from esper.libraries import LibraryCollection

logger = logging.getLogger(__name__)


class _LoadThread(QThread):
    progress = Signal(str, int, int)  # library, files done, files total

    def __init__(self, collection: LibraryCollection, libraries: list[str]) -> None:
        super().__init__()
        self.collection = collection
        self.libraries = libraries
        self.failed: list[str] = []  # read once the thread finished

    def run(self) -> None:
        for name in self.libraries:
            try:
                self.collection.load(
                    name,
                    lambda done, total, name=name: self.progress.emit(
                        name, done, total
                    ),
                )
            except Exception:
                logger.exception(f"Could not read library {name}")
                self.failed.append(name)


class LibraryLoader(QObject):
    """Loads the libraries of the current settings in the background.

    Panels call ``ensure()``: True if the libraries are ready, otherwise the
    loading starts (if not running yet) and ``loaded`` is emitted at the end,
    when they can redraw. A library that could not be read is not read again (each
    ``loaded`` would start it again) until the libraries change in the settings.
    """

    progress = Signal(str, int, int)  # library, files done, files total
    busy = Signal(bool)
    loaded = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._thread: _LoadThread | None = None
        self._pending_all = False
        # the libraries that could not be read, of that collection
        self._failed: set[str] = set()
        self._failed_in: LibraryCollection | None = None

    @property
    def libraries(self) -> LibraryCollection:
        return settings_manager().libraries

    def has_failed(self, library: str) -> bool:
        """Whether the library could not be read (see the log)."""
        return self._failed_in is self.libraries and library in self._failed

    def _missing(self, all_libraries: bool) -> list[str]:
        """The libraries not read yet, without those that could not be read."""
        libraries = self.libraries
        if libraries is not self._failed_in:  # changed in the settings: tried again
            self._failed_in, self._failed = libraries, set()
        return [n for n in libraries.missing(all_libraries) if n not in self._failed]

    def ensure(self, all_libraries: bool = False) -> bool:
        """Are the enabled (or all) libraries read (or could not be)? If not, start
        reading them."""
        missing = self._missing(all_libraries)
        if not missing:
            return True
        if self._thread is not None:
            # Running: read the others afterwards
            self._pending_all |= all_libraries
            return False
        self._thread = _LoadThread(self.libraries, missing)
        self._thread.progress.connect(self.progress)
        self._thread.finished.connect(self._on_finished)
        self.busy.emit(True)
        self._thread.start()
        return False

    def _on_finished(self) -> None:
        if self._thread.collection is self._failed_in:
            self._failed.update(self._thread.failed)
        self._thread.deleteLater()
        self._thread = None
        pending_all, self._pending_all = self._pending_all, False
        # Libraries changed in the settings meanwhile, or more were asked for
        if self._missing(pending_all):
            self.ensure(pending_all)
        if self._thread is None:
            self.busy.emit(False)
        self.loaded.emit()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.wait()


_loader: LibraryLoader | None = None


def library_loader() -> LibraryLoader:
    global _loader
    if _loader is None:
        _loader = LibraryLoader()
    return _loader
