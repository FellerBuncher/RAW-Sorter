"""Careful with files, and never silent when something unexpected happens. RAW Developer has the same module."""
from __future__ import annotations

import errno
import faulthandler
import logging
import os
import shutil
import sqlite3
import stat
import sys
import threading
import time
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path

IN_USE = {32, 33}                    # Windows: another program is using the file
_crashes = None                      # stays open as long as the app runs


def patiently(action: Callable, *args, seconds: float = 3):
    """Windows refuses while a file is open, also in this app or a virus scanner: try again for a moment."""
    start = time.monotonic()
    while True:
        try:
            return action(*args)
        except PermissionError as exc:
            if time.monotonic() - start > (seconds if getattr(exc, "winerror", 0) in IN_USE else seconds / 6):
                raise
            time.sleep(0.05)


def _remove(path: Path) -> None:
    try:
        patiently(os.unlink, path)
    except PermissionError:
        os.chmod(path, stat.S_IWRITE)                          # locked on the camera
        os.unlink(path)


def _finish(part: Path, target: Path, action: Callable) -> None:
    try:
        patiently(action, part, target)
    except OSError:
        _remove(part)
        raise


def replace(part: Path, target: Path) -> None:
    """Put a finished file in its place, also over an older one. If that fails, ``part`` is cleaned up."""
    _finish(part, target, os.replace)


def write_text(path: Path, text: str) -> None:
    """The old file stays complete until the new one is, whatever happens in between."""
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(text, encoding="utf-8")
    except OSError:
        part.unlink(missing_ok=True)
        raise
    replace(part, path)


def _new_name(source: Path, target: Path) -> None:
    if target.exists() and not target.samefile(source):
        raise FileExistsError(errno.EEXIST, "There is a file with this name already", str(target))
    os.rename(source, target)


def copy(source: Path, target: Path) -> None:
    """Never over another file, and never half a file."""
    part = target.with_name(target.name + ".part")
    try:
        patiently(shutil.copy2, source, part)
    except OSError:
        if part.exists():
            _remove(part)
        raise
    _finish(part, target, _new_name)


def move(source: Path, target: Path) -> None:
    """Never over another file; if it fails the file is still where it was, and only there."""
    try:
        patiently(_new_name, source, target)
    except OSError as exc:
        if exc.errno != errno.EXDEV:                           # to another disk
            raise
        copy(source, target)
        try:
            _remove(source)
        except OSError:
            _remove(target)
            raise


def database(path: Path, schema: str) -> sqlite3.Connection:
    """Open it, or put a damaged one aside and start a new one: the app has to start."""
    for attempt in range(2):
        db = sqlite3.connect(path, timeout=30, check_same_thread=False)
        try:
            db.executescript(schema)
            return db
        except sqlite3.DatabaseError as exc:
            db.close()
            if attempt or type(exc) is not sqlite3.DatabaseError:          # locked or a full disk is something else
                raise
            aside = path.with_name(f"{path.name}.damaged-{time.strftime('%Y%m%d-%H%M%S')}")
            patiently(os.replace, path, aside)
            logging.getLogger(__name__).error("%s was damaged (%s); it is now %s", path.name, exc, aside.name)
    raise AssertionError


def watch(folder: Path, tell: Callable[[str], None]) -> None:
    """Unexpected errors, in any thread, go to errors.log and to ``tell`` (called in that thread); the app goes on."""
    global _crashes
    handler = RotatingFileHandler(folder / "errors.log", maxBytes=500_000, backupCount=1, encoding="utf-8", delay=True)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.setLevel(logging.WARNING)
    logging.getLogger().addHandler(handler)
    if _crashes is None:
        _crashes = open(folder / "crash.log", "a", encoding="utf-8")        # noqa: SIM115
        faulthandler.enable(_crashes)

    def caught(kind, exc, trace, _thread=None) -> None:
        if issubclass(kind, KeyboardInterrupt):
            return sys.__excepthook__(kind, exc, trace)
        logging.getLogger("unexpected").error("", exc_info=(kind, exc, trace))
        try:
            tell(f"Something went wrong: {exc or kind.__name__} (details are in errors.log)")
        except RuntimeError:                                   # the window is closed already
            pass

    sys.excepthook = caught
    threading.excepthook = lambda a: caught(*a)
