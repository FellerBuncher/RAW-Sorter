"""Updates straight from the GitHub releases of this project.

Asks GitHub for the latest release; if it is newer, downloads RAWSorter-Setup.exe and runs it silently over the
installed copy, which then starts the new version. A private repository (or no internet) simply reports nothing.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO = "FellerBuncher/RAW-Sorter"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"
ASSET = "RAWSorter-Setup.exe"


@dataclass
class Release:
    version: str
    url: str          # installer download, "" when the release has none
    notes: str
    page: str


def parse(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3]) or (0,)


def newer(latest: str, current: str) -> bool:
    return parse(latest) > parse(current)


def _get(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"User-Agent": "RAW-Sorter-updater",
                                               "Accept": "application/vnd.github+json"})
    return urllib.request.urlopen(req, timeout=timeout)


def latest(timeout: float = 8) -> Release | None:
    """The latest published release, or None (offline, private repository, rate limit...)."""
    try:
        with _get(API, timeout) as r:
            data = json.load(r)
    except (OSError, ValueError):
        return None
    url = next((a.get("browser_download_url", "") for a in data.get("assets", []) if a.get("name") == ASSET), "")
    return Release(data.get("tag_name", "0"), url, data.get("body") or "", data.get("html_url") or PAGE)


def check(current: str, timeout: float = 8) -> Release | None:
    """The latest release if it is newer than `current`."""
    rel = latest(timeout)
    return rel if rel and newer(rel.version, current) else None


def installed() -> bool:
    """True when running as the installed program (not from source), so it can update itself."""
    return bool(getattr(sys, "frozen", False)) and sys.platform == "win32"


def download(url: str, progress: Callable[[int, int], None] | None = None) -> Path:
    for old in Path(tempfile.gettempdir()).glob("rawsorter-update-*"):     # earlier downloads
        shutil.rmtree(old, ignore_errors=True)
    dest = Path(tempfile.mkdtemp(prefix="rawsorter-update-")) / ASSET
    with _get(url, 30) as r, open(dest, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 16):
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    if total and done != total:
        raise OSError(f"download incomplete ({done} of {total} bytes)")
    return dest


def install(setup: Path) -> None:
    """Start the installer detached; the caller quits so its files can be replaced."""
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    log = Path(tempfile.gettempdir()) / "RAWSorter-update.log"     # what went wrong, if anything
    subprocess.Popen([str(setup), "/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS",
                      "/FORCECLOSEAPPLICATIONS", f"/LOG={log}", "/RELAUNCH=1"],
                     creationflags=flags, close_fds=True, cwd=os.path.dirname(setup))
