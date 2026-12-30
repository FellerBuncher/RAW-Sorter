"""Opens photos in RAW Developer, the follow-up app that turns the RAW files into JPEGs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .store import data_dir

PAGE = "https://github.com/FellerBuncher/RAW-Developer/releases/latest"
KEY = r"Software\Microsoft\Windows\CurrentVersion\App Paths\RAWDeveloper.exe"


def find() -> Path | None:
    """The installed RAWDeveloper.exe: where its installer says it is, or else the usual place."""
    places = []
    if sys.platform == "win32":
        import winreg
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                places.append(winreg.QueryValue(root, KEY))
            except OSError:
                pass
    places.append(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "RAW Developer", "RAWDeveloper.exe"))
    return next((Path(p) for p in places if p and os.path.isfile(p)), None)


def settings() -> dict:
    """The preferences of RAW Developer; empty if it is not there."""
    home = os.environ.get("RAW_DEVELOPER_HOME") or Path(os.environ.get("LOCALAPPDATA", "")) / "RAWDeveloper"
    try:
        found = json.loads((Path(home) / "settings.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def last_export() -> tuple[Path | None, Path | None]:
    """The folder RAW Developer last exported automatically, and where the photos went; None if they are gone."""
    auto = settings().get("auto")
    places = [auto.get(k) if isinstance(auto, dict) else None for k in ("source", "output")]
    return tuple(Path(p) if isinstance(p, str) and p and os.path.isdir(p) else None for p in places)


def start(exe: Path, folder: Path, photo: Path | None = None, only: list[Path] | None = None) -> None:
    """Open the folder with this photo selected, or ``only`` some photos of it."""
    how = ["--browse"]
    if only:                                    # in a file: there may be more than fit on a command line
        chosen = data_dir() / "develop.txt"
        chosen.write_text("\n".join(map(str, only)), "utf-8")
        how = ["--only", str(chosen)]
    # Both apps bring their own Qt: ours must not leak into the other one.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QT_", "QML", "_PYI_"))}
    subprocess.Popen([str(exe), str(folder)] + (["--select", str(photo)] if photo else []) + how, env=env, cwd=exe.parent)
