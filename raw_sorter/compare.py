"""Which RAW files have no exported JPEG or TIFF? For the photos whose export you threw away: adjust those by hand."""
from __future__ import annotations

import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

from . import exif
from .loader import IMAGE_EXTENSIONS, RAW_EXTENSIONS
from .organizer import _transfer

Tell = Callable[[int, int], None]


def _files(folder: Path, recursive: bool, kinds: set[str], skip: Path | None = None) -> list[Path]:
    return sorted(p for p in (folder.rglob("*") if recursive else folder.glob("*"))
                  if p.suffix.lower() in kinds and p.is_file() and not (skip and skip in p.parents))


def _parts(stem: str) -> Iterable[str]:
    """The names inside a file name, longest first: IMG_1-2 -> IMG_1-2, IMG_1, ... Exports can have a number,
    a version or a date added to the name of the photo."""
    ends = [0, *(at for m in re.finditer(r"[^0-9a-z]+", stem) for at in m.span()), len(stem)]
    found = {stem[a:b] for a in ends for b in ends if a < b}
    return sorted(found, key=len, reverse=True)


def missing(raw_folder: Path, export_folder: Path, recursive: bool = True, skip: Path | None = None,
            tell: Tell = lambda done, total: None) -> tuple[list[Path], int]:
    """The RAW files without an export, and how many RAW files there are.

    An export belongs to a RAW file if it has its name and was taken at the same moment (if both say when: cameras
    start again at IMG_0001). If several RAW files qualify, the one in the same sub-folder comes first. A RAW file
    that was renamed since is recognised by the moment and the camera."""
    raws = _files(raw_folder, recursive, RAW_EXTENSIONS, skip)
    by_name: dict[str, list[Path]] = defaultdict(list)
    for p in raws:
        by_name[p.stem.lower()].append(p)
    beside = {(p.parent, p.stem.lower()) for p in raws}                  # the camera's own JPEG next to a RAW is no export
    exports = [p for p in _files(export_folder, recursive, IMAGE_EXTENSIONS) if (p.parent, p.stem.lower()) not in beside]
    found: set[Path] = set()
    later: list[list[Path]] = []
    nameless = []
    for n, p in enumerate(exports, 1):
        name = next((part for part in _parts(p.stem.lower()) if part in by_name), None)
        if name:
            shot = exif.read(p)
            fits = [r for r in by_name[name] if not shot or not (own := exif.read(r)) or own.when == shot.when]
            place = os.path.normcase(p.parent.relative_to(export_folder))
            here = [r for r in fits if os.path.normcase(r.parent.relative_to(raw_folder)) == place]
            if here:
                found.update(here)
            elif fits:
                later.append(fits)
        elif shot := exif.read(p):
            nameless.append(shot)
        if n % 20 == 0 or n == len(exports):
            tell(n, len(exports))
    for fits in later:                                                   # exported without sub-folders: one export, one photo
        if free := [r for r in fits if r not in found]:
            found.add(free[0])
    if nameless:
        moments = defaultdict(list)
        for r in raws:
            if shot := exif.read(r):
                moments[shot].append(r)
        for shot in nameless:
            if len(same := moments[shot]) == 1:                          # a burst without fractions of a second says too little
                found.add(same[0])
    return [p for p in raws if p not in found], len(raws)


def _identical(a: Path, b: Path) -> bool:
    try:
        x, y = a.stat(), b.stat()
    except OSError:
        return False
    return x.st_size == y.st_size and abs(x.st_mtime - y.st_mtime) < 3          # memory cards count in steps of 2 seconds


def collect(photos: list[Path], raw_folder: Path, target: Path, move: bool, tell: Tell = lambda done, total: None,
            record: Callable[[str, str], None] | None = None) -> tuple[dict[Path, Path], list[str]]:
    """Copy or move photos to ``target``, in the same sub-folders, with their XMP files and camera JPEGs. Nothing is
    ever overwritten. Returns photo -> where it is now, and what went wrong."""
    done, errors = {}, []
    for n, p in enumerate(photos, 1):
        folder = target / p.parent.relative_to(raw_folder)
        try:
            if not move and _identical(p, folder / p.name):              # copied before
                done[p] = folder / p.name
            else:
                done[p] = _transfer(p, folder, shutil.move if move else shutil.copy2)
                if move and record:
                    record(str(p), str(done[p]))
        except Exception as exc:  # noqa: BLE001  (go on with the others)
            errors.append(f"{p.name}: {exc}")
        tell(n, len(photos))
    return done, errors
