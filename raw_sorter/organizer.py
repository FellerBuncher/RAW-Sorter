"""Keep the output folder in step with the ratings: Sorted/<kind>/<stars>/photo.

``sync`` places new photos and moves already sorted ones when their rating or
kind changes, so corrections show up in the folders right away. RAW+JPEG pairs
and XMP sidecars travel along. With a ``rename`` pattern the files are named after
when they were taken: 2026-06-27_10-04-15_00_EOS 7D Mark II.CR2. Ratings (and the kind and names as keywords) go into XMP,
which Lightroom, Bridge, Capture One, darktable and digiKam read; unsharp = -1
(Lightroom: "Rejected").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from . import exif, safe
from .classify import LABELS
from .loader import companions
from .scoring import UNSHARP

FOLDERS = {5: "5 stars", 4: "4 stars", 3: "3 stars", 2: "2 stars", 1: "1 star", UNSHARP: "Unsharp"}
MARK = 'x:xmptk="RAW Sorter"'
XMP = """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" {mark}>
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/" xmp:Rating="{rating}"{crs}>{kw}</rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


CRS = 'xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"'


def _ev(ev: float) -> str:
    return f'crs:Exposure2012="{ev:+.2f}"'


def xmp(rating: int, keywords: Sequence[str] | str | None = None, exposure: float | None = None) -> str:
    """Our sidecar: rating, keywords (the kind, the people and subject types you named) and an exposure
    correction, which Lightroom / Camera Raw apply to the RAW file (the RAW itself is never changed)."""
    keywords = [keywords] if isinstance(keywords, str) else [k for k in keywords or [] if k]
    kw = ("<dc:subject><rdf:Bag>" + "".join(f"<rdf:li>{_esc(k)}</rdf:li>" for k in keywords) +
          "</rdf:Bag></dc:subject>") if keywords else ""
    crs = f'\n    {CRS} crs:ProcessVersion="11.0" {_ev(exposure)} crs:HasSettings="True"' if exposure is not None else ""
    return XMP.format(mark=MARK, rating=-1 if rating == UNSHARP else rating, kw=kw, crs=crs)


def set_exposure_in_xmp(text: str, ev: float) -> str:
    """Change only the exposure of someone else's sidecar (e.g. one Lightroom wrote)."""
    if re.search(r'crs:Exposure2012="[^"]*"', text):
        return re.sub(r'crs:Exposure2012="[^"]*"', _ev(ev), text, count=1)
    if re.search(r"<crs:Exposure2012>[^<]*</crs:Exposure2012>", text):
        return re.sub(r"<crs:Exposure2012>[^<]*</crs:Exposure2012>", f"<crs:Exposure2012>{ev:+.2f}</crs:Exposure2012>",
                      text, count=1)
    m = re.search(r"<rdf:Description\b", text)
    if not m:
        return text
    extra = ("" if "xmlns:crs=" in text else f" {CRS}") + ("" if "crs:ProcessVersion" in text else ' crs:ProcessVersion="11.0"')
    return f"{text[:m.end()]}{extra} {_ev(ev)}{text[m.end():]}"


def sidecars(photo: Path) -> list[Path]:
    found = {c.resolve(): c for c in (photo.with_suffix(".xmp"), photo.with_suffix(".XMP"), Path(f"{photo}.xmp"))
             if c.exists()}
    return list(found.values())


def set_rating_in_xmp(text: str, rating: int) -> str:
    """Change only the rating of someone else's sidecar."""
    v = str(-1 if rating == UNSHARP else rating)
    for pattern, repl in ((r'xmp:Rating="[^"]*"', f'xmp:Rating="{v}"'),
                          (r"<xmp:Rating>[^<]*</xmp:Rating>", f"<xmp:Rating>{v}</xmp:Rating>")):
        if re.search(pattern, text):
            return re.sub(pattern, repl, text, count=1)
    m = re.search(r"<rdf:Description\b", text)
    if not m:
        return xmp(rating)
    ns = "" if 'xmlns:xmp="' in text else ' xmlns:xmp="http://ns.adobe.com/xap/1.0/"'
    return f'{text[:m.end()]}{ns} xmp:Rating="{v}"{text[m.end():]}'


def write_rating(photo: Path, rating: int, keyword: Sequence[str] | str | None = None,
                 exposure: float | None = None) -> None:
    """Our own sidecars are rewritten (rating, keywords, exposure), anyone else's only get the new rating
    (and the exposure correction, if you made one)."""
    old = sidecars(photo)
    if not old:
        safe.write_text(photo.with_suffix(".xmp"), xmp(rating, keyword, exposure))
        return
    text = old[0].read_text(encoding="utf-8", errors="replace")
    if MARK in text:
        text = xmp(rating, keyword, exposure)
    else:
        text = set_rating_in_xmp(text, rating)
        if exposure is not None:
            text = set_exposure_in_xmp(text, exposure)
    safe.write_text(old[0], text)


def up_to_date(photo: Path, names: Sequence[str] = (), exposure: float | None = None) -> bool:
    """Does the photo's sidecar already carry these names and this exposure correction?"""
    if not names and exposure is None:
        return True
    old = sidecars(photo)
    text = old[0].read_text(encoding="utf-8", errors="replace") if old else ""
    return (all(f"<rdf:li>{_esc(n)}</rdf:li>" in text for n in names) and
            (exposure is None or _ev(exposure) in text or f">{exposure:+.2f}<" in text))


def target_folder(output: Path, rating: int, kind: str | None, group: bool = True) -> Path:
    return (output / LABELS.get(kind, kind) if group and kind else output) / FOLDERS[rating]


def _same(a: Path, b: Path) -> bool:
    try:
        return a.exists() and a.samefile(b)
    except OSError:
        return False


def _transfer(src: Path, folder: Path, op, stem: tuple | None = None) -> Path:
    """Copy/move a photo plus its sidecars and RAW+JPEG partner into ``folder``; ``stem`` (see exif.plan)
    renames it, taking the next number up when the name is taken by another photo. All of it or nothing."""

    def name(i: int) -> str:
        if stem:
            return exif.file_name(stem, i, src.suffix)
        return src.name if i == 0 else f"{src.stem}_{i}{src.suffix}"

    folder.mkdir(parents=True, exist_ok=True)

    files, i = [src, *sidecars(src), *companions(src)], 0
    while True:
        dest = folder / name(i)
        if _same(dest, src):
            return src                              # already there under this name
        targets = [dest, *(dest.with_name(dest.stem + e.name[len(src.stem):]) for e in files[1:])]
        if not any(t.exists() and not _same(t, f) for f, t in zip(files, targets)):
            break
        i += 1
    done = []
    try:
        for f, t in zip(files, targets):
            op(f, t)
            done.append((f, t))
    except OSError:
        for f, t in reversed(done):                 # back to how it was
            safe.move(t, f) if op is safe.move else t.unlink()
        raise
    return dest


def rename(files: dict[str, Path], pattern: str, originals: dict[str, str] | None = None,
           record: Callable[[str, str], None] | None = None) -> tuple[dict[str, Path], list[str]]:
    """Rename photos where they are (with their sidecars and JPEG partner). Returns photo -> new file, errors."""
    done, errors = {}, []
    for key, stem in exif.plan(files, pattern, originals).items():
        f = files[key]
        try:
            new = _transfer(f, f.parent, safe.move, stem)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{f.name}: {exc}")
            continue
        if new != f:
            done[key] = new
            if record:
                record(key, str(new))
    return done, errors


@dataclass
class SyncResult:
    placed: dict = field(default_factory=dict)     # photo -> where it is now in the output
    changed: int = 0
    errors: list = field(default_factory=list)


def sync(items: Sequence[tuple], output: Path | None, placed: dict | None = None, action: str = "copy",
         write_xmp: bool = True, group: bool = True, progress: Callable[[int, int], None] | None = None,
         record: Callable[[str, str], None] | None = None, rename: str = "",
         originals: dict[str, str] | None = None) -> SyncResult:
    """Make the output match ``items`` = [(photo, rating, kind[, names[, exposure]]), ...].

    action: "copy" (originals untouched), "move", or "xmp" (nothing moves, the
    ratings are written next to the originals). ``placed`` remembers where each
    photo went last time, so a changed rating moves that file instead of copying again. Photos that are
    already inside the output (you opened the sorted folder) stay put or move within it, never copied.
    ``record(photo, dest)`` is called after every transfer, so nothing is forgotten if the app closes mid-way.
    ``rename``: a name pattern (exif.PRESETS) for the files, from their EXIF date, time and camera; photos
    without a date keep their name. ``originals``: photo -> its first file name, for {original}.
    """
    res = SyncResult(placed=dict(placed or {}))
    output = output.resolve() if output else None
    stems: dict = {}
    if rename and action != "xmp" and output is not None:
        here = {p: Path(p) if Path(p).exists() else Path(res.placed.get(p, p)) for p, *_ in items}
        stems = exif.plan(here, rename, originals)
    for n, (path, rating, kind, *rest) in enumerate(items, 1):
        names = list(rest[0]) if rest else []
        ev = rest[1] if len(rest) > 1 else None
        src, keyword = Path(path), [LABELS.get(kind, kind)] * bool(kind) + names
        try:
            if action == "xmp":
                write_rating(src, rating, keyword, ev)
            else:
                folder = target_folder(output, rating, kind, group)
                cur = Path(res.placed[path]) if path in res.placed else None
                if (cur is None or not cur.exists()) and src.exists() and output in src.resolve().parents:
                    cur = src                                          # already inside the output
                in_output = cur is not None and cur.exists() and output in cur.resolve().parents
                stem = stems.get(path)
                if in_output and cur.resolve().parent == folder:
                    if stem and (new := _transfer(cur, folder, safe.move, stem)) != cur:   # renamed in place
                        cur = res.placed[path] = new
                        if record:
                            record(path, str(new))
                        res.changed += 1
                    if write_xmp and not up_to_date(cur, names, ev):   # newly named / corrected
                        write_rating(cur, rating, keyword, ev)
                    continue
                if in_output or (cur is not None and cur.exists() and not src.exists()):
                    dest = _transfer(cur, folder, safe.move, stem)  # re-sort within the output
                else:
                    dest = _transfer(src, folder, safe.move if action == "move" else safe.copy, stem)
                res.placed[path] = str(dest)
                if record:                                             # first of all: this is where it is now
                    record(path, str(dest))
                if write_xmp or ev is not None:
                    write_rating(dest, rating, keyword, ev)
            res.changed += 1
        except Exception as exc:
            res.errors.append(f"{src.name}: {exc}")
        if progress:
            progress(n, len(items))
    return res
