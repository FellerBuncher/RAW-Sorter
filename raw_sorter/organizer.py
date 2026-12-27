"""Keep the output folder in step with the ratings: Sorted/<kind>/<stars>/photo.

``sync`` places new photos and moves already sorted ones when their rating or
kind changes, so corrections show up in the folders right away. RAW+JPEG pairs
and XMP sidecars travel along. Ratings (and the kind and names as keywords) go into XMP,
which Lightroom, Bridge, Capture One, darktable and digiKam read; unsharp = -1
(Lightroom: "Rejected").
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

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
        photo.with_suffix(".xmp").write_text(xmp(rating, keyword, exposure), encoding="utf-8")
        return
    text = old[0].read_text(encoding="utf-8", errors="replace")
    if MARK in text:
        text = xmp(rating, keyword, exposure)
    else:
        text = set_rating_in_xmp(text, rating)
        if exposure is not None:
            text = set_exposure_in_xmp(text, exposure)
    old[0].write_text(text, encoding="utf-8")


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


def _transfer(src: Path, folder: Path, op) -> Path:
    """Copy/move a photo plus its sidecars and RAW+JPEG partner into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    dest, i = folder / src.name, 1
    while dest.exists():
        dest, i = folder / f"{src.stem}_{i}{src.suffix}", i + 1
    extras = sidecars(src) + companions(src)
    op(str(src), str(dest))
    for e in extras:
        op(str(e), str(dest.with_name(dest.stem + e.name[len(src.stem):])))
    return dest


@dataclass
class SyncResult:
    placed: dict = field(default_factory=dict)     # photo -> where it is now in the output
    changed: int = 0
    errors: list = field(default_factory=list)


def sync(items: Sequence[tuple], output: Path | None, placed: dict | None = None, action: str = "copy",
         write_xmp: bool = True, group: bool = True, progress: Callable[[int, int], None] | None = None,
         record: Callable[[str, str], None] | None = None) -> SyncResult:
    """Make the output match ``items`` = [(photo, rating, kind[, names[, exposure]]), ...].

    action: "copy" (originals untouched), "move", or "xmp" (nothing moves, the
    ratings are written next to the originals). ``placed`` remembers where each
    photo went last time, so a changed rating moves that file instead of copying again. Photos that are
    already inside the output (you opened the sorted folder) stay put or move within it, never copied.
    ``record(photo, dest)`` is called after every transfer, so nothing is forgotten if the app closes mid-way.
    """
    res = SyncResult(placed=dict(placed or {}))
    output = output.resolve() if output else None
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
                if in_output and cur.resolve().parent == folder:
                    if write_xmp and not up_to_date(cur, names, ev):   # newly named / corrected
                        write_rating(cur, rating, keyword, ev)
                    continue
                if in_output or (cur is not None and cur.exists() and not src.exists()):
                    dest = _transfer(cur, folder, shutil.move)       # re-sort within the output
                else:
                    dest = _transfer(src, folder, shutil.move if action == "move" else shutil.copy2)
                if write_xmp or ev is not None:
                    write_rating(dest, rating, keyword, ev)
                res.placed[path] = str(dest)
                if record:
                    record(path, str(dest))
            res.changed += 1
        except Exception as exc:  # noqa: BLE001
            res.errors.append(f"{src.name}: {exc}")
        if progress:
            progress(n, len(items))
    return res
