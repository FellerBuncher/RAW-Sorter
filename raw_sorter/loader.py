"""Finding photos and loading a fast preview.

RAW files of all major brands embed a camera-rendered JPEG preview, usually
full size; decoding it is 10-50x faster than developing the RAW data.
"""
from __future__ import annotations

import io
import struct
from pathlib import Path

from PIL import Image, ImageOps

RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".orf", ".ori",
    ".rw2", ".rwl", ".pef", ".dng", ".srw", ".3fr", ".fff", ".iiq", ".x3f", ".erf", ".mef",
    ".mos", ".kdc", ".dcr",
}  # Canon, Nikon, Sony, Fujifilm, Olympus/OM, Panasonic/Leica, Pentax, DNG, Samsung, Hasselblad, ...
JPEG_EXTENSIONS = {".jpg", ".jpeg"}
IMAGE_EXTENSIONS = JPEG_EXTENSIONS | {".tif", ".tiff", ".png"}


class LoadError(Exception):
    pass


def _open(src, edge: int) -> Image.Image:
    img = Image.open(src)
    img.draft("RGB", (edge, edge))    # JPEG: decode at 1/2, 1/4 or 1/8 scale
    img.load()
    return ImageOps.exif_transpose(img).convert("RGB")


def _embedded(path: Path, edge: int) -> Image.Image:
    """The largest JPEG preview stored in a TIFF-based RAW file (NEF, CR2, ARW, DNG, ...), read without the
    RAW library: for cameras newer than it, like Nikon's High Efficiency NEF."""
    with open(path, "rb") as f:
        data = f.read(1 << 20)
        order = {b"II": "<", b"MM": ">"}.get(data[:2])
        if order is None:
            raise ValueError("not a TIFF-based RAW file")
        u16 = lambda at: struct.unpack_from(order + "H", data, at)[0]   # noqa: E731
        u32 = lambda at: struct.unpack_from(order + "I", data, at)[0]   # noqa: E731
        found, todo, seen = [], [u32(4)], set()
        while todo and len(seen) < 32:
            at = todo.pop()
            if at in seen or not 8 <= at < len(data) - 2:
                continue
            seen.add(at)
            tags = {}
            for i in range(min(u16(at), 300)):
                p = at + 2 + 12 * i
                if p + 12 > len(data):
                    break
                tag, typ, count = u16(p), u16(p + 2), u32(p + 4)
                tags[tag] = u32(p + 8) if typ == 4 or count > 1 else (u16(p + 8) if typ == 3 else u32(p + 8))
                if tag == 0x014A:                     # SubIFDs: where the full-size preview usually is
                    todo += [u32(p + 8)] if count == 1 else [u32(u32(p + 8) + 4 * k) for k in range(min(count, 8))]
            if 0x0201 in tags and 0x0202 in tags:
                found.append((tags[0x0202], tags[0x0201]))
            if at + 6 + 12 * u16(at) <= len(data) and (nxt := u32(at + 2 + 12 * u16(at))):
                todo.append(nxt)                     # the next directory (IFD1: a smaller preview)
        for size, start in sorted(found, reverse=True):
            f.seek(start)
            jpeg = f.read(size)
            if jpeg[:2] == b"\xff\xd8":
                return _open(io.BytesIO(jpeg), edge)
    raise ValueError("no preview in the file")


def _raw(path: Path, edge: int) -> Image.Image:
    import rawpy
    try:
        raw = rawpy.imread(str(path))
    except Exception:  # noqa: BLE001  (a camera the RAW library does not know yet)
        return _embedded(path, edge)
    with raw:
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumb = None
        if thumb is not None:
            img = (_open(io.BytesIO(thumb.data), edge) if thumb.format == rawpy.ThumbFormat.JPEG
                   else Image.fromarray(thumb.data).convert("RGB"))
            if max(img.size) >= 1000:
                return img
        try:
            return Image.fromarray(raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8))
        except Exception:  # noqa: BLE001  (known camera, but its RAW data cannot be decoded, e.g. HE NEF)
            return _embedded(path, edge)


def load_preview(path: Path, edge: int = 1600) -> Image.Image:
    ext = path.suffix.lower()
    if ext not in RAW_EXTENSIONS | IMAGE_EXTENSIONS:
        raise LoadError(f"Unsupported file type: {path.name}")
    try:
        return _raw(path, edge) if ext in RAW_EXTENSIONS else _open(path, edge)
    except Exception as exc:  # corrupt or truncated files
        raise LoadError(f"{path.name}: {exc}") from exc


def companions(photo: Path) -> list[Path]:
    """JPEGs shot together with a RAW file (same name): they travel with it."""
    if photo.suffix.lower() not in RAW_EXTENSIONS:
        return []
    return [p for p in photo.parent.glob(photo.stem + ".*")
            if p.suffix.lower() in JPEG_EXTENSIONS and p.stem == photo.stem]


def find_photos(folder: Path, recursive: bool = False, include_images: bool = False,
                skip: Path | None = None) -> list[Path]:
    """RAW files (plus JPEG/TIFF/PNG if asked), minus JPEGs of RAW+JPEG pairs and
    anything inside ``skip`` (the output folder)."""
    exts = RAW_EXTENSIONS | (IMAGE_EXTENSIONS if include_images else set())
    if skip is not None:
        skip, here = skip.resolve(), folder.resolve()
        if skip == here or skip in here.parents:     # you opened the sorted folder itself: review it
            skip = None
    files = [p for p in (folder.rglob("*") if recursive else folder.glob("*"))
             if p.suffix.lower() in exts and p.is_file()
             and not (skip and skip in p.parents)]
    raws = {(p.parent, p.stem.lower()) for p in files if p.suffix.lower() in RAW_EXTENSIONS}
    return sorted(p for p in files
                  if p.suffix.lower() in RAW_EXTENSIONS or (p.parent, p.stem.lower()) not in raws)
