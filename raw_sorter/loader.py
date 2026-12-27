"""Finding photos and loading a fast preview.

RAW files of all major brands embed a camera-rendered JPEG preview, usually
full size; decoding it is 10-50x faster than developing the RAW data.
"""
from __future__ import annotations

import io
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


def _raw(path: Path, edge: int) -> Image.Image:
    import rawpy
    with rawpy.imread(str(path)) as raw:
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumb = None
        if thumb is not None:
            img = (_open(io.BytesIO(thumb.data), edge) if thumb.format == rawpy.ThumbFormat.JPEG
                   else Image.fromarray(thumb.data).convert("RGB"))
            if max(img.size) >= 1000:
                return img
        return Image.fromarray(raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8))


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
