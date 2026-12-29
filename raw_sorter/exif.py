"""When a photo was taken and with which camera, straight from the file's EXIF (no extra tools).

TIFF-based RAW (CR2, NEF, ARW, DNG, ORF, RW2, PEF, ...), Canon CR3 (EXIF in its CMT boxes) and
anything with an embedded EXIF block (RAF, JPEG) are read; plain images go through Pillow.
Also builds the file names from a pattern such as ``{date}_{time}_{nr}_{camera}``
-> ``2026-06-27_10-04-15_00_EOS 7D Mark II.CR2``.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

MAKE, MODEL, DATETIME, EXIF_IFD, ORIGINAL, SUBSEC = 0x010F, 0x0110, 0x0132, 0x8769, 0x9003, 0x9291
WANT = {MAKE, MODEL, DATETIME, ORIGINAL, SUBSEC}
_cache: dict[tuple, Shot | None] = {}


@dataclass(frozen=True)
class Shot:
    when: str           # 2026-06-27 10:04:15
    subsec: float       # fraction of the second, to keep a burst in order
    make: str           # Canon
    model: str          # EOS 7D Mark II (the make left off)


def _tiff(buf: bytes, base: int = 0) -> dict[int, str]:
    """The text tags we want from a TIFF structure starting at ``base`` (IFD0 and the Exif IFD)."""
    order = {b"II": "<", b"MM": ">"}.get(buf[base:base + 2])
    if not order or len(buf) < base + 8:
        return {}
    tags: dict[int, str] = {}

    def ifd(off: int, depth: int) -> None:
        p0 = base + off
        if depth > 2 or off < 8 or p0 + 2 > len(buf):
            return
        for i in range(min(struct.unpack_from(order + "H", buf, p0)[0], 400)):
            p = p0 + 2 + 12 * i
            if p + 12 > len(buf):
                return
            tag, typ, count = struct.unpack_from(order + "HHI", buf, p)
            if tag == EXIF_IFD and typ in (4, 13):
                ifd(struct.unpack_from(order + "I", buf, p + 8)[0], depth + 1)
            elif tag in WANT and typ == 2 and count < 256:
                at = p + 8 if count <= 4 else base + struct.unpack_from(order + "I", buf, p + 8)[0]
                text = buf[at:at + count].split(b"\0")[0].decode("latin-1").strip()
                if text:
                    tags.setdefault(tag, text)

    ifd(struct.unpack_from(order + "I", buf, base + 4)[0], 0)
    return tags


def _from_bytes(buf: bytes) -> dict[int, str]:
    tags = _tiff(buf)
    for box in (b"CMT1", b"CMT2"):                  # Canon CR3: IFD0 and the Exif IFD as TIFFs in boxes
        if (i := buf.find(box)) > 0:
            tags = {**_tiff(buf, i + 4), **tags}
    if ORIGINAL not in tags and (i := buf.find(b"Exif\0\0")) >= 0:   # RAF, JPEG and the rest
        tags = {**_tiff(buf, i + 6), **tags}
    return tags


def _pillow(path: Path) -> dict[int, str]:
    from PIL import Image
    with Image.open(path) as im:
        ex = im.getexif()
        tags = {k: str(v) for k, v in ex.items() if k in WANT}
        tags.update({k: str(v) for k, v in ex.get_ifd(EXIF_IFD).items() if k in WANT})
    return tags


def _clean(text: str) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", text)
    return re.sub(r"\s+", " ", text).strip(" .")


def model_name(make: str, model: str) -> str:
    """'Canon' + 'Canon EOS 7D Mark II' -> 'EOS 7D Mark II'; 'NIKON CORPORATION' + 'NIKON D850' -> 'D850'."""
    brand = (make.split() or [""])[0]
    if brand and model.lower().startswith(brand.lower() + " "):
        model = model[len(brand) + 1:]
    return _clean(model)


def read(path: Path) -> Shot | None:
    """Date, time and camera of a photo, or None when the file has no capture date."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _cache:
        return _cache[key]
    tags: dict[int, str] = {}
    try:
        with open(path, "rb") as f:
            buf = f.read(256 * 1024)
            tags = _from_bytes(buf)
            if ORIGINAL not in tags and len(buf) == 256 * 1024:   # tags further in: look a bit wider
                tags = _from_bytes(buf + f.read(3 * 1024 * 1024))
        if ORIGINAL not in tags and path.suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff", ".png"}:
            tags = {**tags, **_pillow(path)}
    except Exception:  # noqa: BLE001  (damaged file: keep its name)
        pass
    when = tags.get(ORIGINAL) or tags.get(DATETIME) or ""
    m = re.match(r"(\d{4})[:\-](\d\d)[:\-](\d\d)[ T](\d\d):(\d\d):(\d\d)", when)
    shot = None
    if m and m.group(1) != "0000":
        sub = re.sub(r"\D", "", tags.get(SUBSEC, ""))
        make = _clean((tags.get(MAKE, "").split() or [""])[0])
        shot = Shot("{}-{}-{} {}:{}:{}".format(*m.groups()), float(f"0.{sub}") if sub else 0.0,
                    make.title() if make.isupper() else make, model_name(tags.get(MAKE, ""), tags.get(MODEL, "")))
    if len(_cache) > 50_000:
        _cache.clear()
    _cache[key] = shot
    return shot


DEFAULT = "{date}_{time}_{nr}_{camera}"
PRESETS = [DEFAULT, "{date}_{time}_{nr}", "{camera}_{date}_{time}_{nr}", "{year}{month}{day}_{hour}{minute}{second}_{nr}",
           "{date}_{original}", "{date}_{time}_{original}"]
TOKENS = {   # token: (button text, what it means)
    "{date}": ("Date", "2026-06-27"), "{time}": ("Time", "10-04-15"), "{nr}": ("Nr", "00, 01, … within the same name"),
    "{camera}": ("Camera", "EOS 7D Mark II"), "{make}": ("Make", "Canon"), "{original}": ("Original name", "IMG_1234"),
    "{year}": ("Year", "2026"), "{month}": ("Month", "06"), "{day}": ("Day", "27"),
    "{hour}": ("Hour", "10"), "{minute}": ("Minute", "04"), "{second}": ("Second", "15"),
}
EXAMPLE = Shot("2026-06-27 10:04:15", 0.0, "Canon", "EOS 7D Mark II")


def render(pattern: str, shot: Shot, original: str) -> tuple[str, str, bool]:
    """(text before the number, text after it, number optional). Without {nr} in the pattern a number
    is only added when two photos would get the same name."""
    d, tm = shot.when.split(" ")
    y, mo, dd = d.split("-")
    h, mi, s = tm.split(":")
    values = {"{date}": d, "{time}": f"{h}-{mi}-{s}", "{year}": y, "{month}": mo, "{day}": dd, "{hour}": h,
              "{minute}": mi, "{second}": s, "{camera}": shot.model, "{make}": shot.make, "{original}": original}
    text = pattern.strip() or DEFAULT
    for token, value in values.items():
        text = text.replace(token, value)
    text = re.sub(r"\{[^{}]*\}", "", text.replace("{nr}", "\0"))                 # unknown {tokens}
    text = re.sub(r'[<>:"/\\|?*\x01-\x1f]', "-", text)                          # not allowed in file names
    pre, nr, post = text.partition("\0")
    tidy = lambda x: re.sub(r"([_\-. ])\1+", r"\1", x)                          # noqa: E731  "__" when empty
    if not nr:
        return tidy(pre).strip(" ._-") or original, "", True
    return tidy(pre).lstrip(" ._-"), tidy(post).rstrip(" ._-"), False


def file_name(stem: tuple, extra: int, suffix: str) -> str:
    """The name for ``stem`` = (before, number, after, optional), ``extra`` numbers further up."""
    pre, n, post, optional = stem
    n += extra
    if optional:
        return f"{pre}{f'_{n:02d}' if n else ''}{post}{suffix}"
    return f"{pre}{n:02d}{post}{suffix}"


def example(pattern: str, suffix: str = ".CR2") -> str:
    pre, post, optional = render(pattern, EXAMPLE, "IMG_1234")
    return file_name((pre, 0, post, optional), 0, suffix)


def plan(files: dict[str, Path], pattern: str = DEFAULT, originals: dict[str, str] | None = None) -> dict[str, tuple]:
    """photo -> stem for ``file_name``. Photos that would get the same name are numbered 00, 01, … in
    the order they were shot (time, fraction of the second, then the camera's own file number), so the
    numbers stay as low as possible. Photos without a capture date are left out (they keep their name)."""
    groups: dict[tuple, list] = {}
    for key, f in files.items():
        if shot := read(f):
            original = (originals or {}).get(key) or Path(key).stem
            groups.setdefault(render(pattern, shot, original), []).append((shot.when, shot.subsec, Path(f).name.lower(), key))
    return {key: (pre, n, post, optional)
            for (pre, post, optional), shots in groups.items() for n, (*_, key) in enumerate(sorted(shots))}
