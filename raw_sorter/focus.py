"""Where the camera focused, read from the maker note of Canon and Nikon RAW files."""
from __future__ import annotations

import struct
from functools import lru_cache


Point = tuple[float, float, float, float]


def _read(path: str) -> tuple[list[Point], int]:
    """The focus points as the sensor saw them, and how the camera was held (EXIF orientation)."""
    with open(path, "rb") as f:
        data = f.read(1 << 20)

    def table(start: int, at: int | None = None) -> dict[int, int]:
        """Where the value of each tag is, for the TIFF directory at ``at`` (the first one by default)."""
        at = start + (number(start + 4) if at is None else at)
        count = struct.unpack_from(end + "H", data, at)[0]
        return {struct.unpack_from(end + "H", data, at + 2 + 12 * i)[0]: at + 10 + 12 * i for i in range(count)}

    number = lambda at: struct.unpack_from(end + "I", data, at)[0]
    if data[4:8] == b"ftyp":                        # CR3: the main tags and the maker note are TIFFs of their own
        base, start = data.index(b"CMT1") + 4, data.index(b"CMT3") + 4
        end = "<" if data[base:base + 2] == b"II" else ">"
        main, note = table(base), table(start)
    else:
        start, end = 0, "<" if data[:2] == b"II" else ">"
        main = table(0)
        maker = number(table(0, number(main[0x8769]))[0x927C])
        if data[maker:maker + 6] == b"Nikon\0":
            turn = struct.unpack_from(end + "H", data, main[0x0112])[0] if 0x0112 in main else 1
            start, end = maker + 10, "<" if data[maker + 10:maker + 12] == b"II" else ">"
            return _nikon(data, start + number(table(start)[0xB7]), end), turn
        note = table(0, maker)
    turn = struct.unpack_from(end + "H", data, main[0x0112])[0] if 0x0112 in main else 1
    at = note[0x26]
    return _canon(struct.unpack_from(f"{end}{number(at - 4)}h", data, start + number(at))), turn


def _canon(d: tuple[int, ...]) -> list[Point]:
    n, wide, high = d[2], d[6] & 0xFFFF, d[7] & 0xFFFF
    widths, heights, xs, ys = (d[8 + i * n:8 + (i + 1) * n] for i in range(4))
    used = d[8 + 4 * n:8 + 4 * n + (n + 15) // 16]
    return [(0.5 + xs[i] / wide, 0.5 - ys[i] / high, widths[i] / wide, heights[i] / high)
            for i in range(n) if used[i // 16] >> (i % 16) & 1]


def _nikon(data: bytes, at: int, end: str) -> list[Point]:
    """Mirrorless cameras and live view give the place; the viewfinder points of an SLR are not places in the photo."""
    place = {b"03": 0x2A, b"04": 0x3E}.get(data[at:at + 2])
    if place is None or data[at + 7] != 1:
        return []
    wide, high, x, y, w, h = struct.unpack_from(end + "6H", data, at + place)
    return [(x / wide, y / high, w / wide, h / high)] if x and y else []


@lru_cache(maxsize=64)
def focus_points(path: str) -> tuple[Point, ...]:
    """The focus points used: centre, width and height in fractions of the upright photo. Empty when unknown."""
    try:
        points, turn = _read(path)
    except (OSError, ValueError, KeyError, IndexError, ZeroDivisionError, struct.error):
        return ()
    turned = {3: lambda x, y, w, h: (1 - x, 1 - y, w, h), 6: lambda x, y, w, h: (1 - y, x, h, w),
              8: lambda x, y, w, h: (y, 1 - x, h, w)}.get(turn)
    return tuple(turned(*p) for p in points) if turned else tuple(points)
