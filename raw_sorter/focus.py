"""Where the camera focused, read from the maker note of Canon and Nikon RAW files.

Canon: every focus point and which ones were used. Nikon: the focus area of mirrorless (Z) cameras and of
live view shots (AFInfo2); a DSLR's viewfinder only records a point number whose layout differs per model.
"""
from __future__ import annotations

import struct
from functools import lru_cache


def _canon(path: str) -> tuple[tuple[int, ...], int]:
    """Canon's own block about the autofocus as 16-bit numbers, and how the camera was held (EXIF orientation)."""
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
        note = table(0, number(table(0, number(main[0x8769]))[0x927C]))
    turn = struct.unpack_from(end + "H", data, main[0x0112])[0] if 0x0112 in main else 1
    at = note[0x26]
    return struct.unpack_from(f"{end}{number(at - 4)}h", data, start + number(at)), turn


# Where AFImageWidth, AFImageHeight, AFAreaXPosition (centre), ...Y, AFAreaWidth, AFAreaHeight sit in
# Nikon's AFInfo2, per version: DSLR live view, Z 6/Z 7 generation, Z 8/Z 9 and later.
NIKON_AF = {b"0100": 0x10, b"0101": 0x10, b"0300": 0x2A, b"0400": 0x3E}


def _nikon(path: str) -> tuple[list[tuple[float, float, float, float]], int]:
    """The focus area from Nikon's AFInfo2 (maker note tag 0xB7), and how the camera was held."""
    with open(path, "rb") as f:
        data = f.read(1 << 20)

    def entries(base: int, order: str, at: int) -> dict[int, int]:
        count = struct.unpack_from(order + "H", data, base + at)[0]
        return {struct.unpack_from(order + "H", data, base + at + 2 + 12 * i)[0]: base + at + 2 + 12 * i
                for i in range(count)}

    order = "<" if data[:2] == b"II" else ">"
    u32 = lambda at, o=order: struct.unpack_from(o + "I", data, at)[0]   # noqa: E731
    main = entries(0, order, u32(4))
    turn = struct.unpack_from(order + "H", data, main[0x0112] + 8)[0] if 0x0112 in main else 1
    note = u32(entries(0, order, u32(main[0x8769] + 8))[0x927C] + 8)
    if data[note:note + 6] != b"Nikon\0":
        raise ValueError("not a Nikon maker note")
    base = note + 10                                    # the maker note is a TIFF of its own
    nord = "<" if data[base:base + 2] == b"II" else ">"
    tag = entries(base, nord, u32(base + 4, nord))[0xB7]
    af = data[base + u32(tag + 8, nord):][:u32(tag + 4, nord)]
    at = NIKON_AF.get(af[:4])
    if at is None or (af[:4] in (b"0100", b"0101") and not af[4]):     # DSLR viewfinder: no position
        return [], turn
    wide, high, x, y, w, h = struct.unpack_from(nord + "6H", af, at)
    if not (100 < wide and 100 < high and 0 < x <= wide and 0 < y <= high):
        return [], turn
    return [(x / wide, y / high, (w or wide * 0.04) / wide, (h or high * 0.06) / high)], turn


def _canon_points(path: str) -> tuple[list[tuple[float, float, float, float]], int]:
    d, turn = _canon(path)
    n, wide, high = d[2], d[6] & 0xFFFF, d[7] & 0xFFFF
    widths, heights, xs, ys = (d[8 + i * n:8 + (i + 1) * n] for i in range(4))
    used = d[8 + 4 * n:8 + 4 * n + (n + 15) // 16]
    return [(0.5 + xs[i] / wide, 0.5 - ys[i] / high, widths[i] / wide, heights[i] / high)
            for i in range(n) if used[i // 16] >> (i % 16) & 1], turn


@lru_cache(maxsize=64)
def focus_points(path: str) -> tuple[tuple[float, float, float, float], ...]:
    """The focus points used: centre, width and height in fractions of the upright photo. Empty when unknown."""
    points, turn = [], 1
    for read in ((_nikon, _canon_points) if path.lower().endswith((".nef", ".nrw")) else (_canon_points, _nikon)):
        try:
            points, turn = read(path)
            break
        except (OSError, ValueError, KeyError, IndexError, ZeroDivisionError, struct.error):
            continue
    if not points:
        return ()
    turned = {3: lambda x, y, w, h: (1 - x, 1 - y, w, h), 6: lambda x, y, w, h: (1 - y, x, h, w),
              8: lambda x, y, w, h: (y, 1 - x, h, w)}.get(turn)
    return tuple(turned(*p) for p in points) if turned else tuple(points)
