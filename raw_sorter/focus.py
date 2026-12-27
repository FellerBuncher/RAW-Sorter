"""Where the camera focused, read from the maker note of Canon RAW files."""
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


@lru_cache(maxsize=64)
def focus_points(path: str) -> tuple[tuple[float, float, float, float], ...]:
    """The focus points used: centre, width and height in fractions of the upright photo. Empty when unknown."""
    try:
        d, turn = _canon(path)
        n, wide, high = d[2], d[6] & 0xFFFF, d[7] & 0xFFFF
        widths, heights, xs, ys = (d[8 + i * n:8 + (i + 1) * n] for i in range(4))
        used = d[8 + 4 * n:8 + 4 * n + (n + 15) // 16]
        points = [(0.5 + xs[i] / wide, 0.5 - ys[i] / high, widths[i] / wide, heights[i] / high)
                  for i in range(n) if used[i // 16] >> (i % 16) & 1]
    except (OSError, ValueError, KeyError, IndexError, ZeroDivisionError, struct.error):
        return ()
    turned = {3: lambda x, y, w, h: (1 - x, 1 - y, w, h), 6: lambda x, y, w, h: (1 - y, x, h, w),
              8: lambda x, y, w, h: (y, 1 - x, h, w)}.get(turn)
    return tuple(turned(*p) for p in points) if turned else tuple(points)
