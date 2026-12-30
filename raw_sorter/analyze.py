"""Measurements per photo: sharpness, exposure, subject, composition, kind.

The frame is split into tiles; "subject" tiles have clearly more contrast than
the typical tile (sky, blurred background). Sharpness is measured on the most
detailed subject tiles, on the eyes of faces, and across the whole frame;
scoring.py uses the one that matters for the kind of photo.
"""
from __future__ import annotations

import io
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image, ImageFilter

from .loader import load_preview

EDGE, TILE, THUMB = 1600, 32, 320   # analysis size, tile size, thumbnail size (px)
VERSION = 4                         # bump when measurements change: the cache is redone


@dataclass
class Analysis:
    path: str
    width: int = 0
    height: int = 0
    sharpness: float = 0.0          # detail on the sharpest quarter of the subject
    sharpness_global: float = 0.0   # detail across the frame (75th percentile tile)
    sharpness_face: float = 0.0     # detail around the eyes of the biggest face
    acutance: float = 0.0           # subject detail relative to its contrast
    noise: float = 0.0              # detail of the background
    subject_fraction: float = 0.0
    subject_brightness: float = 0.0
    brightness: float = 0.0
    clipped_highlights: float = 0.0
    clipped_shadows: float = 0.0
    cx: float = 0.5                 # subject centre (fractions of the frame)
    cy: float = 0.5
    edge_touch: float = 0.0         # 0..1, how much the subject runs into the frame edges
    tilt: float = 0.0               # degrees the horizon / horizontal lines lean
    tilt_v: float = 0.0             # degrees vertical lines lean
    horizon: float = 0.0            # strength of horizontal lines (0..1)
    verticals: float = 0.0          # strength of vertical lines (0..1)
    eye_y: float = 0.0              # height of the eyes of the biggest face (0 = top)
    focus_x: float = 0.5            # where the focus-check crop is taken
    focus_y: float = 0.5
    category: str = "other"
    category_confidence: float = 0.0
    category_scores: dict = field(default_factory=dict)
    faces: list = field(default_factory=list)
    n_faces: int = 0
    face_fraction: float = 0.0
    sky_fraction: float = 0.0
    green_fraction: float = 0.0
    chroma: float = 0.2
    box: list = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])   # subject bounds (x0, y0, x1, y1)
    embed: str = ""                 # fingerprint of the subject's look (names.py)
    face_embeds: list = field(default_factory=list)  # fingerprint per face, biggest first
    version: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Analysis":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def _lap(a: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a)
    out[1:-1, 1:-1] = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    return out


def _blocks(a: np.ndarray, b: int) -> np.ndarray:
    ny, nx = a.shape[0] // b, a.shape[1] // b
    return a[: ny * b, : nx * b].reshape(ny, b, nx, b).swapaxes(1, 2)


def _top_detail(lap_var: np.ndarray, frac: float = 0.25) -> tuple[float, np.ndarray]:
    k = max(1, math.ceil(frac * lap_var.size))
    idx = np.argsort(lap_var.ravel())[-k:]
    return float(np.sqrt(lap_var.ravel()[idx].mean())), idx


def _line(g: np.ndarray) -> tuple[float, float]:
    """Lean (degrees) and strength (0..1) of the dominant horizontal edge, e.g. a horizon:
    the strongest edge of every column, with a straight line fitted through them."""
    gy = np.abs(np.diff(g, axis=0))
    ys, mags = gy.argmax(axis=0).astype(float), gy.max(axis=0)
    xs = np.arange(len(ys), dtype=float)
    keep = mags > max(4.0, 0.5 * float(np.median(mags)))
    for _ in range(3):                       # refit without outliers
        if keep.sum() < 0.3 * len(ys):
            return 0.0, 0.0
        slope, icpt = np.polyfit(xs[keep], ys[keep], 1)
        keep &= np.abs(ys - (slope * xs + icpt)) < max(2.0, 0.02 * g.shape[0])
    return float(-np.degrees(np.arctan(slope))), float(keep.mean())


def _lines(gray: np.ndarray) -> tuple[float, float, float, float]:
    """Lean and strength of the horizon and of the dominant vertical edge."""
    small = Image.fromarray(gray[::4, ::4].astype(np.uint8))
    g = np.asarray(small.filter(ImageFilter.GaussianBlur(2)), np.float32)
    tilt, horizon = _line(g)
    tilt_v, verticals = _line(g.T)
    return tilt, -tilt_v, horizon, verticals


def analyze_image(img: Image.Image, path: str = "", classify: bool = True) -> Analysis:
    scale = EDGE / max(img.size)
    work = img.convert("RGB").resize((max(TILE, round(img.width * scale)), max(TILE, round(img.height * scale))),
                                     Image.Resampling.LANCZOS)
    plain = np.asarray(work.convert("L"), np.float32)
    gray = np.asarray(work.convert("L").filter(ImageFilter.GaussianBlur(0.7)), np.float32)
    lap_var = _blocks(_lap(gray), TILE).var(axis=(2, 3))
    act = _blocks(gray, TILE).std(axis=(2, 3))
    lum = _blocks(gray, TILE).mean(axis=(2, 3))
    ty, tx = act.shape

    # Subject: tiles clearly busier than the median tile (at least 2).
    mask = act > max(3.0, 2.5 * float(np.median(act)))
    if mask.sum() < 2:
        mask = np.zeros_like(mask)
        mask.ravel()[np.argsort(act.ravel())[-max(2, act.size // 100):]] = True

    sharp, top = _top_detail(lap_var[mask])
    ys, xs = np.nonzero(mask)
    best = np.argmax(np.where(mask, lap_var, -1))
    by, bx = divmod(int(best), tx)
    w = act[mask] + 1e-6
    sides = [mask[0].mean(), mask[-1].mean(), mask[:, 0].mean(), mask[:, -1].mean()]
    tilt, tilt_v, horizon, verticals = _lines(gray)

    a = Analysis(
        path=path, width=img.width, height=img.height, version=VERSION,
        sharpness=sharp, sharpness_global=float(np.sqrt(np.percentile(lap_var, 75))),
        acutance=float(np.mean(np.sqrt(lap_var[mask].ravel()[top]) / (act[mask].ravel()[top] + 1))),
        noise=float(np.sqrt(np.median(lap_var[~mask]))) if (~mask).any() else 0.0,
        subject_fraction=float(mask.mean()), subject_brightness=float(lum[mask].mean()),
        brightness=float(plain.mean()),
        clipped_highlights=float(np.mean(plain >= 250)), clipped_shadows=float(np.mean(plain <= 5)),
        cx=float(np.average(xs + 0.5, weights=w)) / tx, cy=float(np.average(ys + 0.5, weights=w)) / ty,
        edge_touch=float(sum(min(1.0, 4 * s) for s in sides) / 4),
        tilt=tilt, tilt_v=tilt_v, horizon=horizon, verticals=verticals,
        focus_x=(bx + 0.5) / tx, focus_y=(by + 0.5) / ty,
        box=[float(np.percentile(xs, 3)) / tx, float(np.percentile(ys, 3)) / ty,
             float(np.percentile(xs, 97) + 1) / tx, float(np.percentile(ys, 97) + 1) / ty],
    )
    if classify:
        _add_scene(a, img, gray)
    return a


def _add_scene(a: Analysis, img: Image.Image, gray: np.ndarray) -> None:
    from .classify import scene
    for k, v in scene(img, a.subject_fraction, a.brightness, a.box).items():
        setattr(a, k, v)
    if not a.faces:
        return
    h, w = gray.shape
    fx, fy, fw, fh = max(a.faces, key=lambda f: f[2] * f[3])
    a.eye_y = fy + 0.4 * fh
    a.focus_x, a.focus_y = fx + fw / 2, a.eye_y
    for fx, fy, fw, fh in sorted(a.faces, key=lambda f: f[2] * f[3], reverse=True)[:3]:
        eyes = gray[int(fy * h): int((fy + 0.6 * fh) * h), int(fx * w): int((fx + fw) * w)]
        if min(eyes.shape) >= 32:   # the most detailed quarter (eyes, lashes), not the smooth skin
            a.sharpness_face = max(a.sharpness_face, _top_detail(_blocks(_lap(eyes), 16).var(axis=(2, 3)))[0])


def thumbnail(img: Image.Image) -> bytes:
    t = img.convert("RGB")
    t.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    t.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def analyze_file(path: str | Path, want_thumb: bool = True) -> tuple[Analysis, bytes | None]:
    """Never raises: problems end up in ``analysis.error``. Runs in worker processes."""
    try:
        img = load_preview(Path(path), EDGE)
        return analyze_image(img, str(path)), thumbnail(img) if want_thumb else None
    except Exception as exc:
        return Analysis(path=str(path), error=str(exc)), None


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def analyze_many(paths: list[Path], store=None, workers: int = 0, want_thumb: bool = True,
                 should_stop: Callable[[], bool] = lambda: False) -> Iterator[tuple[Analysis, bytes | None]]:
    """Yield (analysis, thumbnail) per file: cached ones first, then as they finish."""
    todo = []
    for p in paths:
        hit = store.cached(str(p)) if store else None
        if hit and (hit[1] or not want_thumb):
            yield hit
        else:
            todo.append(str(p))
    workers = workers or default_workers()
    for res in _in_processes(todo, workers, want_thumb, should_stop) if workers > 1 and len(todo) > 1 else (
            analyze_file(p, want_thumb) for p in todo):
        if should_stop():
            break
        if store:
            store.put_analysis(*res)
        yield res


def _in_processes(paths: list[str], workers: int, want_thumb: bool, should_stop: Callable[[], bool]) -> Iterator[tuple]:
    """Analyse with several processes. A file so damaged that it takes a process down is found by halving
    what was left, and only that one is reported as unreadable."""
    left, pool = dict.fromkeys(paths), ProcessPoolExecutor(min(workers, len(paths)))
    try:
        for job in as_completed([pool.submit(analyze_file, p, want_thumb) for p in paths]):
            if should_stop():
                return
            try:
                res = job.result()
            except BrokenProcessPool:
                break
            left.pop(res[0].path, None)
            yield res
        else:
            return
    finally:
        procs = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for p in procs:           # stopped early (folder change, closing, update): don't leave workers behind
            if p.is_alive():
                p.terminate()
    rest = list(left)
    if len(rest) == 1:
        yield Analysis(path=rest[0], error="This file is damaged"), None
        return
    for part in (rest[:len(rest) // 2], rest[len(rest) // 2:]):
        if part and not should_stop():
            yield from _in_processes(part, workers, want_thumb, should_stop)
