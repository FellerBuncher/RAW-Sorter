import random

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter


def make_airshow_photo(seed: int = 0, blur: float = 0.0, size=(1800, 1200), scale: float = 1.0,
                       offset=(0, 0)) -> Image.Image:
    """Synthetic 'jet against blue sky' with fine panel lines and markings."""
    rng = random.Random(seed)
    w, h = size
    y = np.linspace(0, 1, h)[:, None]
    sky = np.zeros((h, w, 3), dtype=np.float32)
    sky[..., 0] = 90 + 40 * y
    sky[..., 1] = 140 + 40 * y
    sky[..., 2] = 210 + 25 * y
    sky += np.random.default_rng(seed).normal(0, 1.5, sky.shape)
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    cx, cy = w // 2 + offset[0], h // 2 + offset[1]
    s = 260 * scale
    fuselage = [(cx - s, cy - 0.08 * s), (cx + s, cy - 0.05 * s), (cx + 1.1 * s, cy), (cx + s, cy + 0.05 * s),
                (cx - s, cy + 0.08 * s)]
    wing = [(cx - 0.2 * s, cy), (cx + 0.3 * s, cy), (cx - 0.1 * s, cy + 0.7 * s), (cx - 0.5 * s, cy + 0.7 * s)]
    tail = [(cx - s, cy), (cx - 0.8 * s, cy), (cx - 1.0 * s, cy - 0.4 * s), (cx - 1.1 * s, cy - 0.4 * s)]
    for poly in (wing, tail, fuselage):
        d.polygon(poly, fill=(120, 125, 130))
    for i in range(40):  # panel lines and rivets: fine detail
        x = cx - s + rng.random() * 2 * s
        d.line([(x, cy - 0.06 * s), (x, cy + 0.06 * s)], fill=(60, 60, 65), width=1)
        ry = cy + 0.2 * s * rng.random()
        d.ellipse([x - 2, ry, x + 2, ry + 4], fill=(200, 200, 200))
    d.text((cx - 0.3 * s, cy - 0.03 * s), "RNLAF J-015", fill=(250, 250, 250))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    return img


@pytest.fixture
def photo_factory():
    return make_airshow_photo


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RAW_SORTER_HOME", str(tmp_path / "home"))


@pytest.fixture(autouse=True)
def no_hidden_errors(monkeypatch):
    """An error in a button, timer or thread does not stop a test by itself; this makes it fail."""
    import sys
    import threading
    found = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, exc, trace: found.append(exc))
    monkeypatch.setattr(threading, "excepthook", lambda a: found.append(a.exc_value))
    yield
    if found:
        raise found[0]
