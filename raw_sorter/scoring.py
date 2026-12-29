"""From measurements to a kind of photo and a rating.

Ratings: 0 = unsharp / reject, 1..5 = stars, None = not rated.
Each kind is judged on what matters for it (PROFILES): which sharpness,
whether dark is fine, whether the horizon must be level, whether a centred
subject is fine. Learned models (learning.py) take over as you correct.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Mapping, Sequence

import numpy as np

from .analyze import Analysis
from .classify import CATEGORIES

UNSHARP = 0


@dataclass(frozen=True)
class Profile:
    sharp: str = "subject"              # "subject", "global" (whole frame) or "face" (eyes)
    weights: tuple = (0.50, 0.20, 0.10, 0.20)   # sharpness, exposure, subject size, composition
    blur: float = 1.0                   # scales the minimum sharpness
    dark_ok: bool = False               # night, concerts: dark is intended
    level: str = ""                     # "h": horizon must be level, "hv": verticals too
    centre_ok: bool = True              # a centred subject is fine (vs. rule of thirds)


_LAND = (0.40, 0.25, 0.00, 0.35)
PROFILES: dict[str, Profile] = {
    "airshow": Profile(), "vehicles": Profile(), "other": Profile(), "bw": Profile(),
    "birds": Profile(weights=(0.55, 0.15, 0.15, 0.15), centre_ok=False),
    "wildlife": Profile(weights=(0.55, 0.15, 0.15, 0.15), centre_ok=False),
    "pets": Profile(weights=(0.50, 0.20, 0.10, 0.20), centre_ok=False),
    "macro": Profile(weights=(0.60, 0.15, 0.10, 0.15)),
    "flowers": Profile(weights=(0.50, 0.20, 0.10, 0.20), centre_ok=False),
    "food": Profile(weights=(0.45, 0.30, 0.10, 0.15)),
    "sport": Profile(weights=(0.60, 0.15, 0.10, 0.15)),
    "nature": Profile("global", _LAND, blur=0.6, level="h"),
    "architecture": Profile("global", _LAND, blur=0.6, level="hv"),
    "night": Profile("global", (0.40, 0.25, 0.00, 0.35), blur=0.4, dark_ok=True, level="h"),
    "portrait": Profile("face", (0.50, 0.25, 0.05, 0.20), centre_ok=False),
    "people": Profile("face", (0.45, 0.25, 0.05, 0.25)),
    "concert": Profile("face", (0.50, 0.20, 0.10, 0.20), blur=0.7, dark_ok=True),
}

N_BASE = 16
FEATURE_VERSION = 3


@dataclass
class Settings:
    mode: str = "auto"              # auto | relative | absolute
    blur_threshold: float = 6.0     # always unsharp below this
    relative_blur: float = 0.30     # ... or below this fraction of the folder's sharp shots
    sharp_ref: float = 20.0         # "fully sharp" when a folder is too small to compare
    distribution: list = field(default_factory=lambda: [10, 20, 35, 25, 10])  # % for 5..1 stars
    min_relative_batch: int = 10
    output: str = ""                # destination; "" = <folder>/Sorted
    action: str = "copy"            # copy | move | xmp
    write_xmp: bool = True
    group_by_category: bool = True
    rename: bool = True             # rename while sorting; off: a "Rename files" button does it when you ask
    rename_pattern: str = "{date}_{time}_{nr}_{camera}"   # 2026-06-27_10-04-15_00_EOS 7D Mark II.CR2
    auto_move: bool = False         # move/copy right away; off = only suggest, you press "Sort files"
    check_updates: bool = True      # look for a newer release on GitHub at start
    watch_folder: str = ""          # hands-free inbox: new photos here are sorted automatically
    hands_free: bool = False        # watch it once the taste is learned; you only review
    show_clipping: bool = False     # mark burnt out and solid black parts in the preview
    show_focus: bool = False        # ... and where the camera focused

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Prediction:
    rating: int
    score: float                    # continuous stars, for sorting
    p_unsharp: float
    source: str                     # rules | learned | rules+learned
    category: str = "other"
    category_confidence: float = 0.0
    category_source: str = "rules"  # rules | learned | rules+learned | you


def needs_review(p: "Prediction | None") -> bool:
    """Doubtful calls worth a human look: unsharp-or-not is close, or the kind is a guess."""
    return p is not None and (0.3 <= p.p_unsharp <= 0.7 or (p.category_source != "you" and p.category_confidence < 0.5))


def profile(cat: str) -> Profile:
    return PROFILES.get(cat, PROFILES["other"])


def effective_sharpness(a: Analysis, cat: str) -> float:
    kind = profile(cat).sharp
    if kind == "face" and a.sharpness_face > 0:
        return a.sharpness_face
    return a.sharpness_global if kind == "global" and a.sharpness_global > 0 else a.sharpness


def exposure(a: Analysis, cat: str) -> float:
    if profile(cat).dark_ok:
        return float(np.clip(1 - 4 * a.clipped_highlights, 0, 1))
    level = 1 - max(0.0, abs(a.subject_brightness - 120) - 45) / 80
    return float(np.clip(level - 5 * a.clipped_highlights - 3 * a.clipped_shadows, 0, 1))


DARK_TARGET, DARK_EV = 110.0, 0.8     # normal mean brightness (0-255); flag from this many stops under


def dark_ev(a: Analysis, cat: str) -> float:
    """Stops of exposure to add so a dark photo looks normal; 0 when it is fine or dark on purpose
    (night, concerts). Mostly the whole frame, partly the subject, so a dark jet on a bright sky is no case."""
    if a.error or profile(cat).dark_ok:
        return 0.0
    level = 0.7 * a.brightness + 0.3 * a.subject_brightness
    if level < 1:
        return 0.0
    ev = 2.2 * math.log2(DARK_TARGET / level)
    if a.clipped_highlights > 0.01:          # bright parts would burn out
        ev = min(ev, 0.5)
    ev = round(float(np.clip(ev, 0, 3)), 1)
    return ev if ev >= DARK_EV else 0.0


def brighten(arr: np.ndarray, ev: float) -> np.ndarray:
    """An 8-bit RGB image ``ev`` stops brighter, highlights rolling off instead of clipping (for the preview)."""
    if not ev:
        return arr
    x = (arr.astype(np.float32) / 255) ** 2.2 * 2.0 ** ev
    k = 0.75
    x = np.where(x <= k, x, k + (1 - k) * np.tanh((x - k) / (1 - k)))
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def subject_size(a: Analysis) -> float:
    return float(np.interp(a.subject_fraction, [0, 0.004, 0.04, 0.5, 0.9, 1], [0, 0.1, 1, 1, 0.55, 0.4]))


def composition(a: Analysis, cat: str) -> tuple[float, list[str]]:
    """0..1 composition score and short notes on what is good or wrong."""
    p, score, notes = profile(cat), 1.0, []
    if p.sharp != "global":
        score -= 0.6 * a.edge_touch
        if a.edge_touch > 0.3:
            notes.append("subject cut off at the edge")
        thirds = min(math.hypot(a.cx - x, a.cy - y) for x in (1 / 3, 2 / 3) for y in (1 / 3, 2 / 3))
        centre = math.hypot(a.cx - 0.5, a.cy - 0.5)
        place = min(thirds, centre * (1.0 if p.centre_ok else 1.6))
        score -= min(0.4, 1.2 * place)
        notes.append("on a third" if thirds < 0.08 else "centred" if centre < 0.08 else
                     "off balance" if place > 0.2 else "")
    if p.sharp == "face" and a.n_faces:
        score -= min(0.3, 0.8 * abs(a.eye_y - 0.38))
        if a.eye_y > 0.6:
            notes.append("eyes low in the frame")
    for kind, lean, strength, what in (("h", a.tilt, a.horizon, "horizon"), ("v", a.tilt_v, a.verticals, "verticals")):
        if kind in p.level and strength > 0.15 and abs(lean) > 0.5:
            score -= min(0.5, abs(lean) / 6)
            if abs(lean) > 1:
                notes.append(f"{what} tilted {abs(lean):.1f}°")
    return float(np.clip(score, 0, 1)), [n for n in notes if n]


def rule_quality(a: Analysis, ref: float, cat: str) -> float:
    w = profile(cat).weights
    parts = (min(1.0, effective_sharpness(a, cat) / ref), exposure(a, cat), subject_size(a), composition(a, cat)[0])
    return float(sum(x * y for x, y in zip(w, parts)))


def rule_unsharp(a: Analysis, ref: float, s: Settings, relative: bool, cat: str) -> bool:
    sharp = effective_sharpness(a, cat)
    return sharp < s.blur_threshold * profile(cat).blur or (relative and sharp < s.relative_blur * ref)


def features(a: Analysis, ref: float, cat: str = "other") -> list[float]:
    s = effective_sharpness(a, cat)
    return [math.log1p(s), min(2.0, s / ref), a.acutance, math.log1p(a.noise), exposure(a, cat),
            subject_size(a), composition(a, cat)[0], math.log(a.subject_fraction + 1e-3),
            a.subject_brightness / 255, a.clipped_highlights, a.clipped_shadows, a.edge_touch,
            min(1.0, abs(a.tilt) / 10), min(1.0, a.face_fraction * 10), a.sky_fraction,
            rule_quality(a, ref, cat)] + [float(cat == c) for c in CATEGORIES]


def scene_features(a: Analysis) -> list[float]:
    """Input of the learned category model."""
    return [a.category_scores.get(c, 0.0) for c in CATEGORIES] + [
        a.face_fraction * 10, min(a.n_faces, 6) / 6, a.sky_fraction, a.green_fraction,
        a.subject_fraction, a.chroma * 5, a.brightness / 255, a.width / max(1, a.height)]


def references(analyses: Sequence[Analysis], cats: Sequence[str], s: Settings) -> dict[str, float]:
    """Per kind: the sharpness of the folder's sharp shots (90th percentile). Small kinds
    borrow from photos measured the same way, or from the whole folder, rescaled."""
    def p90(v):
        return max(float(np.percentile(v, 90)), 1e-3)
    eff = [(c, effective_sharpness(a, c)) for a, c in zip(analyses, cats) if not a.error]
    every = [x / profile(c).blur for c, x in eff]
    refs = {}
    for cat in CATEGORIES:
        own = [x for c, x in eff if c == cat]
        alike = [x for c, x in eff if profile(c).sharp == profile(cat).sharp]
        refs[cat] = (p90(own) if len(own) >= s.min_relative_batch else
                     p90(alike) if len(alike) >= s.min_relative_batch else
                     (p90(every) if len(every) >= s.min_relative_batch else s.sharp_ref) * profile(cat).blur)
    return refs


def spread(scores: Sequence[float], distribution: Sequence[int]) -> list[int]:
    """Best distribution[0] % get 5 stars, the next band 4, ... ."""
    n, total = len(scores), float(sum(distribution)) or 1.0
    bounds = np.cumsum(distribution) / total
    stars = [1] * n
    for rank, i in enumerate(sorted(range(n), key=lambda i: -scores[i])):
        band = int(np.searchsorted(bounds, (rank + 0.5) / n))
        stars[i] = max(1, 5 - band)
    return stars


class Rater:
    """Built-in rules, blended with what was learned from your corrections."""

    def __init__(self, settings: Settings | None = None, taste=None, kinds=None):
        self.settings, self.taste, self.kinds = settings or Settings(), taste, kinds

    def categorise(self, analyses: Sequence[Analysis], chosen: Mapping[str, str] | None = None):
        chosen, out = chosen or {}, []
        for a in analyses:
            cat = a.category if a.category in CATEGORIES else "other"
            if a.path in chosen:
                out.append((chosen[a.path], 1.0, "you"))
            elif self.kinds is None or self.kinds.weight <= 0 or a.error:
                out.append((cat, a.category_confidence, "rules"))
            else:
                conf = max(0.2, min(1.0, a.category_confidence))
                rule = np.full(len(CATEGORIES), (1 - conf) / (len(CATEGORIES) - 1))
                rule[CATEGORIES.index(cat)] = conf
                mix = self.kinds.blend(scene_features(a), rule)
                i = int(np.argmax(mix))
                learned = CATEGORIES[i] in self.kinds.models
                out.append((CATEGORIES[i], float(mix[i]),
                            "rules" if not learned else "learned" if self.kinds.weight >= 1 else "rules+learned"))
        return out

    def predict(self, analyses: Sequence[Analysis], chosen: Mapping[str, str] | None = None) -> list[Prediction | None]:
        s, taste = self.settings, self.taste
        cats = self.categorise(analyses, chosen)
        refs = references(analyses, [c for c, _, _ in cats], s)
        n_valid = sum(1 for a in analyses if not a.error)
        out: list[Prediction | None] = []
        for a, (cat, conf, csrc) in zip(analyses, cats):
            if a.error:
                out.append(None)
                continue
            x = features(a, refs[cat], cat)
            p = float(rule_unsharp(a, refs[cat], s, n_valid >= s.min_relative_batch, cat))
            star, src = 1 + 4 * float(np.clip((x[-len(CATEGORIES) - 1] - 0.35) / 0.55, 0, 1)), "rules"
            if taste is not None:
                if taste.reject is not None and taste.reject_weight > 0:
                    w = taste.reject_weight
                    p, src = w * taste.predict_unsharp(x) + (1 - w) * p, "learned" if w >= 1 else "rules+learned"
                w = taste.star_weight_for(cat)
                if w > 0:
                    star, src = w * taste.predict_stars(x, cat) + (1 - w) * star, "learned" if w >= 1 else "rules+learned"
            rating = UNSHARP if p >= 0.5 else int(np.clip(round(star), 1, 5))
            out.append(Prediction(rating, star if rating else 0.0, p, src, cat, conf, csrc))
        # Spread big kinds over the stars separately, the small kinds together.
        if n_valid >= s.min_relative_batch and s.mode != "absolute":
            groups, rest = [], []
            for cat in CATEGORIES:
                if s.mode == "auto" and taste is not None and taste.star_weight_for(cat) >= 0.5:
                    continue
                idx = [i for i, p in enumerate(out) if p and p.rating and p.category == cat]
                (groups.append(idx) if len(idx) >= s.min_relative_batch else rest.extend(idx))
            for idx in groups + ([rest] if len(rest) >= s.min_relative_batch else []):
                for i, stars in zip(idx, spread([out[i].score for i in idx], s.distribution)):
                    out[i].rating = stars
        return out

    def feature_vectors(self, analyses: Sequence[Analysis], chosen: Mapping[str, str] | None = None):
        """{path: (features, kind)} as used for learning."""
        cats = [c for c, _, _ in self.categorise(analyses, chosen)]
        refs = references(analyses, cats, self.settings)
        return {a.path: (features(a, refs[c], c), c) for a, c in zip(analyses, cats) if not a.error}
