"""Small models that learn from your corrections, trained with numpy in milliseconds.

* TasteModel: logistic regression for "unsharp", ridge regression for stars
  (overall, plus per kind once you rated 15+ of that kind).
* KindModel: one-vs-rest logistic regression for the kinds you confirm or correct.
Their weight over the built-in rules grows with the number of corrections.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .classify import CATEGORIES, N_FEATURES
from .scoring import FEATURE_VERSION, N_BASE, UNSHARP

N_TASTE = N_BASE + len(CATEGORIES)
FULL_AT = {"stars": 40, "reject": 30, "kind": 30}   # corrections before the rules are fully replaced


@dataclass
class Linear:
    mean: np.ndarray
    scale: np.ndarray
    w: np.ndarray
    b: float

    def __call__(self, x: Sequence[float]) -> float:
        return float(((np.asarray(x, float) - self.mean) / self.scale) @ self.w + self.b)

    def to_list(self) -> list:
        return [self.mean.tolist(), self.scale.tolist(), self.w.tolist(), self.b]

    @classmethod
    def from_list(cls, v: list) -> "Linear":
        return cls(np.array(v[0]), np.array(v[1]), np.array(v[2]), float(v[3]))


def _norm(X: np.ndarray):
    mean, scale = X.mean(0), X.std(0)
    scale[scale < 1e-6] = 1
    return (X - mean) / scale, mean, scale


def ridge(X: np.ndarray, y: np.ndarray, lam: float = 3.0) -> Linear:
    Z, mean, scale = _norm(X)
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return Linear(mean, scale, w, float(y.mean()))


def logistic(X: np.ndarray, y: np.ndarray, lam: float = 1.0, iters: int = 800) -> Linear:
    Z, mean, scale = _norm(X)
    n = len(y)
    sw = np.where(y > 0.5, n / (2 * max(1, y.sum())), n / (2 * max(1, n - y.sum())))  # balance classes
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(iters):
        g = sw * (1 / (1 + np.exp(-(Z @ w + b))) - y)
        w -= 0.5 * (Z.T @ g + lam * w) / n
        b -= 0.5 * float(g.mean())
    return Linear(mean, scale, w, b)


def sigmoid(v: float) -> float:
    return float(1 / (1 + np.exp(-v)))


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _load(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if data.get("version") == FEATURE_VERSION else None
    except (OSError, ValueError):
        return None


@dataclass
class TasteModel:
    star: Linear | None = None
    reject: Linear | None = None
    n_stars: int = 0
    n_labels: int = 0
    per_kind: dict = field(default_factory=dict)     # kind -> Linear
    n_kind: dict = field(default_factory=dict)       # kind -> number of star ratings

    @property
    def reject_weight(self) -> float:
        return min(1.0, self.n_labels / FULL_AT["reject"]) if self.reject else 0.0

    def star_weight_for(self, kind: str | None = None) -> float:
        w = min(1.0, self.n_stars / FULL_AT["stars"]) if self.star else 0.0
        if kind in self.per_kind:
            w = max(w, min(1.0, self.n_kind[kind] / FULL_AT["stars"]))
        return w

    @property
    def ready(self) -> bool:
        """Learned enough of your taste to sort hands-free (FULL_AT["stars"] star ratings)."""
        return self.star_weight_for() >= 1.0

    def predict_stars(self, x: Sequence[float], kind: str | None = None) -> float:
        value = self.star(x) if self.star else 3.0
        if kind in self.per_kind:
            w = min(1.0, self.n_kind[kind] / FULL_AT["stars"])
            value = w * self.per_kind[kind](x) + (1 - w) * value
        return float(np.clip(value, 1, 5))

    def predict_unsharp(self, x: Sequence[float]) -> float:
        return sigmoid(self.reject(x))

    def describe(self) -> str:
        return (f"Learned from {self.n_labels} ratings ({round(100 * max(self.star_weight_for(), self.reject_weight))}% own taste)"
                if self.n_labels else "Not trained yet: rate some photos to teach it your taste")

    @classmethod
    def train(cls, rows: Iterable[tuple]) -> "TasteModel":
        rows = [(f, int(r), k or "other") for f, r, k in rows if f and len(f) == N_TASTE]
        if not rows:
            return cls()
        X = np.array([f for f, _, _ in rows], float)
        r = np.array([x for _, x, _ in rows])
        k = np.array([x for _, _, x in rows])
        rej, keep = (r == UNSHARP).astype(float), r > 0
        m = cls(n_stars=int(keep.sum()), n_labels=len(rows))
        if rej.sum() >= 3 and (1 - rej).sum() >= 3:
            m.reject = logistic(X, rej)
        if keep.sum() >= 8 and len(set(r[keep])) >= 2:
            m.star = ridge(X[keep], r[keep].astype(float))
        for kind in CATEGORIES:
            sel = keep & (k == kind)
            m.n_kind[kind] = int(sel.sum())
            if sel.sum() >= 15 and len(set(r[sel])) >= 2:
                m.per_kind[kind] = ridge(X[sel], r[sel].astype(float), lam=5.0)
        return m

    def save(self, path: Path) -> None:
        _save(path, {"version": FEATURE_VERSION, "n_stars": self.n_stars, "n_labels": self.n_labels,
                     "star": self.star and self.star.to_list(), "reject": self.reject and self.reject.to_list(),
                     "per_kind": {k: v.to_list() for k, v in self.per_kind.items()}, "n_kind": self.n_kind})

    @classmethod
    def load(cls, path: Path) -> "TasteModel | None":
        d = _load(path)
        if d is None:
            return None
        lin = lambda v: Linear.from_list(v) if v else None  # noqa: E731
        return cls(lin(d["star"]), lin(d["reject"]), d["n_stars"], d["n_labels"],
                   {k: lin(v) for k, v in d["per_kind"].items()}, d["n_kind"])


@dataclass
class KindModel:
    models: dict = field(default_factory=dict)   # kind -> Linear
    n_labels: int = 0

    @property
    def weight(self) -> float:
        return min(1.0, self.n_labels / FULL_AT["kind"]) if self.models else 0.0

    def blend(self, x: Sequence[float], rule: np.ndarray) -> np.ndarray:
        """Learned probabilities mixed with the rules; kinds it never saw keep the rule value."""
        mix = np.array(rule, float)
        for i, kind in enumerate(CATEGORIES):
            if kind in self.models:
                mix[i] = self.weight * sigmoid(self.models[kind](x)) + (1 - self.weight) * rule[i]
        return mix / mix.sum() if mix.sum() > 0 else mix

    @classmethod
    def train(cls, rows: Iterable[tuple]) -> "KindModel":
        rows = [(f, k) for f, k in rows if f and len(f) == N_FEATURES and k in CATEGORIES]
        if not rows:
            return cls()
        X, y = np.array([f for f, _ in rows], float), np.array([k for _, k in rows])
        seen = [k for k in CATEGORIES if (y == k).sum() >= 3]
        models = {k: logistic(X, (y == k).astype(float), lam=2.0) for k in seen} if len(seen) >= 2 else {}
        return cls(models, len(rows))

    def save(self, path: Path) -> None:
        _save(path, {"version": FEATURE_VERSION, "n_labels": self.n_labels,
                     "models": {k: v.to_list() for k, v in self.models.items()}})

    @classmethod
    def load(cls, path: Path) -> "KindModel | None":
        d = _load(path)
        return cls({k: Linear.from_list(v) for k, v in d["models"].items()}, d["n_labels"]) if d else None
