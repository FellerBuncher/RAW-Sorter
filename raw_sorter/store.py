"""Everything the app remembers, in one local folder (nothing is uploaded):
analysis cache, your ratings and kinds, where photos were sorted to, the
learned models and the settings.

Windows: %LOCALAPPDATA%\\RAWSorter, elsewhere ~/.raw_sorter, or $RAW_SORTER_HOME.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterable

from .analyze import VERSION, Analysis
from .learning import KindModel, TasteModel
from .names import PERSON, NameModel, assign_faces
from .scoring import FEATURE_VERSION, Settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (path TEXT PRIMARY KEY, size INTEGER, mtime REAL, data TEXT, thumb BLOB);
CREATE TABLE IF NOT EXISTS labels (path TEXT PRIMARY KEY, rating INTEGER, features TEXT,
                                   version INTEGER, kind TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS kinds (path TEXT PRIMARY KEY, kind TEXT, features TEXT, explicit INTEGER, updated REAL);
CREATE TABLE IF NOT EXISTS placements (path TEXT PRIMARY KEY, dest TEXT);
CREATE TABLE IF NOT EXISTS trail (path TEXT, dest TEXT, PRIMARY KEY (path, dest));
CREATE TABLE IF NOT EXISTS edits (path TEXT PRIMARY KEY, exposure REAL, updated REAL);
CREATE TABLE IF NOT EXISTS names (path TEXT, name TEXT, type TEXT, vec TEXT, kind TEXT, updated REAL,
                                  PRIMARY KEY (path, name, type));
"""


def data_dir() -> Path:
    if os.environ.get("RAW_SORTER_HOME"):
        path = Path(os.environ["RAW_SORTER_HOME"])
    elif os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        path = Path(os.environ["LOCALAPPDATA"]) / "RAWSorter"
    else:
        path = Path.home() / ".raw_sorter"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _key(path: str) -> tuple[int, float]:
    st = os.stat(path)
    return st.st_size, st.st_mtime


class Store:
    def __init__(self, folder: Path | None = None):
        self.folder = folder or data_dir()
        self.folder.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.folder / "store.db", check_same_thread=False)
        self._lock = threading.RLock()       # used from the GUI and the analysis thread
        self._db.executescript(SCHEMA)
        self._rev: dict[str, str] | None = None
        self._moved: dict[tuple, str] | None = None

    def q(self, sql: str, *args) -> list:
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
            self._db.commit()
            return rows

    # --- analysis cache ---------------------------------------------------
    def cached(self, path: str) -> tuple[Analysis, bytes | None] | None:
        """The stored analysis, also when the photo was moved here by sorting (same size and date)."""
        try:
            key = _key(path)
        except OSError:
            return None
        for p in self.aliases(path):
            rows = self.q("SELECT size, mtime, data, thumb FROM analyses WHERE path = ?", p)
            if rows and (rows[0][0], rows[0][1]) == key:
                a = Analysis.from_dict(json.loads(rows[0][2]))
                a.path = path
                return (a, rows[0][3]) if a.version == VERSION else None
        return None

    def aliases(self, path: str) -> list[str]:
        """This path, then where the photo was before it was moved here (newest first): by what sorting
        recorded, or else by an analysed photo with the same name, size and date (moved by hand)."""
        if self._rev is None:
            self._rev = {d: p for p, d in self.q("SELECT path, dest FROM placements") if p != d}
        out = [path]
        while (prev := self._rev.get(out[-1])) and prev not in out and len(out) < 8:
            out.append(prev)
        if len(out) == 1:
            try:
                key = (Path(path).name.lower(), *_key(path))
            except OSError:
                return out
            if self._moved is None:
                self._moved = {(Path(p).name.lower(), s, m): p for p, s, m in self.q("SELECT path, size, mtime FROM analyses")}
            if (old := self._moved.get(key)) and old != path:
                out += [a for a in self.aliases(old) if a not in out][:7]
        return out

    def _first(self, paths: Iterable[str], found: dict) -> dict:
        """Per path, what was stored for it, or for where it was before it was moved."""
        out = {}
        for p in paths:
            for a in self.aliases(p):
                if a in found:
                    out[p] = found[a]
                    break
        return out

    def put_analysis(self, a: Analysis, thumb: bytes | None) -> None:
        if not a.error and os.path.exists(a.path):
            self.q("INSERT OR REPLACE INTO analyses VALUES (?, ?, ?, ?, ?)",
                   a.path, *_key(a.path), json.dumps(a.to_dict()), thumb)
            self._moved = None

    # --- your ratings and kinds -------------------------------------------
    def set_label(self, path: str, rating: int | None, features=None, kind: str | None = None) -> None:
        if rating is None:
            self.q("DELETE FROM labels WHERE path = ?", path)
        else:
            self.q("INSERT OR REPLACE INTO labels VALUES (?, ?, ?, ?, ?, ?)",
                   path, int(rating), json.dumps(features), FEATURE_VERSION, kind, time.time())

    def set_kind(self, path: str, kind: str, features, explicit: bool = True) -> None:
        """``explicit``: you picked it. Otherwise you accepted it while rating, which
        never overwrites a kind you picked yourself."""
        if not explicit and self.q("SELECT 1 FROM kinds WHERE path = ? AND explicit = 1", path):
            return
        self.q("INSERT OR REPLACE INTO kinds VALUES (?, ?, ?, ?, ?)",
               path, kind, json.dumps(features), int(explicit), time.time())

    def labels_for(self, paths: Iterable[str]) -> dict[str, int]:
        return self._first(paths, dict(self.q("SELECT path, rating FROM labels")))

    def kinds_for(self, paths: Iterable[str]) -> dict[str, str]:
        return self._first(paths, dict(self.q("SELECT path, kind FROM kinds WHERE explicit = 1")))

    # --- people and subject types you named --------------------------------
    def set_names(self, a: Analysis, type_: str, names: list[str], kind: str, model: NameModel | None = None) -> None:
        """Replace the people (by face) or subject types (by look) named in a photo."""
        self.q("DELETE FROM names WHERE path = ? AND type = ?", a.path, type_)
        pairs = assign_faces(names, a.face_embeds, model) if type_ == PERSON else [(n, a.embed) for n in names]
        for name, vec in pairs:
            self.q("INSERT OR REPLACE INTO names VALUES (?, ?, ?, ?, ?, ?)", a.path, name, type_, vec, kind, time.time())

    def names_for(self, paths: Iterable[str]) -> dict[str, dict[str, list[str]]]:
        found: dict = {}
        for p, n, t in self.q("SELECT path, name, type FROM names ORDER BY updated"):
            found.setdefault(p, {}).setdefault(t, []).append(n)
        return self._first(paths, found)

    # --- corrections ------------------------------------------------------
    def set_exposure(self, path: str, ev: float | None) -> None:
        """Exposure correction in stops (0 = taken back), or None to forget it."""
        if ev is None:
            self.q("DELETE FROM edits WHERE path = ?", path)
        else:
            self.q("INSERT OR REPLACE INTO edits VALUES (?, ?, ?)", path, float(ev), time.time())

    def exposures_for(self, paths: Iterable[str]) -> dict[str, float]:
        return self._first(paths, dict(self.q("SELECT path, exposure FROM edits")))

    def known_names(self, type_: str) -> list[str]:
        return [n for n, in self.q("SELECT name FROM names WHERE type = ? GROUP BY name ORDER BY COUNT(*) DESC", type_)]

    def name_model(self) -> NameModel:
        return NameModel.train(self.q("SELECT name, type, vec, kind FROM names"))

    def label_count(self) -> int:
        return self.q("SELECT COUNT(*) FROM labels")[0][0]

    def clear_labels(self) -> None:
        self.q("DELETE FROM labels")
        self.q("DELETE FROM kinds")
        self.q("DELETE FROM names")

    # --- where photos went ------------------------------------------------
    def placements(self) -> dict[str, str]:
        return dict(self.q("SELECT path, dest FROM placements"))

    def save_placements(self, placed: dict[str, str]) -> None:
        for path, dest in placed.items():        # `trail`: earlier places, so RAW Developer finds its edits again
            self.q("INSERT OR IGNORE INTO trail SELECT path, dest FROM placements WHERE path = ? AND dest <> ?", path, str(dest))
            self.q("INSERT OR REPLACE INTO placements VALUES (?, ?)", path, dest)
        self._rev = None

    # --- models & settings ------------------------------------------------
    def load_models(self) -> tuple[TasteModel | None, KindModel | None]:
        return TasteModel.load(self.folder / "taste_model.json"), KindModel.load(self.folder / "kind_model.json")

    def retrain(self) -> tuple[TasteModel, KindModel]:
        rows = self.q("SELECT features, rating, kind FROM labels WHERE version = ?", FEATURE_VERSION)
        taste = TasteModel.train((json.loads(f), r, k) for f, r, k in rows)
        kinds = KindModel.train((json.loads(f), k) for f, k in self.q("SELECT features, kind FROM kinds"))
        taste.save(self.folder / "taste_model.json")
        kinds.save(self.folder / "kind_model.json")
        return taste, kinds

    def load_settings(self) -> Settings:
        try:
            return Settings.from_dict(json.loads((self.folder / "settings.json").read_text("utf-8")))
        except (OSError, ValueError, TypeError):
            return Settings()

    def save_settings(self, s: Settings) -> None:
        (self.folder / "settings.json").write_text(json.dumps(s.to_dict(), indent=1), "utf-8")
