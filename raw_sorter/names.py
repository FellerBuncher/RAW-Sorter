"""Who and what is in a photo, learned from the names you give.

People are recognised by face (SFace fingerprints, one per face). The type of the subject (F-4 Phantom,
Eurofighter, Merlin, a bird species, a car model...) by a fingerprint of the subject's look (MobileNetV2
features of the subject crop). Name a photo once and similar ones get the same suggestion; every name you
confirm makes it better. Everything stays on this PC.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field

import numpy as np

PERSON, TYPE = "person", "type"
FACE_MATCH = 0.40     # SFace cosine similarity for "same person" (OpenCV recommends 0.363)
TYPE_MATCH = 0.62     # MobileNet feature similarity for "same type"


def pack(v) -> str:
    """Unit-length fingerprint as compact text (float16, base64)."""
    v = np.asarray(v, np.float32).ravel()
    v = v / (np.linalg.norm(v) or 1.0)
    return base64.b64encode(v.astype(np.float16).tobytes()).decode()


def unpack(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32) if s else np.zeros(0, np.float32)


def split(text: str) -> list[str]:
    """'F-4, Eurofighter' -> ['F-4', 'Eurofighter'], no duplicates."""
    out = []
    for n in (t.strip() for t in text.replace(";", ",").split(",")):
        if n and n.lower() not in (o.lower() for o in out):
            out.append(n)
    return out


@dataclass
class NameModel:
    face_vecs: np.ndarray = field(default_factory=lambda: np.zeros((0, 128), np.float32))
    face_names: list = field(default_factory=list)
    type_vecs: np.ndarray = field(default_factory=lambda: np.zeros((0, 1280), np.float32))
    type_names: list = field(default_factory=list)
    type_kinds: list = field(default_factory=list)

    @classmethod
    def train(cls, rows) -> "NameModel":
        """rows: (name, PERSON|TYPE, packed fingerprint, kind of photo)."""
        m = cls()
        faces = [(n, unpack(v)) for n, t, v, _ in rows if t == PERSON and v]
        types = [(n, unpack(v), k) for n, t, v, k in rows if t == TYPE and v]
        faces = [(n, v) for n, v in faces if v.size == 128]
        types = [(n, v, k) for n, v, k in types if v.size == 1280]
        if faces:
            m.face_names, m.face_vecs = [n for n, _ in faces], np.stack([v for _, v in faces])
        if types:
            m.type_names, m.type_kinds = [n for n, _, _ in types], [k for _, _, k in types]
            m.type_vecs = np.stack([v for _, v, _ in types])
        return m

    def match_faces(self, face_embeds: list[str]) -> list[tuple[str, float] | None]:
        """Best known person per face (None when nobody is close enough)."""
        out = []
        for s in face_embeds:
            v = unpack(s)
            if not len(self.face_names) or v.size != 128:
                out.append(None)
                continue
            sim = self.face_vecs @ v
            i = int(sim.argmax())
            out.append((self.face_names[i], float(sim[i])) if sim[i] >= FACE_MATCH else None)
        return out

    def people(self, face_embeds: list[str]) -> list[str]:
        names = []
        for m in self.match_faces(face_embeds):
            if m and m[0] not in names:
                names.append(m[0])
        return names

    def subject_type(self, embed: str, kind: str) -> tuple[str, float] | None:
        """Most similar named photo of the same kind (an aircraft type is only suggested for aviation shots)."""
        v = unpack(embed)
        if not len(self.type_names) or v.size != 1280:
            return None
        same = np.array([k == kind for k in self.type_kinds])
        if not same.any():
            return None
        sim = np.where(same, self.type_vecs @ v, -1.0)
        best = {}
        for i in np.argsort(sim)[::-1][:5]:            # vote among the 5 nearest
            if sim[i] >= TYPE_MATCH:
                best[self.type_names[i]] = best.get(self.type_names[i], 0.0) + float(sim[i])
        if not best:
            return None
        name = max(best, key=best.get)
        return name, float(max(sim[i] for i in range(len(sim)) if self.type_names[i] == name))

    def suggest(self, analysis, kind: str) -> dict[str, list[str]]:
        t = self.subject_type(getattr(analysis, "embed", ""), kind)
        return {PERSON: self.people(getattr(analysis, "face_embeds", [])), TYPE: [t[0]] if t else []}


def assign_faces(names: list[str], face_embeds: list[str], model: NameModel | None) -> list[tuple[str, str]]:
    """Pair the names you gave with faces in the photo: a face already recognised as that person keeps it,
    the other names go to the biggest faces left. Returns (name, face fingerprint or '')."""
    free = list(range(len(face_embeds)))                 # faces are stored biggest first
    known = model.match_faces(face_embeds) if model else [None] * len(face_embeds)
    pairs: dict[str, int | None] = {}
    for n in names:
        i = next((i for i in free if known[i] and known[i][0] == n), None)
        if i is not None:
            free.remove(i)
        pairs[n] = i
    for n in names:
        if pairs[n] is None and free:
            pairs[n] = free.pop(0)
    return [(n, face_embeds[i] if i is not None else "") for n, i in pairs.items()]
