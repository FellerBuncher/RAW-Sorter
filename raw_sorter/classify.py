"""Recognise the kind of photo, offline.

MobileNetV2 (ImageNet, bundled ONNX file) scores 1000 object/scene classes,
grouped into the categories below; its features of the subject crop are the
fingerprint names.py uses to learn subject types. OpenCV's YuNet finds faces and
SFace fingerprints them (to learn who is who), and
colour/brightness cues add what the network cannot see: black & white, night,
a tiny jet on a big sky.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

LABELS = {
    "airshow": "Airshow & aviation", "birds": "Birds", "wildlife": "Animals & wildlife",
    "pets": "Pets", "macro": "Macro & insects", "flowers": "Flowers & plants",
    "nature": "Landscape & nature", "night": "Night & astro", "portrait": "Portrait",
    "people": "People & events", "sport": "Sport", "concert": "Concert & stage",
    "architecture": "Architecture & street", "vehicles": "Cars & vehicles",
    "food": "Food & drink", "bw": "Black & white", "other": "Other",
}
CATEGORIES = list(LABELS)
MODELS = Path(__file__).parent / "models"
MODEL_PATH = MODELS / "mobilenetv2-12.onnx"          # outputs class scores and 1280 features
FACE_DET, FACE_REC = MODELS / "face_detection_yunet_2023mar.onnx", MODELS / "face_recognition_sface_2021dec.onnx"


def _r(a: int, b: int) -> list[int]:
    return list(range(a, b + 1))


_BIRDS = _r(7, 24) + _r(80, 100) + _r(127, 146)
_PETS = _r(151, 268) + _r(281, 285)
_MACRO = _r(69, 79) + [113, 114] + _r(300, 326)
GROUPS: dict[str, list[int]] = {
    "airshow": [404, 405, 895, 908, 812, 701, 744, 657],
    "birds": _BIRDS,
    "pets": _PETS,
    "macro": _MACRO,
    "wildlife": [i for i in _r(0, 397) if i not in set(_BIRDS + _PETS + _MACRO)],
    "flowers": [985, 986, 988, 989, 990, 738, 883] + _r(991, 997),
    "nature": _r(970, 980) + [984],
    "sport": [981, 983, 805, 430, 768, 852, 890, 574, 746, 416, 702, 602, 880, 795, 752, 560,
              518, 671, 573, 751, 722, 429, 522, 801, 693, 472, 814, 802, 422, 543, 747, 444],
    "concert": [819, 650, 546, 402, 541, 420, 486, 889, 579, 881, 513, 875, 566, 776, 683, 558,
                432, 401, 642, 577, 822, 494, 593, 699, 594],
    "vehicles": [817, 436, 468, 511, 609, 627, 656, 661, 705, 717, 734, 757, 779, 864, 867, 874,
                 675, 670, 665, 466, 547, 820, 565, 510, 628, 724, 833, 914, 484, 576, 625, 554,
                 780, 871, 403, 586, 569, 555, 407],
    "architecture": [497, 483, 698, 663, 668, 442, 538, 873, 839, 821, 888, 718, 449, 624, 498,
                     762, 425, 727, 580, 437, 832, 858, 900, 825, 460, 536, 919, 920, 509, 582,
                     865, 415, 454, 424, 860, 743, 410, 500, 489, 406],
    "food": [i for i in _r(923, 969) if i != 958] + [809, 440, 907, 987, 998],
    "people": [834, 655, 617, 869, 400, 614, 841, 610, 578, 457, 906, 515, 808, 452, 445, 638,
               639, 643, 474, 399],
}
N_FEATURES = len(CATEGORIES) + 8   # input size of the learned category model

_session = None
_faces = None
_yunet = _sface = None


def subject_crop(img: Image.Image, box) -> Image.Image:
    """Square crop around the subject box (fractions x0, y0, x1, y1), with some margin."""
    x0, y0, x1, y1 = box
    side = max((x1 - x0) * img.width, (y1 - y0) * img.height) * 1.25
    side = min(max(side, 0.2 * min(img.size)), max(img.size))
    cx, cy = (x0 + x1) / 2 * img.width, (y0 + y1) / 2 * img.height
    left = min(max(0, cx - side / 2), max(0, img.width - side))
    top = min(max(0, cy - side / 2), max(0, img.height - side))
    return img.crop((int(left), int(top), int(left + side), int(top + side)))


def imagenet(img: Image.Image, box=None) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Mean class probabilities over a centre crop and the whole frame, and the features of the
    subject crop (the fingerprint of what it is). (None, None) without the model."""
    global _session
    try:
        if _session is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1  # we parallelise per photo
            _session = ort.InferenceSession(str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
    except Exception:  # noqa: BLE001 - no onnxruntime / model: rules only
        return None
    rgb = img.convert("RGB")
    s = min(rgb.size)
    crop = rgb.crop(((rgb.width - s) // 2, (rgb.height - s) // 2, (rgb.width + s) // 2, (rgb.height + s) // 2))
    views = [crop, rgb, subject_crop(rgb, box) if box else crop]
    batch = np.stack([np.asarray(x.resize((224, 224), Image.Resampling.BILINEAR), np.float32) / 255 for x in views])
    batch = ((batch - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32).transpose(0, 3, 1, 2)
    out = _session.run(None, {_session.get_inputs()[0].name: batch})
    logits = out[0][:2]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)).mean(axis=0), (out[1][2] if len(out) > 1 else None)


def imagenet_probs(img: Image.Image) -> np.ndarray | None:
    return imagenet(img)[0]


def faces_and_prints(img: Image.Image) -> tuple[list, list]:
    """Faces as (x, y, w, h) fractions of the frame, biggest first, and a fingerprint per face
    (the 6 biggest). Falls back to the Haar detector, without fingerprints, if YuNet is unavailable."""
    global _yunet, _sface
    try:
        import cv2
        rgb = img.convert("RGB")
        rgb.thumbnail((1280, 1280))
        bgr = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])
        h, w = bgr.shape[:2]
        if _yunet is None:
            _yunet = cv2.FaceDetectorYN.create(str(FACE_DET), "", (w, h), 0.8, 0.3, 50)
            _sface = cv2.FaceRecognizerSF.create(str(FACE_REC), "")
        _yunet.setInputSize((w, h))
        rows = _yunet.detect(bgr)[1]
    except Exception:  # noqa: BLE001
        return detect_faces(img), []
    rows = [] if rows is None else sorted((r for r in rows if min(r[2], r[3]) >= max(20, 0.03 * min(w, h))),
                                          key=lambda r: -r[2] * r[3])[:12]
    faces = [(float(r[0] / w), float(r[1] / h), float(r[2] / w), float(r[3] / h)) for r in rows]
    prints = []
    from .names import pack
    for r in rows[:6]:
        try:
            prints.append(pack(_sface.feature(_sface.alignCrop(bgr, r))))
        except Exception:  # noqa: BLE001
            break
    return faces, prints


def detect_faces(img: Image.Image) -> list[tuple[float, float, float, float]]:
    """Faces as (x, y, w, h) fractions of the frame."""
    global _faces
    try:
        import cv2
        if _faces is None:
            _faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except Exception:  # noqa: BLE001
        return []
    g = img.convert("L")
    g.thumbnail((800, 800))
    arr = np.asarray(g)
    side = max(24, int(0.04 * min(arr.shape)))
    h, w = arr.shape
    return [(x / w, y / h, fw / w, fh / h)
            for x, y, fw, fh in _faces.detectMultiScale(arr, 1.1, 6, minSize=(side, side))]


def colour_stats(img: Image.Image) -> tuple[float, float, float]:
    """Fractions of sky and greenery, and overall colourfulness (0 = black & white)."""
    small = img.convert("RGB").resize((96, 64))
    hsv = np.asarray(small.convert("HSV"), np.float32) / 255
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    g = np.asarray(small.convert("L"), np.float32)
    smooth = np.zeros(g.shape, bool)
    smooth[:-1, :-1] = (np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1]) < 6
    sky = smooth & ((((h > 185) & (h < 250) & (s > 0.15)) | (s < 0.12)) & (v > 0.35))
    rgb = np.asarray(small, np.float32)
    green = (h > 60) & (h < 160) & (s > 0.2) & (v > 0.15) & (rgb[..., 1] > rgb[..., 0])
    chroma = np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean() / 255
    return float(sky.mean()), float(green.mean()), float(chroma)


def rule_scores(probs, faces, sky: float, green: float, subject_fraction: float,
                chroma: float = 0.2, brightness: float = 120) -> dict[str, float]:
    sc = {c: 0.0 for c in CATEGORIES}
    if probs is not None:
        for cat, idx in GROUPS.items():
            sc[cat] = float(probs[idx].sum())
    largest = max((w * h for _, _, w, h in faces), default=0.0)
    if faces:
        if largest > 0.015 and len(faces) <= 3:
            sc["portrait"] = max(sc["portrait"], min(1.0, 0.55 + 12 * largest))
        sc["people"] = max(sc["people"], min(1.0, 0.4 + 0.08 * len(faces)) if len(faces) >= 3 else 0.35)
        for cat in ("sport", "concert"):     # people doing sport / on stage
            if sc[cat] > 0.12:
                sc[cat] = min(1.0, sc[cat] + 0.35)
    if sky > 0.55 and subject_fraction < 0.25 and not faces and sc["birds"] < 0.25:
        sc["airshow"] = max(sc["airshow"], 0.25 + 0.6 * sc["airshow"] + 0.3 * (sky - 0.55))
    elif sc["airshow"] > 0.08 and sky > 0.3:
        sc["airshow"] = min(1.0, sc["airshow"] + 0.3)
    if brightness < 50 and largest < 0.02:
        sc["night"] = max(sc["night"], 0.45 + (50 - brightness) / 100)
    if probs is None or max(sc.values()) < 0.3:
        sc["nature"] = max(sc["nature"], 0.6 * green + 0.3 * sky * (subject_fraction > 0.2))
    if chroma < 0.012:                       # deliberate black & white
        sc["bw"] = 0.95
    return {c: float(min(1.0, v)) for c, v in sc.items()}


def pick(scores: dict[str, float], min_score: float = 0.15) -> tuple[str, float]:
    cat = max(scores, key=scores.get)
    best = scores[cat]
    if best < min_score:
        return "other", 1.0 - best
    return cat, float(min(1.0, best / max(sum(scores.values()), best) + 0.2 * best))


def scene(img: Image.Image, subject_fraction: float, brightness: float, box=None) -> dict:
    """Everything the rest of the app needs to know about the kind of photo and what is in it."""
    from .names import pack
    faces, prints = faces_and_prints(img)
    sky, green, chroma = colour_stats(img)
    probs, feats = imagenet(img, box)
    scores = rule_scores(probs, faces, sky, green, subject_fraction, chroma, brightness)
    cat, conf = pick(scores)
    return dict(category=cat, category_confidence=conf, category_scores=scores,
                embed=pack(feats) if feats is not None else "", face_embeds=prints,
                faces=[list(f) for f in faces], n_faces=len(faces),
                face_fraction=max((w * h for _, _, w, h in faces), default=0.0),
                sky_fraction=sky, green_fraction=green, chroma=chroma)
