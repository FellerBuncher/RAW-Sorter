from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from raw_sorter.analyze import Analysis, analyze_file, analyze_image, analyze_many
from raw_sorter.classify import CATEGORIES, N_FEATURES, pick, rule_scores
from raw_sorter.cli import main as cli_main
from raw_sorter.learning import KindModel, TasteModel
from raw_sorter.loader import find_photos
from raw_sorter.organizer import set_rating_in_xmp, sync
from raw_sorter.scoring import UNSHARP, Rater, Settings, composition, features, spread
from raw_sorter.store import Store


def landscape(deg=0.0, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.zeros((1400, 2200, 3), np.uint8)
    arr[:700] = (120, 170, 230)
    arr[700:] = np.clip(rng.normal(0, 25, (700, 2200, 1)) + np.array([60, 130, 50]), 0, 255)
    img = Image.fromarray(arr).rotate(deg, resample=Image.Resampling.BICUBIC)
    return img.crop((300, 250, 1900, 1150)).filter(ImageFilter.GaussianBlur(0.8))


def test_sharpness_and_unsharp(photo_factory):
    analyses = [analyze_image(photo_factory(i), f"s{i}.jpg") for i in range(10)]
    analyses += [analyze_image(photo_factory(i, blur=5), f"b{i}.jpg") for i in range(3)]
    assert analyses[0].sharpness > 3 * analyses[10].sharpness
    preds = Rater(Settings()).predict(analyses)
    assert all(p.rating == UNSHARP for p in preds[10:]) and all(p.rating >= 1 for p in preds[:10])
    assert {p.category for p in preds} == {"airshow"}
    empty = analyze_image(Image.new("RGB", (1800, 1200), (100, 150, 220)), "sky.jpg")
    assert Rater().predict([empty])[0].rating == UNSHARP


def test_composition_checks(photo_factory):
    level, tilted = analyze_image(landscape(0)), analyze_image(landscape(4))
    assert level.category == tilted.category == "nature"
    assert abs(level.tilt) < 0.5 and 3 < abs(tilted.tilt) < 5
    assert composition(tilted, "nature")[0] < composition(level, "nature")[0] - 0.3
    assert any("horizon" in n for n in composition(tilted, "nature")[1])
    cut = analyze_image(photo_factory(1, scale=1.5, offset=(700, 0)))
    whole = analyze_image(photo_factory(1, scale=1.0, offset=(300, -200)))
    assert composition(cut, "airshow")[0] < composition(whole, "airshow")[0]


def test_new_styles_from_rules():
    probs = np.zeros(1000)
    for idx, cat in ((15, "birds"), (207, "pets"), (310, "macro"), (985, "flowers"), (963, "food"),
                     (819, "concert"), (897, "other")):
        probs[:] = 0
        probs[idx] = 0.9
        assert pick(rule_scores(probs, [], 0.1, 0.05, 0.3))[0] == cat
    assert pick(rule_scores(None, [], 0.1, 0.1, 0.3, chroma=0.002))[0] == "bw"
    assert pick(rule_scores(None, [], 0.1, 0.1, 0.3, brightness=20))[0] == "night"
    assert pick(rule_scores(None, [(0.4, 0.2, 0.25, 0.3)], 0.1, 0.1, 0.3))[0] == "portrait"


def test_kind_decides_what_counts():
    a = Analysis(path="x.jpg", sharpness=20, sharpness_global=15, sharpness_face=2, n_faces=1,
                 subject_fraction=0.2, subject_brightness=120, category="portrait", category_confidence=0.9)
    assert Rater().predict([a])[0].rating == UNSHARP          # eyes not sharp
    a.category = "nature"
    assert Rater().predict([a])[0].rating >= 1
    pred = Rater().predict([a], {"x.jpg": "sport"})[0]
    assert pred.category == "sport" and pred.category_source == "you"


def test_spread():
    stars = spread(list(range(100)), [10, 20, 35, 25, 10])
    assert stars.count(5) == stars.count(1) == 10 and stars[99] == 5 and stars[0] == 1


def test_learns_taste_and_kinds(photo_factory):
    rows = []
    for i in range(24):
        big = i % 2 == 0
        a = analyze_image(photo_factory(i, scale=1.6 if big else 0.5), f"{i}.jpg")
        rows.append((features(a, 20.0, "airshow"), 5 if big else 1, "airshow" if i < 4 else "portrait"))
    model = TasteModel.train(rows)
    big, small = analyze_image(photo_factory(99, scale=1.6)), analyze_image(photo_factory(98, scale=0.5))
    assert model.predict_stars(features(big, 20.0)) > model.predict_stars(features(small, 20.0)) + 2
    assert "portrait" in model.per_kind
    # Kinds: whatever the rules say, you call sky-heavy frames "birds".
    rng, krows = np.random.default_rng(0), []
    for _ in range(40):
        f = list(rng.random(N_FEATURES))
        krows.append((f, "birds" if f[len(CATEGORIES) + 2] > 0.5 else "nature"))
    kinds = KindModel.train(krows)
    x = [0.0] * N_FEATURES
    x[len(CATEGORIES) + 2] = 0.95
    rule = np.full(len(CATEGORIES), 0.01)
    rule[CATEGORIES.index("nature")] = 0.9
    assert CATEGORIES[int(np.argmax(kinds.blend(x, rule)))] == "birds"


def test_store_roundtrip(tmp_path, photo_factory):
    store = Store(tmp_path / "s")
    a = analyze_image(photo_factory(3), "x.jpg")
    for i in range(10):
        store.set_label(f"p{i}", 1 + i % 5, features(a, 10 + i), "airshow")
    for i in range(4):
        store.set_label(f"u{i}", UNSHARP, features(a, 100.0), "airshow")
    store.set_kind("p1", "sport", [0.1] * N_FEATURES)
    store.set_kind("p1", "nature", [0.1] * N_FEATURES, explicit=False)   # never overrides yours
    assert store.kinds_for(["p1"]) == {"p1": "sport"}
    taste, _ = store.retrain()
    loaded, _ = store.load_models()
    assert loaded.n_labels == taste.n_labels == 14 and loaded.reject is not None


def test_xmp_update():
    text = '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="2"/>'
    assert 'xmp:Rating="5"' in set_rating_in_xmp(text, 5)
    assert 'xmp:Rating="-1"' in set_rating_in_xmp(text, UNSHARP)
    out = set_rating_in_xmp('<rdf:Description rdf:about=""/>', 3)
    assert 'xmp:Rating="3"' in out and "xmlns:xmp=" in out


def test_sync_follows_corrections(tmp_path, photo_factory):
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    raw = src / "IMG_0001.CR3"
    raw.write_bytes(b"raw")
    photo_factory(1).save(src / "IMG_0001.JPG")        # RAW+JPEG pair
    photo_factory(2).save(src / "IMG_0002.jpg")
    assert find_photos(src, include_images=True) == [raw, src / "IMG_0002.jpg"]
    res = sync([(str(raw), 5, "airshow"), (str(src / "IMG_0002.jpg"), 2, "portrait")], out)
    assert not res.errors and res.changed == 2
    air = out / "Airshow & aviation" / "5 stars"
    assert {p.name for p in air.iterdir()} == {"IMG_0001.CR3", "IMG_0001.JPG", "IMG_0001.xmp"}
    assert "Airshow &amp; aviation" in (air / "IMG_0001.xmp").read_text()
    # You change your mind: the photo moves, with its JPEG and sidecar, and is not copied twice.
    res = sync([(str(raw), 0, "airshow"), (str(src / "IMG_0002.jpg"), 2, "portrait")], out, res.placed)
    assert res.changed == 1 and not air.exists() or not any(air.iterdir())
    assert len(list((out / "Airshow & aviation" / "Unsharp").iterdir())) == 3
    assert 'xmp:Rating="-1"' in (out / "Airshow & aviation" / "Unsharp" / "IMG_0001.xmp").read_text()
    assert raw.exists()                                # copy mode: originals untouched
    flat = sync([(str(src / "IMG_0002.jpg"), 3, "portrait")], tmp_path / "flat", group=False)
    assert (tmp_path / "flat" / "3 stars" / "IMG_0002.jpg").exists() and flat.changed == 1


def test_cli_end_to_end(tmp_path, photo_factory):
    src = tmp_path / "show"
    src.mkdir()
    for i in range(12):
        photo_factory(i).save(src / f"IMG_{i:04d}.jpg", quality=95)
    for i in range(3):
        photo_factory(i, blur=5).save(src / f"IMG_9{i:03d}.jpg", quality=95)
    assert cli_main([str(src), "--include-jpeg", "-j", "2"]) == 0
    out = src / "Sorted"
    assert sorted(p.name for p in out.glob("*/Unsharp/*.jpg")) == ["IMG_9000.jpg", "IMG_9001.jpg", "IMG_9002.jpg"]
    assert len(list(out.glob("*/*star*/*.jpg"))) == 12 and (out / "report.csv").exists()
    assert cli_main([str(src), "--include-jpeg", "-j", "2"]) == 0     # running again changes nothing
    assert len(list(out.glob("*/*/*.jpg"))) == 15


def test_unreadable_file(tmp_path):
    bad = tmp_path / "broken.CR3"
    bad.write_bytes(b"not a raw file")
    assert analyze_file(bad)[0].error


def test_updater(monkeypatch, tmp_path):
    import io
    import json

    import tempfile

    from raw_sorter import updater
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    assert updater.newer("v3.10.0", "3.9.1") and not updater.newer("v3.1.0", "3.1.0")
    release = {"tag_name": "v9.0.0", "body": "notes", "html_url": "page",
               "assets": [{"name": "RAWSorter-Setup.exe", "browser_download_url": "dl"}]}

    class Resp(io.BytesIO):
        headers = {"Content-Length": "4"}

    monkeypatch.setattr(updater, "_get", lambda url, t: Resp(json.dumps(release).encode() if url == updater.API else b"exe!"))
    rel = updater.check("3.1.0")
    assert (rel.version, rel.url, rel.page) == ("v9.0.0", "dl", "page")
    release["tag_name"] = "v3.1.0"
    assert updater.check("3.1.0") is None
    assert updater.download("dl").read_bytes() == b"exe!"

    def offline(url, t):
        raise OSError("404: private repository")
    monkeypatch.setattr(updater, "_get", offline)
    assert updater.check("3.1.0") is None


def helicopter(seed=0):
    from PIL import ImageDraw
    rng = np.random.default_rng(seed)
    img = Image.fromarray(np.clip(rng.normal(0, 2, (1200, 1800, 3)) + [110, 160, 215], 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    cx, cy = 900 + int(rng.integers(-80, 80)), 600 + int(rng.integers(-60, 60))
    d.ellipse([cx - 220, cy - 90, cx + 160, cy + 90], fill=(45, 70, 40))          # cabin
    d.rectangle([cx + 120, cy - 25, cx + 520, cy + 15], fill=(45, 70, 40))         # tail boom
    d.line([(cx - 420, cy - 120), (cx + 380, cy - 135)], fill=(30, 30, 30), width=9)   # rotor
    d.rectangle([cx - 30, cy - 130, cx + 10, cy - 85], fill=(30, 30, 30))
    d.line([(cx - 200, cy + 130), (cx + 100, cy + 130)], fill=(30, 30, 30), width=7)   # skids
    for i in range(30):
        x = cx - 200 + int(rng.integers(0, 380))
        d.line([(x, cy - 60), (x, cy + 60)], fill=(30, 50, 28), width=1)
    return img


def test_names_and_types(tmp_path):
    from conftest import make_airshow_photo
    from raw_sorter.names import PERSON, TYPE, NameModel, assign_faces, pack, split, unpack
    assert split("F-4, Eurofighter; f-4 ,") == ["F-4", "Eurofighter"]
    assert np.allclose(np.linalg.norm(unpack(pack([3.0, 4.0]))), 1, atol=1e-3)

    store = Store(tmp_path / "store")
    jets = [analyze_image(make_airshow_photo(i, scale=0.8 + 0.1 * i, offset=(40 * i, -30 * i)), f"jet{i}") for i in range(4)]
    helis = [analyze_image(helicopter(i), f"heli{i}") for i in range(4)]
    for a in jets[:2]:
        store.set_names(a, TYPE, ["F-4 Phantom"], "airshow")
    for a in helis[:2]:
        store.set_names(a, TYPE, ["Merlin"], "airshow")
    model = store.name_model()
    assert [model.suggest(a, "airshow")[TYPE] for a in jets[2:]] == [["F-4 Phantom"]] * 2
    assert [model.suggest(a, "airshow")[TYPE] for a in helis[2:]] == [["Merlin"]] * 2
    assert model.suggest(jets[3], "portrait")[TYPE] == []            # aircraft names stay with aviation shots
    assert set(store.known_names(TYPE)) == {"F-4 Phantom", "Merlin"}

    # people: one fingerprint per face; a known face keeps its name, new names go to the biggest free face
    rng = np.random.default_rng(0)
    anna, bob, carl = (pack(rng.normal(size=128)) for _ in range(3))
    m = NameModel.train([("Anna", PERSON, anna, "portrait"), ("Bob", PERSON, bob, "portrait")])
    near_bob = pack(unpack(bob) + 0.02 * rng.normal(size=128))
    assert m.people([carl, near_bob]) == ["Bob"]
    assert assign_faces(["Carl", "Bob"], [carl, near_bob], m) == [("Carl", carl), ("Bob", near_bob)]
    assert assign_faces(["Dana"], [], m) == [("Dana", "")]


def test_keywords_follow_names(tmp_path):
    shots = tmp_path / "in"
    shots.mkdir()
    photo = shots / "IMG_1.jpg"
    Image.new("RGB", (64, 64)).save(photo)
    out = tmp_path / "out"
    res = sync([(str(photo), 4, "airshow", [])], out)
    dest = Path(res.placed[str(photo)])
    assert "Airshow &amp; aviation" in dest.with_suffix(".xmp").read_text("utf-8")
    sync([(str(photo), 4, "airshow", ["F-4 Phantom", "Anna & Bob"])], out, res.placed)
    text = dest.with_suffix(".xmp").read_text("utf-8")
    assert "<rdf:li>F-4 Phantom</rdf:li>" in text and "Anna &amp; Bob" in text


def test_review_the_sorted_folder(tmp_path):
    """Sort with 'move', then open the destination itself: photos are found, keep their ratings and
    analysis, stay where they are, and a correction moves them within it."""
    from conftest import make_airshow_photo
    src, out = tmp_path / "card" / "Sun", tmp_path / "Sorted"
    src.mkdir(parents=True)
    for i in range(3):
        make_airshow_photo(i).save(src / f"IMG_{i}.jpg")
    store = Store(tmp_path / "home")
    photos = find_photos(src, True, True, skip=out)
    results = [a for a, _ in analyze_many(photos, store, 1)]
    store.set_label(str(photos[0]), 2)
    store.save_placements(sync([(a.path, 2 if a.path == str(photos[0]) else 5, "airshow") for a in results], out,
                               action="move", record=lambda p, d: store.save_placements({p: d})).placed)
    assert not list(src.glob("*.jpg"))

    again = find_photos(out, True, True, skip=out)                     # open the sorted folder itself
    assert len(again) == 3
    moved = str(next(p for p in again if p.name == "IMG_0.jpg"))
    assert store.labels_for([moved]) == {moved: 2}                    # your rating came along
    assert all(store.cached(str(p)) for p in again)                   # no need to analyse again
    before = sorted(p.relative_to(out) for p in out.rglob("*.jpg"))
    res = sync([(str(p), 2 if p.name == "IMG_0.jpg" else 5, "airshow") for p in again], out, store.placements(), "copy")
    assert sorted(p.relative_to(out) for p in out.rglob("*.jpg")) == before and not res.errors   # nothing copied
    sync([(moved, 4, "airshow")], out, store.placements(), "copy")
    assert (out / "Airshow & aviation" / "4 stars" / "IMG_0.jpg").exists()
    assert len(list(out.rglob("*.jpg"))) == 3                           # moved within, not copied


def test_photos_moved_by_hand_keep_their_rating(tmp_path):
    import shutil
    from conftest import make_airshow_photo
    src, dst = tmp_path / "a", tmp_path / "b" / "deep"
    src.mkdir()
    dst.mkdir(parents=True)
    make_airshow_photo(0).save(src / "IMG_7.jpg")
    store = Store(tmp_path / "home")
    list(analyze_many([src / "IMG_7.jpg"], store, 1))
    store.set_label(str(src / "IMG_7.jpg"), 5)
    shutil.move(str(src / "IMG_7.jpg"), str(dst / "IMG_7.jpg"))      # Explorer keeps size and date
    new = str(dst / "IMG_7.jpg")
    assert store.labels_for([new]) == {new: 5} and store.cached(new)[0].path == new


def dark_shot(seed=0, factor=0.3):
    from conftest import make_airshow_photo
    arr = np.asarray(make_airshow_photo(seed), np.float32)
    return Image.fromarray(np.clip(((arr / 255) ** 2.2 * factor) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8))


def test_dark_photos_get_a_correction(tmp_path):
    from conftest import make_airshow_photo
    from raw_sorter.organizer import set_exposure_in_xmp, up_to_date, xmp
    from raw_sorter.scoring import brighten, dark_ev
    normal, dark = analyze_image(make_airshow_photo(0)), analyze_image(dark_shot(0, 0.25))
    assert dark_ev(normal, "airshow") == 0
    assert 1.0 <= dark_ev(dark, "airshow") <= 3.0                     # 0.25x light = 2 stops under
    assert dark_ev(dark, "night") == 0 and dark_ev(dark, "concert") == 0   # dark on purpose
    assert brighten(np.full((2, 2, 3), 60, np.uint8), 1.0).mean() > 75

    assert 'crs:Exposure2012="+1.30"' in xmp(3, ["Airshow"], 1.3) and "crs:ProcessVersion" in xmp(3, None, 1.3)
    lr = '<x:xmpmeta><rdf:RDF><rdf:Description rdf:about="" xmp:Rating="2"/></rdf:RDF></x:xmpmeta>'
    assert 'crs:Exposure2012="+0.70"' in set_exposure_in_xmp(lr, 0.7)
    assert set_exposure_in_xmp('<rdf:Description crs:Exposure2012="-0.30"/>', 1) == '<rdf:Description crs:Exposure2012="+1.00"/>'

    # sorted already, corrected afterwards: the next sort only updates the sidecar
    shots, out = tmp_path / "in", tmp_path / "out"
    shots.mkdir()
    dark_shot(1).save(shots / "IMG_1.jpg")
    res = sync([(str(shots / "IMG_1.jpg"), 3, "airshow", [], None)], out)
    dest = Path(res.placed[str(shots / "IMG_1.jpg")])
    assert "Exposure2012" not in dest.with_suffix(".xmp").read_text("utf-8") and up_to_date(dest, (), None)
    assert not up_to_date(dest, (), 1.5)
    sync([(str(shots / "IMG_1.jpg"), 3, "airshow", [], 1.5)], out, res.placed)
    assert 'crs:Exposure2012="+1.50"' in dest.with_suffix(".xmp").read_text("utf-8") and up_to_date(dest, (), 1.5)


def test_scene_without_the_ai_model(monkeypatch, tmp_path):
    from PIL import Image

    from raw_sorter import classify
    monkeypatch.setattr(classify, "_session", None)
    monkeypatch.setattr(classify, "MODEL_PATH", tmp_path / "missing.onnx")
    found = classify.scene(Image.new("RGB", (300, 200), (90, 140, 200)), 0.1, 120.0)
    assert found["category"] and found["embed"] == ""


def canon_file(path, points, on, turn=1):
    """The part of a CR2 that says where the camera focused."""
    import struct
    n = len(points)
    bits = [sum(1 << (i % 16) for i in on if i // 16 == k) for k in range((n + 15) // 16)]
    columns = [v for i in (2, 3, 0, 1) for v in (p[i] for p in points)]
    af = struct.pack(f"<{8 + 4 * n + len(bits)}h", 0, 0, n, n, 5000, 4000, 5000, 4000, *columns, *bits)
    table = lambda *tags: struct.pack("<H", len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) + b"\0" * 4
    path.write_bytes(b"II*\0" + struct.pack("<I", 8) + table((0x0112, 3, 1, turn), (0x8769, 4, 1, 38))
                     + table((0x927C, 7, 1, 56)) + table((0x26, 3, len(af) // 2, 74)) + af)
    return path


def test_focus_points(tmp_path):
    import pytest

    from raw_sorter.focus import focus_points
    points = [(0, 0, 200, 300), (1000, 800, 200, 300), (-500, 0, 200, 300)]
    for turn, expected in ((1, [0.7, 0.3, 0.04, 0.075]), (3, [0.3, 0.7, 0.04, 0.075]),
                           (6, [0.7, 0.7, 0.075, 0.04]), (8, [0.3, 0.3, 0.075, 0.04])):
        file = canon_file(tmp_path / f"{turn}.cr2", points, [1], turn)
        assert focus_points(str(file)) == (pytest.approx(expected),)
    (tmp_path / "cut.cr2").write_bytes(file.read_bytes()[:70])
    assert focus_points(str(tmp_path / "cut.cr2")) == () == focus_points(str(tmp_path / "missing.cr2"))


def shot_with_exif(path, when="2026:06:27 10:04:15", subsec="", model="Canon EOS 7D Mark II", seed=0, kind="jpeg"):
    """A photo with camera EXIF; kind 'tiff' / 'cr3' imitate how CR2 (TIFF) and CR3 (CMT boxes) store it."""
    from conftest import make_airshow_photo
    e = Image.Exif()
    e[0x010F], e[0x0110] = model.split()[0], model
    e.get_ifd(0x8769)[0x9003] = when
    if subsec:
        e.get_ifd(0x8769)[0x9291] = subsec
    img = make_airshow_photo(seed, size=(300, 200))
    if kind == "cr3":
        tiff = e.tobytes()[6:]
        Path(path).write_bytes(b"\0\0\0\x18ftypcrx " + bytes(40) + b"\0\0\0\x50CMT1" + tiff + bytes(16))
    else:
        img.save(path, "TIFF" if kind == "tiff" else "JPEG", exif=e.tobytes())
    return Path(path)


def test_exif_and_names(tmp_path):
    from raw_sorter import exif
    for kind in ("jpeg", "tiff", "cr3"):
        shot = exif.read(shot_with_exif(tmp_path / f"x_{kind}.cr2", kind=kind))
        assert shot and shot.when == "2026-06-27 10:04:15" and shot.model == "EOS 7D Mark II" and shot.make == "Canon"
    assert exif.model_name("NIKON CORPORATION", "NIKON D850") == "D850"
    assert exif.example(exif.DEFAULT) == "2026-06-27_10-04-15_00_EOS 7D Mark II.CR2"
    assert exif.example("{year}{month}{day}_{nr}") == "20260627_00.CR2"
    assert exif.example("{date} {original}") == "2026-06-27 IMG_1234.CR2"
    assert exif.example("a:b {bogus}{nr}") == "a-b 00.CR2"              # never a forbidden character
    (tmp_path / "plain.jpg").write_bytes(b"\xff\xd8 no exif")
    assert exif.read(tmp_path / "plain.jpg") is None


def test_rename_while_sorting(tmp_path):
    from raw_sorter.organizer import rename
    shots, out = tmp_path / "card", tmp_path / "Sorted"
    shots.mkdir()
    # a burst of three in one second, shot in this order (the camera's file numbers wrapped around)
    for name, sub in (("IMG_9999.JPG", "10"), ("IMG_0001.JPG", "40"), ("IMG_0002.JPG", "70")):
        shot_with_exif(shots / name, subsec=sub)
    shot_with_exif(shots / "IMG_0003.JPG", when="2026:06:27 10:04:16")
    (shots / "IMG_0001.xmp").write_text("<x/>", "utf-8")
    (shots / "scan.jpg").write_bytes((shots / "IMG_0003.JPG").read_bytes()[:2] + b"no exif")   # no date: keeps name
    items = [(str(p), 4, "airshow") for p in sorted(shots.iterdir()) if p.suffix != ".xmp"]
    res = sync(items, out, rename="{date}_{time}_{nr}_{camera}", write_xmp=False)
    names = {Path(k).name: Path(v).name for k, v in res.placed.items()}
    assert names["IMG_9999.JPG"] == "2026-06-27_10-04-15_00_EOS 7D Mark II.JPG"
    assert names["IMG_0001.JPG"] == "2026-06-27_10-04-15_01_EOS 7D Mark II.JPG"
    assert names["IMG_0002.JPG"] == "2026-06-27_10-04-15_02_EOS 7D Mark II.JPG"
    assert names["IMG_0003.JPG"] == "2026-06-27_10-04-16_00_EOS 7D Mark II.JPG"      # next second: 00 again
    assert names["scan.jpg"] == "scan.jpg"
    assert (out / "Airshow & aviation" / "4 stars" / "2026-06-27_10-04-15_01_EOS 7D Mark II.xmp").exists()
    # sorting again changes nothing; a new card with a shot from the same second does not overwrite
    again = sync(items, out, res.placed, rename="{date}_{time}_{nr}_{camera}", write_xmp=False)
    assert again.changed == 0
    other = tmp_path / "card2"
    other.mkdir()
    shot_with_exif(other / "IMG_5000.JPG", seed=5)
    more = sync([(str(other / "IMG_5000.JPG"), 4, "airshow")], out, rename="{date}_{time}_{nr}_{camera}", write_xmp=False)
    assert Path(next(iter(more.placed.values()))).name == "2026-06-27_10-04-15_03_EOS 7D Mark II.JPG"
    # a different format later: renamed in place, numbers from 00 again
    files = {k: Path(v) for k, v in res.placed.items() if "scan" not in k}
    done, errors = rename(files, "{year}{month}{day}_{nr}", {k: Path(k).stem for k in files})
    assert not errors and sorted(f.name for f in done.values()) == [f"20260627_0{i}.JPG" for i in range(4)]


def nikon_file(path, version=b"0400", af=(8256, 5504, 6192, 1376, 400, 600), turn=1, contrast=1, jpeg=b""):
    """The parts of a NEF that matter here: IFD0 (orientation, a JPEG preview), the Exif IFD and a Nikon maker
    note (its own big-endian TIFF) with AFInfo2."""
    import struct
    at = {b"0100": 0x10, b"0101": 0x10, b"0300": 0x2A, b"0400": 0x3E}[version]
    info = bytearray(at + 16)
    info[:4], info[4] = version, contrast
    struct.pack_into(">6H", info, at, *af)
    ifd = lambda o, *tags: struct.pack(o + "H", len(tags)) + b"".join(struct.pack(o + "HHII", *t) for t in tags) + bytes(4)
    note_ifd = ifd(">", (0xB7, 7, len(info), 8 + 18))
    note = b"Nikon\0\x02\x10\0\0" + b"MM\0*" + struct.pack(">I", 8) + note_ifd + bytes(info)
    # little-endian outer file: header 8, IFD0 (4 tags) at 8, Exif IFD after it, then the maker note, then the JPEG
    ifd0_len, exif_len = 2 + 12 * 4 + 4, 2 + 12 + 4
    exif_at = 8 + ifd0_len
    note_at = exif_at + exif_len
    jpeg_at = note_at + len(note)
    head = b"II*\0" + struct.pack("<I", 8)
    if0 = ifd("<", (0x0112, 3, 1, turn), (0x0201, 4, 1, jpeg_at), (0x0202, 4, 1, len(jpeg)), (0x8769, 4, 1, exif_at))
    path.write_bytes(head + if0 + ifd("<", (0x927C, 7, len(note), note_at)) + note + jpeg)
    return path


def test_nikon(tmp_path):
    import io

    import pytest

    from raw_sorter import exif
    from raw_sorter.focus import focus_points
    from raw_sorter.loader import load_preview
    # Z 8 / Z 9 (AFInfo2 0400), Z 6 / Z 7 (0300), DSLR live view (0100); the focus area at 75% across, 25% down
    for v in (b"0400", b"0300", b"0100"):
        assert focus_points(str(nikon_file(tmp_path / f"{v.decode()}.nef", v))) == (
            pytest.approx((0.75, 0.25, 400 / 8256, 600 / 5504)),)
    x, y, _, _ = focus_points(str(nikon_file(tmp_path / "upright.nef", turn=6)))[0]
    assert (x, y) == (pytest.approx(0.75), pytest.approx(0.75))
    assert focus_points(str(nikon_file(tmp_path / "viewfinder.nef", b"0100", contrast=0))) == ()   # DSLR viewfinder
    assert focus_points(str(nikon_file(tmp_path / "junk.nef", af=(0, 0, 0, 0, 0, 0)))) == ()
    # a NEF the RAW library cannot read (e.g. High Efficiency): the embedded full-size JPEG is used
    buf = io.BytesIO()
    Image.new("RGB", (1200, 800), (200, 30, 30)).save(buf, "JPEG")
    img = load_preview(nikon_file(tmp_path / "he.nef", jpeg=buf.getvalue()))
    assert img.size == (1200, 800) and img.getpixel((600, 400))[0] > 150
    assert exif.model_name("NIKON CORPORATION", "NIKON Z 8") == "Z 8"


def test_remembers_every_place(tmp_path):
    """RAW Developer finds the edits of a renamed photo with this."""
    store = Store(tmp_path / "home")
    for dest in ("a.cr2", "b.cr2", "b.cr2", "c.cr2"):
        store.save_placements({"IMG_1.CR2": dest})
    assert store.placements() == {"IMG_1.CR2": "c.cr2"}
    assert [d for _, d in store.q("SELECT path, dest FROM trail ORDER BY rowid")] == ["a.cr2", "b.cr2"]


def test_raw_files_without_an_export(tmp_path):
    from raw_sorter import compare
    raw, out = tmp_path / "raw", tmp_path / "out"
    for folder in (raw / "Day 2", out / "Day 2"):
        folder.mkdir(parents=True)
    second = iter(range(10, 60))
    def shot(path, when=None):
        return shot_with_exif(path, when=when or f"2026:06:27 10:04:{next(second)}", kind="tiff" if path.suffix == ".cr2" else "jpeg")
    times = {}
    for name in ("IMG_1", "IMG_2", "IMG_3", "IMG_30", "Day 2/IMG_1", "Day 2/IMG_4"):
        times[name] = f"2026:06:27 10:05:{len(times):02d}"
        shot(raw / f"{name}.cr2", times[name])
    shot(raw / "IMG_2.jpg", times["IMG_2"])                                # the camera's own JPEG is not an export
    names = lambda deep=True, o=out: [p.relative_to(raw).as_posix()[:-4] for p in compare.missing(raw, o, deep)[0]]
    assert len(names()) == 6 and names(o=raw) == names()
    shot(out / "Day 2" / "IMG_1.jpg", times["Day 2/IMG_1"])                 # the same name in two folders
    shot(out / "IMG_30-2.jpg", times["IMG_30"])                            # with a number; and not IMG_3
    assert names() == ["Day 2/IMG_4", "IMG_1", "IMG_2", "IMG_3"]
    assert names(False) == ["IMG_1", "IMG_2", "IMG_3"]
    shot(out / "IMG_3.jpg", "2025:01:01 09:00:00")                         # another photo with this number
    assert "IMG_3" in names()
    shot(out / "2026-06-27 IMG_3.tif", times["IMG_3"])                     # an export with another name pattern
    shot(out / "before renaming.jpg", times["Day 2/IMG_4"])                # the RAW file was renamed since
    assert names() == ["IMG_1", "IMG_2"]
    flat = tmp_path / "flat"                                               # exported without sub-folders
    flat.mkdir()
    shot(flat / "IMG_1.jpg", times["Day 2/IMG_1"])
    assert "IMG_1" in names(o=flat) and "Day 2/IMG_1" not in names(o=flat)

    (raw / "IMG_2.xmp").write_text("mine")
    todo, moves = tmp_path / "todo", []
    photos = compare.missing(raw, out)[0]
    for _ in range(2):                                                     # the second time everything is there already
        done, errors = compare.collect(photos, raw, todo, False)
        assert not errors and sorted(p.name.lower() for p in todo.iterdir()) == ["img_1.cr2", "img_2.cr2", "img_2.jpg", "img_2.xmp"]
    done, errors = compare.collect([raw / "Day 2" / "IMG_4.cr2"], raw, todo, True, record=lambda a, b: moves.append((a, b)))
    assert (todo / "Day 2" / "IMG_4.cr2").exists() and not (raw / "Day 2" / "IMG_4.cr2").exists() and len(moves) == 1


def test_all_of_a_photo_or_nothing(tmp_path):
    import os
    import pytest
    from raw_sorter import organizer, safe
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    def fill():
        for name in ("IMG_1.CR2", "IMG_1.jpg", "IMG_1.xmp"):
            (a / name).write_text("mine")
    content = lambda folder: {p.name.lower(): p.read_text() for p in folder.iterdir()}
    fill()
    before = content(a)
    (b / "IMG_1.jpg").write_text("another photo")                          # only the name of its JPEG is taken
    real = safe.copy
    def full(source, target):
        if source.suffix == ".jpg":
            raise OSError("the disk is full")
        real(source, target)
    with pytest.raises(OSError, match="full"):
        organizer._transfer(a / "IMG_1.CR2", b, full)
    assert content(a) == before and content(b) == {"img_1.jpg": "another photo"}
    assert organizer._transfer(a / "IMG_1.CR2", b, safe.move).name == "IMG_1_1.CR2"
    assert content(b) == {"img_1.jpg": "another photo", "img_1_1.cr2": "mine", "img_1_1.jpg": "mine", "img_1_1.xmp": "mine"}
    assert not list(a.iterdir())

    fill()                                                                 # a real one: the JPEG is open in another program
    if os.name == "nt":
        with (a / "IMG_1.jpg").open():
            with pytest.raises(PermissionError):
                organizer._transfer(a / "IMG_1.CR2", b, safe.move)
        assert content(a) == before and len(content(b)) == 4


def _dies_on_bad(path, want_thumb=True):
    import os
    from raw_sorter.analyze import Analysis
    if "bad" in path:
        os._exit(3)
    return Analysis(path=path), None


def test_a_photo_that_takes_a_process_down(tmp_path, monkeypatch):
    from raw_sorter import analyze
    monkeypatch.setattr(analyze, "analyze_file", _dies_on_bad)
    paths = [f"photo{i}" for i in range(5)] + ["bad1"]
    found = {a.path: a.error for a, _ in analyze.analyze_many(paths, workers=2)}
    assert set(found) == set(paths) and [p for p, error in found.items() if error] == ["bad1"]
