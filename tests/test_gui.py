"""The desktop app, run without a screen."""
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication

from raw_sorter.scoring import UNSHARP


def pump(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait(cond, timeout=120):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        pump(100)


def test_auto_sort_review_and_learn(tmp_path, photo_factory):
    from raw_sorter.gui import theme
    from raw_sorter.gui.app import MainWindow

    shots = tmp_path / "show"
    shots.mkdir()
    for i in range(12):
        photo_factory(i, blur=5 if i in (3, 7) else 0).save(shots / f"IMG_{i:04d}.jpg")
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app)
    win = MainWindow()
    win.settings.auto_move = True                                        # "move automatically" on
    win.jpeg.setChecked(True)
    win.sort_timer.setInterval(10)
    win.show()
    win.open_folder(shots)
    wait(lambda: win.worker is None and win.sorter is None)
    items = {i.name: i for i in win.model.items}
    assert len(items) == 12
    assert items["IMG_0003.jpg"].rating == items["IMG_0007.jpg"].rating == UNSHARP
    out = shots / "Sorted" / "Airshow & aviation"
    assert len(list(out.glob("*/*.jpg"))) == 12                          # sorted automatically
    assert len(list((out / "Unsharp").glob("*.jpg"))) == 2

    win.proxy.set(order=0)
    win.select(0)                                                        # IMG_0000
    for r in (UNSHARP, 4, UNSHARP, 3):
        win.rate(r)
        pump(50)
    wait(lambda: win.store.label_count() == 4 and win.taste and win.taste.n_labels == 4)
    pump(300)
    wait(lambda: win.sorter is None and not win.sort_timer.isActive())
    assert (out / "Unsharp" / "IMG_0000.jpg").exists()                   # the folders followed you
    assert len(list(out.glob("*/*.jpg"))) == 12
    win.undo()
    assert win.store.label_count() == 3
    win.set_kind("sport")
    assert win.current().category == "sport"
    win.close()


def test_update_button(monkeypatch):
    from raw_sorter import updater
    from raw_sorter.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    monkeypatch.setattr(updater, "check", lambda v: updater.Release("v9.0.0", "dl", "notes", "page"))
    win.check_updates()
    wait(lambda: not win.jobs, 10)
    pump(50)
    assert win.update_btn.isVisibleTo(win) and win.update_btn.text() == "Update to v9.0.0"
    win.close()


def test_hands_free(monkeypatch, tmp_path, photo_factory):
    from raw_sorter.gui.app import REVIEW, MainWindow
    from raw_sorter.learning import TasteModel

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for i in range(4):
        photo_factory(i).save(inbox / f"IMG_{i:04d}.jpg")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.jpeg.setChecked(True)
    win.settings.hands_free, win.settings.watch_folder, win.settings.auto_move = True, str(inbox), True
    assert not win.hands_free_ready()                                    # not trained yet
    monkeypatch.setattr(TasteModel, "ready", property(lambda s: True))
    win.taste = TasteModel()
    assert win.hands_free_ready()
    win.start_hands_free()
    idle = lambda: win.worker is None and win.sorter is None and not win.sort_timer.isActive()
    wait(idle)
    assert win.proxy.rating == REVIEW and win.watching
    for i in range(4, 7):                                                # a new card arrives
        photo_factory(i, blur=5 if i == 6 else 0).save(inbox / f"IMG_{i:04d}.jpg")
    win.scan_new()
    wait(idle)
    pump(200)
    wait(idle)
    assert len(win.model.items) == 7
    assert len(list((inbox / "Sorted").glob("*/*/*.jpg"))) == 7
    assert "need your review" in win.status.text()
    win.close()


def test_multi_select_and_names(tmp_path, photo_factory):
    from PySide6.QtCore import QItemSelection, QItemSelectionModel
    from raw_sorter.gui.app import MainWindow
    from raw_sorter.names import TYPE

    shots = tmp_path / "show"
    shots.mkdir()
    for i in range(6):
        photo_factory(i).save(shots / f"IMG_{i:04d}.jpg")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.settings.auto_move = True
    win.jpeg.setChecked(True)
    win.show()
    win.open_folder(shots)
    idle = lambda: win.worker is None and win.sorter is None
    wait(idle)
    win.proxy.set(order=0)

    def pick(*rows):        # like Ctrl+clicking these thumbnails
        sel = QItemSelection()
        for r in rows:
            sel.select(win.proxy.index(r, 0), win.proxy.index(r, 0))
        win.grid.selectionModel().select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        win.grid.selectionModel().setCurrentIndex(win.proxy.index(rows[0], 0), QItemSelectionModel.SelectionFlag.NoUpdate)

    items = {i.name: i for i in win.model.items}
    pick(0, 1, 2)
    assert len(win.selected()) == 3
    win.set_kind("sport")
    assert [items[f"IMG_000{i}.jpg"].category for i in range(4)] == ["sport"] * 3 + ["airshow"]
    pick(0, 1, 2)
    win.rate(4)
    assert win.store.label_count() == 3 and items["IMG_0002.jpg"].user_rating == 4
    win.undo()                                       # one undo takes back the whole group
    assert win.store.label_count() == 0
    win.set_kind("airshow")
    pick(3, 4)
    win.set_names(TYPE, ["F-4 Phantom"])
    assert items["IMG_0004.jpg"].names == {TYPE: ["F-4 Phantom"]}
    assert items["IMG_0005.jpg"].suggested[TYPE] == ["F-4 Phantom"]   # recognised from the two you named
    pick(5)
    win.accept()                                     # Space: agree with rating and type
    assert items["IMG_0005.jpg"].names == {TYPE: ["F-4 Phantom"]} and items["IMG_0005.jpg"].confirmed
    assert win.who_box.findData("F-4 Phantom") > 0
    pump(300)
    wait(lambda: idle() and not win.sort_timer.isActive())
    xmps = list((shots / "Sorted").rglob("IMG_0005.xmp"))
    assert xmps and "F-4 Phantom" in xmps[0].read_text("utf-8")
    win.close()


def test_suggest_only_until_you_sort(monkeypatch, tmp_path, photo_factory):
    from PySide6.QtWidgets import QMessageBox
    from raw_sorter.gui.app import MainWindow

    shots = tmp_path / "show"
    shots.mkdir()
    for i in range(5):
        photo_factory(i, blur=5 if i == 4 else 0).save(shots / f"IMG_{i:04d}.jpg")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    assert not win.settings.auto_move                                    # default: only suggest
    win.jpeg.setChecked(True)
    win.show()
    win.open_folder(shots)
    idle = lambda: win.worker is None and win.sorter is None
    wait(idle)
    pump(1700)                                                           # corrections / timers: still nothing moves
    assert not (shots / "Sorted").exists()
    assert win.sort_btn.text() == "Sort files (5)" and win.sort_btn.isEnabled()
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.Yes)
    win.sort_files()
    wait(idle)
    assert "Copy 5 photos" in asked[0] and "Unsharp: 1" in asked[0]
    assert len(list((shots / "Sorted").rglob("*.jpg"))) == 5
    assert win.sort_btn.text() == "Sort files" and not win.sort_btn.isEnabled()
    win.proxy.set(order=0)
    win.select(0)
    win.rate(2)                                                          # a correction afterwards ...
    pump(1700)
    wait(idle)
    assert win.sort_btn.text() == "Sort files (1)"                       # ... waits for your click
    assert not list((shots / "Sorted").rglob("2 stars/*.jpg"))
    win.sort_files()
    wait(idle)
    assert len(list((shots / "Sorted").rglob("2 stars/IMG_0000.jpg"))) == 1
    assert len(list((shots / "Sorted").rglob("*.jpg"))) == 5             # moved within, not copied twice
    win.close()


def test_correct_dark_photos(monkeypatch, tmp_path, photo_factory):
    import numpy as np
    from PIL import Image
    from PySide6.QtCore import QItemSelection, QItemSelectionModel
    from PySide6.QtWidgets import QMessageBox
    from raw_sorter.gui.app import DARK, MainWindow

    shots = tmp_path / "show"
    shots.mkdir()
    for i in range(4):
        img = photo_factory(i)
        if i < 3:   # three dark ones
            img = Image.fromarray((((np.asarray(img, np.float32) / 255) ** 2.2 * 0.25) ** (1 / 2.2) * 255).astype(np.uint8))
        img.save(shots / f"IMG_{i:04d}.jpg")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.jpeg.setChecked(True)
    win.show()
    win.open_folder(shots)
    idle = lambda: win.worker is None and win.sorter is None
    wait(idle)
    assert win.rating_items[DARK].data(Qt.ItemDataRole.UserRole + 2) == 3   # "Too dark (3)"
    win.rating_list.setCurrentItem(win.rating_items[DARK])
    assert win.proxy.rowCount() == 3
    win.select(0)
    assert "Too dark" in win.detail.exp_info.text() and win.detail.ev.value() >= 1.0
    sel = QItemSelection(win.proxy.index(0, 0), win.proxy.index(2, 0))          # Shift+click: all three
    win.grid.selectionModel().select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
    win.detail.fix_btn.click()                                                 # "Correct 3 photos"
    items = {i.name: i for i in win.model.items}
    assert all(items[f"IMG_000{i}.jpg"].exposure >= 1.0 for i in range(3)) and items["IMG_0003.jpg"].exposure is None
    assert win.proxy.rowCount() == 0                                           # nothing too dark left
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    win.sort_files()
    wait(idle)
    xmp = next((shots / "Sorted").rglob("IMG_0000.xmp")).read_text("utf-8")
    assert "crs:Exposure2012=" in xmp
    win.close()


def test_full_screen(tmp_path, photo_factory):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent
    from raw_sorter.gui.app import MainWindow

    shots = tmp_path / "show"
    shots.mkdir()
    for i in range(3):
        photo_factory(i).save(shots / f"IMG_{i:04d}.jpg")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.jpeg.setChecked(True)
    win.show()
    win.open_folder(shots)
    wait(lambda: win.worker is None and win.sorter is None)
    win.select(0)
    win.grid.doubleClicked.emit(win.proxy.index(0, 0))
    v = win.viewer
    assert v.isVisible() and "IMG_0000.jpg" in v.caption and "1 / 3" in v.caption
    wait(lambda: win.full_pm is not None)
    assert win.full_pm.width() == 1800                      # full resolution, not the preview
    v.keys[Qt.Key.Key_4]()                                  # rate while full screen
    assert "IMG_0001.jpg" in v.caption                      # auto-advance moved on
    v.keys[Qt.Key.Key_Left]()
    assert "IMG_0000.jpg" in v.caption and "★★★★☆" in v.caption and "suggested" not in v.caption
    wait(lambda: win.full_pm is not None and not v.loading)
    v.press = QPointF(100, 100)
    v._toggle()
    assert v.zoom and v._rect().width() >= 1800 / v.devicePixelRatioF() - 1
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QWheelEvent
    def wheel(notches):
        v.wheelEvent(QWheelEvent(QPointF(200, 150), QPointF(200, 150), QPoint(), QPoint(0, 120 * notches),
                                 Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                 Qt.ScrollPhase.NoScrollPhase, False))
    before = v.s
    wheel(1)
    assert v.s > before                                     # wheel up: zoom in
    wheel(-30)
    assert not v.zoom                                       # all the way out: whole photo again
    from PySide6.QtTest import QTest
    QTest.keyClick(v, Qt.Key.Key_Z)
    assert v.zoom
    QTest.keyClick(v, Qt.Key.Key_Z)
    assert not v.zoom
    QTest.keyClick(v, Qt.Key.Key_PageDown)
    assert "IMG_0001.jpg" in v.caption
    QTest.keyClick(v, Qt.Key.Key_PageUp)
    assert "IMG_0000.jpg" in v.caption
    wait(lambda: win.full_pm is not None)
    wheel(2)
    left = v._rect().x()
    v.press = v.last = QPointF(300, 300)
    v.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(250, 300), QPointF(250, 300),
                                 Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert v._rect().x() < left                             # dragged to the left
    v.close()
    assert not v.isVisible()
    win.close()


def test_overexposure_and_focus_points(tmp_path, photo_factory, monkeypatch):
    from raw_sorter.gui import app as gui
    from raw_sorter.store import Store

    shots = tmp_path / "show"
    shots.mkdir()
    photo = photo_factory(1)
    photo.paste((255, 255, 255), (0, 0, 600, 1200))         # the left third is burnt out
    photo.save(shots / "IMG_0000.jpg")
    monkeypatch.setattr(gui, "focus_points", lambda path: ((0.75, 0.25, 0.1, 0.1),))
    app = QApplication.instance() or QApplication([])
    win = gui.MainWindow()
    win.jpeg.setChecked(True)
    win.show()
    win.open_folder(shots)
    wait(lambda: win.worker is None and win.sorter is None)
    win.select(0)
    wait(lambda: win.previews)
    d = win.detail

    def red(image, x, y):
        """Red within a few pixels of this spot of the photo?"""
        colours = [image.pixelColor(round(x) + i, round(y)) for i in range(-4, 5)]
        return any(c.red() > 200 and c.green() < 90 and c.blue() < 90 for c in colours)

    def preview(x, y):
        image, photo = d.preview.grab().toImage(), d.preview.pm           # the photo is in the middle, scaled to fit
        scale = min(image.width() / photo.width(), image.height() / photo.height())
        return red(image, image.width() / 2 + (x - 0.5) * photo.width() * scale, image.height() / 2 + (y - 0.5) * photo.height() * scale)
    assert not preview(0.1, 0.5) and not preview(0.7, 0.25)
    d.clipping.click()
    assert preview(0.1, 0.5) and not preview(0.7, 0.25)
    d.focus.click()
    assert preview(0.7, 0.25)                               # the left side of the box
    saved = Store().load_settings()
    assert saved.show_clipping and saved.show_focus

    win.full_screen()
    v = win.viewer
    wait(lambda: win.full_pm is not None)

    def full(x, y):
        r = v._rect()
        return red(v.grab().toImage(), r.x() + x * r.width(), r.y() + y * r.height())
    assert full(0.1, 0.5) and full(0.7, 0.25)
    v.keys[Qt.Key.Key_O]()
    v.keys[Qt.Key.Key_P]()
    assert not full(0.1, 0.5) and not full(0.7, 0.25)
    v.close()
    win.close()


def test_develop_opens_photos_or_the_folder(tmp_path, photo_factory, monkeypatch):
    from raw_sorter import developer
    from raw_sorter.gui import app as gui

    shots = tmp_path / "show"
    shots.mkdir()
    for i in range(2):
        photo_factory(i).save(shots / f"IMG_{i:04d}.jpg")
    QApplication.instance() or QApplication([])
    win = gui.MainWindow()
    win.jpeg.setChecked(True)
    assert not win.develop_btn.isEnabled()
    win.open_folder(shots)
    wait(lambda: win.worker is None and win.sorter is None)
    win.select(1)
    photo = shots / win.current().name

    started, opened = [], []
    exe = tmp_path / "RAWDeveloper.exe"
    monkeypatch.setattr(developer, "find", lambda: exe)
    monkeypatch.setattr(developer.subprocess, "Popen", lambda args, env, cwd: started.append((args, env)))
    monkeypatch.setenv("QT_PLUGIN_PATH", "ours")
    win.develop_folder.trigger()
    assert started[0][0] == [str(exe), str(shots), "--select", str(photo), "--browse"]
    assert "QT_PLUGIN_PATH" not in started[0][1] and "PATH" in started[0][1]

    moved = shots / "Sorted" / photo.name                                 # sorted with "move": follow the photo
    moved.parent.mkdir()
    win.pool.waitForDone()
    photo.rename(moved)                                                   # (the preview is no longer being read)
    win.store.save_placements({str(photo): str(moved)})
    win.develop_folder.trigger()
    assert started[1][0] == [str(exe), str(moved.parent), "--select", str(moved), "--browse"]

    win._develop_menu()
    assert win.develop_photos.text() == "This photo"
    win.develop_photos.trigger()
    chosen = started[2][0]
    assert chosen[:5] == [str(exe), str(moved.parent), "--select", str(moved), "--only"]
    assert Path(chosen[5]).read_text("utf-8").splitlines() == [str(moved)]
    win.grid.selectAll()                                                  # several, now in two folders
    win._develop_menu()
    assert win.develop_photos.text() == "The 2 selected photos"
    win.develop_photos.trigger()
    assert set(Path(started[3][0][5]).read_text("utf-8").splitlines()) == {str(moved), str(shots / "IMG_0000.jpg")}

    monkeypatch.setattr(developer, "find", lambda: None)                  # not installed: offer the download page
    monkeypatch.setattr(gui.QMessageBox, "question", lambda *a, **k: gui.QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(gui.QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    win.develop_folder.trigger()
    assert opened == [developer.PAGE] and len(started) == 4
    win.close()


def test_looks_like_raw_developer(monkeypatch, tmp_path):
    """The colours follow the choice in RAW Developer; without it, or with nonsense, the usual ones are used."""
    from raw_sorter.gui import theme
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("RAW_DEVELOPER_HOME", str(tmp_path))
    for text, accent, background in (('{"accent": "#4c9dff", "background": "grey"}', "#4c9dff", "#2b2b2b"),
                                     ('{"accent": "nonsense", "background": 5}', theme.GOLD, "#141518"),
                                     ("[]", theme.GOLD, "#141518")):
        (tmp_path / "settings.json").write_text(text)
        theme.apply_theme(app)
        assert (theme.ACCENT, theme.BG) == (accent, background)


def test_preferences(tmp_path):
    from raw_sorter.gui.widgets import SettingsDialog
    from raw_sorter.scoring import Settings
    app = QApplication.instance() or QApplication([])
    dialog = SettingsDialog(Settings(), "out", 3)
    dialog.updates.setChecked(False)
    dialog.xmp.setChecked(False)
    dialog.watch.setText("inbox")
    changed = Settings()
    dialog.apply_to(changed)
    assert not changed.check_updates and not changed.write_xmp and changed.watch_folder == "inbox"
    assert changed.distribution == Settings().distribution


def test_file_types_apply_at_once(tmp_path, photo_factory):
    from raw_sorter.gui.app import MainWindow
    for i in range(2):
        photo_factory(i).save(tmp_path / f"IMG_{i}.jpg")
    (tmp_path / "more").mkdir()
    photo_factory(3).save(tmp_path / "more" / "IMG_3.jpg")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.jpeg.setChecked(True)
    win.recursive.setChecked(False)
    win.open_folder(tmp_path)
    wait(lambda: win.worker is None)
    assert len(win.model.items) == 2
    win.recursive.setChecked(True)
    wait(lambda: win.worker is None)
    assert len(win.model.items) == 3
    win.recursive.setChecked(False)
    win.close()


def test_rename_button_and_setting(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    from raw_sorter.gui.app import MainWindow
    from raw_sorter.gui.widgets import SettingsDialog
    from test_core import shot_with_exif

    shots = tmp_path / "show"
    shots.mkdir()
    for i in range(3):
        shot_with_exif(shots / f"IMG_{i:04d}.JPG", when=f"2026:06:27 10:04:1{i // 2}", subsec=str(i), seed=i)
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.jpeg.setChecked(True)
    win.show()
    assert win.settings.rename and not win.rename_btn.isVisible()            # automatic: no button
    dlg = SettingsDialog(win.settings, "x", 0)
    dlg.rename.setChecked(False)
    dlg.pattern.setEditText("")
    for b in dlg.findChildren(type(dlg.check_now)):
        if b.text() in ("Date", "Nr"):
            b.click()                                                   # build "{date}_{nr}" with the buttons
    assert dlg.pattern.currentText() == "{date}_{nr}" and "2026-06-27_00.CR2" in dlg.example.text()
    dlg.apply_to(win.settings)
    win.show_rename_button()
    assert win.rename_btn.isVisible()                                # by hand: the button is there
    win.open_folder(shots)
    wait(lambda: win.worker is None and win.sorter is None)
    for i in range(win.proxy.rowCount()):
        win.select(i)
        win.rate(3)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    win.sort_files()
    wait(lambda: win.sorter is None)
    sorted_names = sorted(p.name for p in (shots / "Sorted").rglob("*.JPG"))
    assert sorted_names == ["IMG_0000.JPG", "IMG_0001.JPG", "IMG_0002.JPG"]     # not renamed unasked
    win.rename_files()
    assert sorted(p.name for p in (shots / "Sorted").rglob("*.JPG")) == [
        "2026-06-27_00.JPG", "2026-06-27_01.JPG", "2026-06-27_02.JPG"]
    assert sorted(p.name for p in shots.glob("*.JPG")) == ["IMG_0000.JPG", "IMG_0001.JPG", "IMG_0002.JPG"]  # originals kept
    assert win.unsorted() == []
    win.close()


def test_detail_panel_at_any_size():
    """The scrolling part once made Qt lay it out without end (a crash) at some heights."""
    from PySide6.QtGui import QPixmap
    from raw_sorter.gui.widgets import DetailPanel
    app = QApplication.instance() or QApplication([])
    panel, picture = DetailPanel(), QPixmap(1400, 933)
    picture.fill()
    panel.show()
    for n, (width, height) in enumerate((w, h) for w in (360, 395, 470) for h in range(500, 1300, 5)):
        panel.resize(width, height)
        panel.set_images(*(picture, picture) if n % 2 else (None, None))
        panel.notes.setText("a longer note " * (n % 23))
        panel.exp_info.setText("text " * (n % 31))
        app.processEvents()
    panel.close()


def test_compare_with_the_exports(monkeypatch, tmp_path):
    import json
    from raw_sorter import developer
    from raw_sorter.gui import app as gui
    from raw_sorter.gui.compare import CompareDialog
    from test_core import shot_with_exif

    raw, out = tmp_path / "raw", tmp_path / "out"
    (raw / "Day 2").mkdir(parents=True)
    out.mkdir()
    for i, name in enumerate(("IMG_1", "IMG_2", "Day 2/IMG_3")):
        shot_with_exif(raw / f"{name}.cr2", when=f"2026:06:27 10:04:0{i}", seed=i, kind="tiff")
    shot_with_exif(out / "IMG_1.jpg", when="2026:06:27 10:04:00")
    home = tmp_path / "developer"
    home.mkdir()
    monkeypatch.setenv("RAW_DEVELOPER_HOME", str(home))
    assert developer.last_export() == (None, None)
    (home / "settings.json").write_text(json.dumps({"auto": {"source": str(raw), "output": str(out)}}))
    QApplication.instance() or QApplication([])
    win = gui.MainWindow()
    started = []
    monkeypatch.setattr(win, "_start_developer", lambda *a: started.append(a))
    monkeypatch.setattr(gui.QMessageBox, "question", lambda *a, **k: gui.QMessageBox.StandardButton.Yes)

    def use(dialog):                                                       # it knows both folders and compares at once
        assert (dialog.raw.text(), dialog.out.text()) == (str(raw), str(out)) and dialog.deep.isChecked()
        wait(lambda: not dialog.busy)
        assert [dialog.list.item(i).text() for i in range(dialog.list.count())] == ["IMG_3.cr2", "IMG_2.cr2"]
        assert dialog.result.text().startswith("2 of 3") and dialog.target.text() == str(tmp_path / "raw - to adjust")
        dialog.move.click()
        wait(lambda: not dialog.busy)

    monkeypatch.setattr(CompareDialog, "exec", use)
    win.compare_exports()
    todo = tmp_path / "raw - to adjust"
    assert sorted(p.name for p in todo.rglob("*.cr2")) == ["IMG_2.cr2", "IMG_3.cr2"] and (todo / "Day 2").is_dir()
    assert started == [(todo, todo / "Day 2" / "IMG_3.cr2", [todo / "Day 2" / "IMG_3.cr2", todo / "IMG_2.cr2"])]
    assert win.store.placements()[str(raw / "IMG_2.cr2")] == str(todo / "IMG_2.cr2")      # RAW Developer finds the edits with this
    win.close()
