"""Main window: analyse a folder, sort it automatically, learn from every correction."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from PySide6.QtCore import (QAbstractListModel, QItemSelectionModel, QModelIndex, QObject, QRunnable, QSettings,
                            QSortFilterProxyModel, Qt, QThread, QThreadPool, QTimer, QUrl, Signal)
from PySide6.QtGui import QDesktopServices, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QListView,
                               QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton,
                               QSlider, QSplitter, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from .. import __version__, developer, exif, safe, updater
from ..analyze import Analysis, analyze_many, default_workers
from ..classify import CATEGORIES, LABELS
from ..focus import focus_points
from ..loader import find_photos, load_preview
from ..organizer import FOLDERS, SyncResult, rename, sync, target_folder, up_to_date
from ..learning import FULL_AT
from ..names import PERSON, TYPE
from ..scoring import UNSHARP, Prediction, Rater, brighten, dark_ev, needs_review, references, scene_features
from ..store import Store
from . import theme
from .compare import CompareDialog
from .widgets import CountDelegate, CountRole, DetailPanel, ItemRole, PhotoDelegate, SettingsDialog, Viewer, label, qimage

APP = "RAW Sorter"
ALL, REVIEW, DARK, TODO, ERRORS = "all", "review", "dark", "todo", "errors"
KEYS = ("<b>1–5</b> rate · <b>X</b> unsharp · <b>Space</b> accept · <b>0</b> clear · <b>Ctrl+Z</b> undo · "
        "<b>← →</b> browse · <b>double-click</b> / <b>F</b> full screen · <b>Z</b> 100% there · "
        "<b>O</b> overexposure · <b>P</b> focus points · <b>D</b> develop these photos · <b>Shift+D</b> the folder · <b>C</b> compare with the exports<br><b>Ctrl/Shift+click</b>, <b>Ctrl+A</b>: select several, then rate, set the kind or "
        "name them all at once")


@dataclass
class Item:
    path: str
    analysis: Analysis
    thumb: QImage | None = None
    user_rating: int | None = None
    prediction: Prediction | None = None
    names: dict = field(default_factory=dict)        # PERSON/TYPE -> names you gave
    suggested: dict = field(default_factory=dict)    # PERSON/TYPE -> names it recognised
    exposure: float | None = None                    # your exposure correction (stops)

    def who(self, type_: str) -> list[str]:
        return self.names[type_] if self.names.get(type_) else self.suggested.get(type_, [])

    all_names = property(lambda s: s.who(PERSON) + s.who(TYPE))
    name = property(lambda s: Path(s.path).name)
    confirmed = property(lambda s: s.user_rating is not None)
    failed = property(lambda s: bool(s.analysis.error))
    category = property(lambda s: s.prediction.category if s.prediction else s.analysis.category)

    @property
    def rating(self) -> int | None:
        return self.user_rating if self.user_rating is not None else self.prediction and self.prediction.rating


class Photos(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[Item] = []

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.items)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        item = self.items[index.row()]
        return {ItemRole: item, Qt.ItemDataRole.DisplayRole: item.name,
                Qt.ItemDataRole.ToolTipRole: item.analysis.error or item.path}.get(role)

    def reset(self, items: list[Item] | None = None) -> None:
        self.beginResetModel()
        self.items = items or []
        self.endResetModel()

    def add(self, new: list[Item]) -> None:
        self.beginInsertRows(QModelIndex(), len(self.items), len(self.items) + len(new) - 1)
        self.items += new
        self.endInsertRows()

    def changed(self) -> None:
        if self.items:
            self.dataChanged.emit(self.index(0), self.index(len(self.items) - 1))


class Filter(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rating, self.kind, self.order, self.who = ALL, ALL, 0, ALL
        self.setDynamicSortFilter(True)

    def set(self, **kw) -> None:
        self.__dict__.update(kw)
        self.invalidate()
        self.sort(0)

    def filterAcceptsRow(self, row, parent) -> bool:
        it = self.sourceModel().items[row]
        if it.failed:
            return self.rating in (ALL, ERRORS) and self.kind == ALL
        return ((self.kind == ALL or it.category == self.kind) and (self.who == ALL or self.who in it.all_names) and
                (self.rating == ALL or (self.rating == TODO and not it.confirmed) or it.rating == self.rating or
                 (self.rating == REVIEW and not it.confirmed and needs_review(it.prediction)) or
                 (self.rating == DARK and not it.exposure and dark_ev(it.analysis, it.category) > 0)))

    def lessThan(self, left, right) -> bool:
        a, b = left.data(ItemRole), right.data(ItemRole)
        if self.order == 1:
            return (a.rating or 0, a.prediction.score if a.prediction else 0) > (
                b.rating or 0, b.prediction.score if b.prediction else 0)
        if self.order == 2:
            return a.analysis.sharpness > b.analysis.sharpness
        return a.name.lower() < b.name.lower()


class Analyser(QThread):
    result = Signal(object, object)     # Analysis, QImage | None

    def __init__(self, paths, store, parent=None):
        super().__init__(parent)
        self.paths, self.store = paths, store

    def run(self) -> None:
        for a, thumb in analyze_many(self.paths, self.store, default_workers(), should_stop=self.isInterruptionRequested):
            self.result.emit(a, QImage.fromData(thumb) if thumb else None)


class Sorter(QThread):
    done = Signal(object)

    def __init__(self, args: tuple, kw: dict, parent=None):
        super().__init__(parent)
        self.args, self.kw = args, kw

    def run(self) -> None:
        try:
            result = sync(*self.args, **self.kw)
        except Exception as exc:  # noqa: BLE001  (the window waits for an answer)
            result = SyncResult(placed=dict(self.args[2]), errors=[str(exc)])
        self.done.emit(result)


class Job(QThread):
    """Runs fn(progress) off the GUI thread; emits its result, or the exception it raised."""
    done = Signal(object)
    progress = Signal(int, int)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self) -> None:
        try:
            self.done.emit(self.fn(self.progress.emit))
        except Exception as e:
            self.done.emit(e)


class _Ready(QObject):
    ready = Signal(int, str, object, object)


class Preview(QRunnable):
    """Large preview plus a 100% crop around the sharpest spot (or the eyes)."""

    def __init__(self, token: int, key: str, path: str, focus: tuple[float, float], signals: _Ready):
        super().__init__()
        self.token, self.key, self.path, self.focus, self.signals = token, key, path, focus, signals

    def run(self) -> None:
        try:
            full = load_preview(Path(self.path), 100_000)
        except Exception:
            return self.signals.ready.emit(self.token, self.key, None, None)
        w, h = min(full.width, 480), min(full.height, 320)
        x = max(0, min(full.width - w, int(self.focus[0] * full.width) - w // 2))
        y = max(0, min(full.height - h, int(self.focus[1] * full.height) - h // 2))
        crop = full.crop((x, y, x + w, y + h))
        full.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
        self.signals.ready.emit(self.token, self.key, qimage(full), qimage(crop))


class FullImage(QRunnable):
    """The whole photo at full resolution for the full-screen view (with your exposure correction)."""

    def __init__(self, token: int, key: str, path: str, ev: float, signals: _Ready):
        super().__init__()
        self.token, self.key, self.path, self.ev, self.signals = token, key, path, ev, signals

    def run(self) -> None:
        try:
            full = load_preview(Path(self.path), 100_000).convert("RGB")
            if self.ev:
                import numpy as np
                full = Image.fromarray(brighten(np.asarray(full), self.ev))
        except Exception:
            return self.signals.ready.emit(self.token, self.key, None, None)
        self.signals.ready.emit(self.token, self.key, qimage(full), None)


def filter_list(keys, on_pick) -> tuple[QListWidget, dict]:
    lst, items = QListWidget(), {}
    lst.setObjectName("Filters")
    lst.setItemDelegate(CountDelegate(lst))
    lst.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    for key in keys:
        items[key] = it = QListWidgetItem()
        it.setData(Qt.ItemDataRole.UserRole, key)
        lst.addItem(it)
    lst.setCurrentRow(0)
    lst.currentItemChanged.connect(lambda cur, _: cur and on_pick(cur.data(Qt.ItemDataRole.UserRole)))
    return lst, items


class MainWindow(QMainWindow):
    trouble = Signal(str)               # something unexpected, from any thread

    def __init__(self, store: Store | None = None):
        super().__init__()
        self.store = store or Store()
        self.settings = self.store.load_settings()
        self.taste, self.kinds = self.store.load_models()
        self.rater = Rater(self.settings, self.taste, self.kinds)
        self.qs = QSettings("RAWSorter", "RAWSorter")
        self.folder: Path | None = None
        self.worker: Analyser | None = None
        self.sorter: Sorter | None = None
        self.resort = False
        self.pending: list[Item] = []
        self.labels: dict[str, int] = {}
        self.chosen: dict[str, str] = {}
        self.named: dict[str, dict] = {}
        self.edits: dict[str, float] = {}
        self.name_model = self.store.name_model()
        self.refs: dict[str, float] = {}
        self.undo_stack: list[list[tuple[str, int | None]]] = []
        self.token, self.previews = 0, {}
        self.pool = QThreadPool.globalInstance()
        self.ready = _Ready(self)           # one long-lived receiver for all preview jobs
        self.ready.ready.connect(self.preview_ready)

        self.setWindowTitle(APP)
        self.setWindowIcon(theme.app_icon())
        self.setAcceptDrops(True)
        self.resize(1500, 920)
        self.model, self.proxy = Photos(self), Filter(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.sort(0)
        bar, centre = self._toolbar(), QWidget()
        self._body()
        box = QVBoxLayout(centre)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(bar)
        box.addWidget(self.stack, 1)
        self.setCentralWidget(centre)
        self.status, self.progress = label("Ready"), QProgressBar()
        self.progress.setFixedSize(220, 6)
        self.progress.hide()
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.progress)
        self.update_btn = self._button("", self.update_now, primary=True)
        self.update_btn.hide()
        self.release: updater.Release | None = None
        self.jobs: list[Job] = []
        self.statusBar().addPermanentWidget(self.update_btn)
        self.statusBar().addPermanentWidget(label("Photos stay on your PC"))
        for key, fn in [(str(n), lambda n=n: self.rate(n)) for n in range(1, 6)] + [
                ("X", lambda: self.rate(UNSHARP)), ("0", lambda: self.rate(None)), ("Space", self.accept),
                ("Ctrl+Z", self.undo), ("Ctrl+O", self.choose_folder), ("Right", lambda: self.step(1)),
                ("Left", lambda: self.step(-1)), ("O", self.detail.clipping.click),
                ("P", self.detail.focus.click), ("F", self.full_screen), ("Return", self.full_screen),
                ("F11", self.full_screen), ("PgUp", lambda: self.step(-1)), ("PgDown", lambda: self.step(1)),
                ("Ctrl+,", self.open_settings), ("D", lambda: self.develop_btn.isEnabled() and self.develop(False)),
                ("Shift+D", lambda: self.develop_btn.isEnabled() and self.develop(True)),
                ("C", self.compare_exports)]:
            QShortcut(QKeySequence(key), self).activated.connect(fn)
        self.viewer: Viewer | None = None
        self.full_token, self.full_key, self.full_pm = 0, None, None
        self.full_ready = _Ready(self)
        self.full_ready.ready.connect(self.full_loaded)
        self.flush_timer = QTimer(self, interval=400, timeout=self.flush)
        self.learn_timer = QTimer(self, singleShot=True, interval=350, timeout=self.retrain)
        self.sort_timer = QTimer(self, singleShot=True, interval=1500, timeout=self.auto_sort)
        self.watch_timer = QTimer(self, interval=20000, timeout=self.scan_new)   # hands-free inbox
        self.watching = False
        if (geo := self.qs.value("geometry")) is not None:
            self.restoreGeometry(geo)
        self.show_rename_button()
        self.update_side()

    # ------------------------------------------------------------------ layout
    def _toolbar(self) -> QWidget:
        """The bar at the top, laid out like the one of RAW Developer."""
        folder = QToolButton(text="Open folder…")
        folder.setToolTip("Open a folder with photos (Ctrl+O)")
        folder.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        folder.clicked.connect(self.choose_folder)
        menu = QMenu(folder)
        folder.setMenu(menu)
        self.recursive = menu.addAction("Include sub-folders")
        self.jpeg = menu.addAction("Show JPEG and TIFF too")
        menu.addSeparator()
        menu.addAction("RAW files without an export…", self.compare_exports)
        self.advance = QCheckBox("Auto-advance")
        self.advance.setToolTip("Jump to the next photo after rating")
        for box, key, default in ((self.recursive, "recursive", False), (self.jpeg, "jpeg", False),
                                  (self.advance, "advance", True)):
            box.setCheckable(True)
            box.setChecked(self.qs.value(key, default, type=bool))
        for option in (self.recursive, self.jpeg):
            option.toggled.connect(lambda _: self.folder and not self.watching and self.open_folder(self.folder))
        order = QComboBox()
        order.setToolTip("Order of the photos")
        order.setAccessibleName("Order of the photos")
        order.addItems(["File name", "Best first", "Sharpest first"])
        order.currentIndexChanged.connect(lambda i: self.proxy.set(order=i))
        self.size = QSlider(Qt.Orientation.Horizontal)
        self.size.setRange(120, 360)
        self.size.setFixedWidth(110)
        self.size.setToolTip("Size of the thumbnails")
        self.size.setAccessibleName("Size of the thumbnails")
        self.size.setValue(self.qs.value("thumb", 200, type=int))
        self.size.valueChanged.connect(lambda w: (self.delegate.set_width(w), self.grid.doItemsLayout()))
        self.open_out = self._button("Show sorted photos", self.show_output)
        self.develop_btn = QToolButton(text="Develop ▾")
        self.develop_btn.setToolTip("Go on in RAW Developer: with the selected photos (D) or the whole folder (Shift+D)")
        self.develop_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.develop_btn)
        menu.aboutToShow.connect(self._develop_menu)
        self.develop_btn.setMenu(menu)
        self.develop_photos = menu.addAction("This photo", lambda: self.develop(False))
        self.develop_folder = menu.addAction("The whole folder", lambda: self.develop(True))
        menu.addSeparator()
        menu.addAction("RAW files without an export…", self.compare_exports)
        self.rename_btn = self._button("Rename files", self.rename_files)
        self.rename_btn.setToolTip("Name the photos after when they were taken (the format is in the preferences); "
                                   "with several selected, only those")
        self.sort_btn = self._button("Sort files", self.sort_files, primary=True)
        self.sort_btn.setToolTip("Move or copy the photos into their star folders, as suggested and corrected")
        for b in (self.open_out, self.develop_btn, self.rename_btn, self.sort_btn):
            b.setEnabled(False)
        bar = QWidget(objectName="TopBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(bar)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(8)
        for w in (folder, order, self.size):
            row.addWidget(w)
        row.addStretch(1)
        for w in (self.advance, self._icon("↶", "Undo (Ctrl+Z)", self.undo), self.open_out, self.develop_btn, self.rename_btn,
                  self._icon("⚙", "Preferences (Ctrl+,)", self.open_settings), self.sort_btn):
            row.addWidget(w)
        return bar

    @staticmethod
    def _icon(text: str, tip: str, fn) -> QToolButton:
        b = QToolButton(text=text)
        b.setToolTip(tip)
        b.setAccessibleName(tip.split(" (")[0])
        b.clicked.connect(lambda: fn())
        return b

    @staticmethod
    def _button(text, fn, primary=False) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("Primary" if primary else "")
        b.clicked.connect(fn)
        return b

    def _body(self) -> None:
        self.stack = QStackedWidget()
        welcome = QWidget()
        wl = QVBoxLayout(welcome)
        wl.addStretch(1)
        icon = label("")
        icon.setPixmap(theme.app_icon().pixmap(96, 96))
        title = label("Sort your photos", "Welcome")
        sub = label("Open or drop a folder of RAW files (Canon, Nikon, Fujifilm, Olympus, Panasonic, Pentax, "
                    "Leica, DNG…).\nEvery photo is recognised (airshow, birds, wildlife, landscape, portrait, sport, "
                    "concert, macro, food…),\nchecked for sharpness and composition and given 1–5 stars or Unsharp.\n"
                    "Correct what you disagree with: the app learns your taste. Nothing moves until you press "
                    "Sort files.", "Muted")
        for w in (icon, title, sub):
            w.setAlignment(Qt.AlignmentFlag.AlignCenter)
            wl.addWidget(w)
        wl.addSpacing(12)
        btn = self._button("Open folder…", self.choose_folder, primary=True)
        btn.setFixedWidth(200)
        wl.addWidget(btn, alignment=Qt.AlignmentFlag.AlignCenter)
        last = self.qs.value("last_folder", "")
        if last and Path(last).is_dir():
            again = self._button(f"Reopen {Path(last).name}", lambda: self.open_folder(Path(last)))
            again.setFixedWidth(200)
            wl.addWidget(again, alignment=Qt.AlignmentFlag.AlignCenter)
        wl.addStretch(2)
        self.stack.addWidget(welcome)

        side = QWidget()
        side.setObjectName("Sidebar")
        side.setMinimumWidth(210)
        side.setMaximumWidth(300)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 4, 0, 12)
        self.folder_label, self.learn_label = label("", wrap=True), label("", wrap=True)
        self.kind_list, self.kind_items = filter_list([ALL] + CATEGORIES, lambda k: self.proxy.set(kind=k))
        self.rating_list, self.rating_items = filter_list([ALL, 5, 4, 3, 2, 1, UNSHARP, REVIEW, DARK, TODO, ERRORS],
                                                          lambda k: self.proxy.set(rating=k))
        self.rating_list.setMinimumHeight(140)
        self.rating_list.setMaximumHeight(10 * 31 + 4)   # all star rows; the kinds get the rest
        self.who_box = QComboBox()
        self.who_box.setToolTip("Show only photos of one person or one type (F-4, Eurofighter…)")
        self.who_box.currentIndexChanged.connect(lambda i: self.proxy.set(who=self.who_box.itemData(i) or ALL))
        self.learn_bar = QProgressBar()
        self.learn_bar.setFixedHeight(6)
        keys = label(f"<span style='color:{theme.MUTED}'>⌨ Hover for keyboard shortcuts</span>")
        keys.setToolTip(KEYS)
        for w, stretch in ((label("Folder", "First"), 0), (self.folder_label, 0),
                           (label("Kind of photo", "Section"), 0), (self.kind_list, 1),
                           (label("Who / what", "Section"), 0), (self.who_box, 0),
                           (label("Rating", "Section"), 0), (self.rating_list, 9),
                           (label("Your taste", "Section"), 0), (self.learn_label, 0), (self.learn_bar, 0), (keys, 0)):
            if w is self.who_box:
                row = QHBoxLayout()
                row.setContentsMargins(12, 0, 12, 0)
                row.addWidget(w)
                sl.addLayout(row)
                continue
            if isinstance(w, type(keys)) and w.objectName() not in ("Section", "First"):
                w.setContentsMargins(12, 0, 12, 0)
            sl.addWidget(w, stretch)

        self.grid = QListView()
        self.grid.setObjectName("Grid")
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)   # Ctrl/Shift+click, Ctrl+A
        self.grid.setUniformItemSizes(True)
        self.grid.setSpacing(4)
        self.grid.setMouseTracking(True)
        self.grid.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.delegate = PhotoDelegate(self.grid)
        self.delegate.set_width(self.size.value())
        self.grid.setItemDelegate(self.delegate)
        self.grid.setModel(self.proxy)
        self.grid.selectionModel().currentChanged.connect(lambda *_: self.show_detail(True))
        self.grid.selectionModel().selectionChanged.connect(self.selection_changed)
        self.grid.doubleClicked.connect(lambda _: self.full_screen())
        self.detail = DetailPanel()
        self.detail.rate.connect(self.rate)
        self.detail.accept.connect(self.accept)
        self.detail.kind_changed.connect(self.set_kind)
        self.detail.names_changed.connect(self.set_names)
        self.detail.exposure_set.connect(self.set_exposure)
        self.detail.clipping.setChecked(self.settings.show_clipping)
        self.detail.focus.setChecked(self.settings.show_focus)
        self.detail.marks_changed.connect(self.set_marks)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(1)
        for i, w in enumerate((side, self.grid, self.detail)):
            split.addWidget(w)
            split.setStretchFactor(i, int(i == 1))
        split.setSizes([230, 860, 420])
        self.stack.addWidget(split)

    # ------------------------------------------------------------------ folders
    def choose_folder(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, "Folder with RAW files", self.qs.value("last_folder", str(Path.home()))):
            self.open_folder(Path(folder))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = Path(e.mimeData().urls()[0].toLocalFile())
        self.open_folder(p if p.is_dir() else p.parent)

    def output(self) -> Path | None:
        if self.folder is None:
            return None
        return Path(self.settings.output).expanduser() if self.settings.output else self.folder / "Sorted"

    def stop(self) -> None:
        if self.worker:
            self.worker.requestInterruption()
            self.worker.wait(15000)
            self.worker = None
        if self.sorter:
            self.sorter.wait()

    def open_folder(self, folder: Path, watch: bool = False) -> None:
        self.stop()
        self.watching = watch
        self.watch_timer.stop()
        self.folder = folder
        photos = find_photos(folder, self.recursive.isChecked(), self.jpeg.isChecked(), skip=self.output())
        if not photos and not watch:
            self.folder = None
            QMessageBox.information(self, APP, f"No RAW files found in\n{folder}" +
                                    ("" if self.jpeg.isChecked() else "\n\nFor JPEG files, tick “Show JPEG and TIFF too” under the arrow of Open folder."))
            return
        self.qs.setValue("last_folder", str(folder))
        self.setWindowTitle(f"{folder.name} — {APP}" + (" (hands-free)" if watch else ""))
        self.model.reset()
        self.pending, self.previews, self.undo_stack, self.labels, self.chosen, self.named = [], {}, [], {}, {}, {}
        self.edits = {}
        self.stack.setCurrentIndex(1)
        self.develop_btn.setEnabled(True)
        self.sort_btn.setEnabled(False)
        if watch:
            self.watch_timer.start()
            self.rating_list.setCurrentItem(self.rating_items[REVIEW])     # you only look at the doubtful ones
        self._analyse(photos)

    def _analyse(self, photos: list[Path]) -> None:
        """Analyse photos and add them to the grid (the whole folder, or new arrivals in the inbox)."""
        paths = [str(p) for p in photos]
        self.labels.update(self.store.labels_for(paths))
        self.named.update(self.store.names_for(paths))
        self.edits.update(self.store.exposures_for(paths))
        self.chosen.update(self.store.kinds_for(paths))
        n = len(self.model.items) + len(photos)
        self.folder_label.setText(f"<b>{self.folder.name}</b><br><span style='color:{theme.MUTED}'>{n} photos" +
                                  (" · watching for new ones" if self.watching else "") + "</span>")
        if not photos:
            self.status.setText(f"Hands-free: watching {self.folder} for new photos")
            return
        self.worker = Analyser(photos, self.store, self)
        self.worker.result.connect(lambda a, t: self.pending.append(Item(a.path, a, t, self.labels.get(a.path),
                                                                                     names=self.named.get(a.path, {}),
                                                                                     exposure=self.edits.get(a.path))))
        self.worker.finished.connect(self.analysed)
        self.progress.setRange(0, n)
        self.progress.setValue(len(self.model.items))
        self.progress.show()
        self.status.setText(f"Analysing {len(photos)} photos…")
        self.flush_timer.start()
        self.worker.start()

    def scan_new(self) -> None:
        """Hands-free: pick up photos that arrived in the inbox since the last look."""
        if not self.watching or self.folder is None or self.worker or self.sorter or not self.folder.is_dir():
            return
        known = {i.path for i in self.model.items}
        new = [p for p in find_photos(self.folder, self.recursive.isChecked(), self.jpeg.isChecked(), skip=self.output())
               if str(p) not in known]
        if new:
            self._analyse(new)

    def hands_free_ready(self) -> bool:
        s = self.settings
        return bool(s.hands_free and s.watch_folder and Path(s.watch_folder).is_dir() and self.taste and self.taste.ready)

    def start_hands_free(self) -> None:
        self.open_folder(Path(self.settings.watch_folder), watch=True)

    def flush(self) -> None:
        if self.pending:
            batch, self.pending = self.pending, []
            self.model.add(batch)
            self.repredict()
            if not self.grid.currentIndex().isValid():
                self.select(0)
        if self.worker:
            self.progress.setValue(len(self.model.items))
            self.status.setText(f"Analysing… {len(self.model.items)} / {self.progress.maximum()}")

    def analysed(self) -> None:
        self.flush_timer.stop()
        self.worker = None
        self.flush()
        self.progress.hide()
        items = self.model.items
        bad = sum(i.failed for i in items)
        self.status.setText(f"{len(items)} photos analysed" + (f", {bad} unreadable" if bad else ""))
        self.update_side()
        if self.settings.auto_move:
            self.auto_sort()
        elif self.watching:
            doubt = sum(not i.confirmed and needs_review(i.prediction) for i in items)
            self.status.setText(f"Hands-free: new photos rated · {doubt} need your review · "
                                "press Sort files to move them")

    # ------------------------------------------------------------------ sorting
    def auto_sort(self, force: bool = False) -> None:
        """Bring the output folders in line with the current ratings (in the background). Only when you
        press Sort files (force), unless "move automatically" is on."""
        if self.folder is None or self.worker or not (force or self.settings.auto_move):
            return
        if self.sorter:            # busy: go again when it's done
            self.resort = True
            return
        items = [(i.path, i.rating, i.category, i.all_names, i.exposure) for i in self.model.items
                 if not i.failed and i.rating is not None]
        s = self.settings
        self.sorter = Sorter((items, self.output(), self.store.placements(), s.action, s.write_xmp, s.group_by_category),
                             {"record": lambda p, d: self.store.save_placements({p: d}),        # each move, at once
                              "rename": s.rename_pattern if s.rename else "",
                              "originals": self.originals([i[0] for i in items]) if s.rename else None}, self)
        self.sorter.done.connect(self.sorted)
        self.status.setText("Sorting…")
        self.sort_btn.setEnabled(False)
        self.sorter.start()

    def sorted(self, res) -> None:
        self.sorter.wait()
        self.sorter = None
        self.store.save_placements(res.placed)
        where = "ratings written to XMP" if self.settings.action == "xmp" else f"sorted into {self.output()}"
        n = res.changed if self.settings.action == "xmp" else len(res.placed)
        if self.watching:
            doubt = sum(not i.confirmed and needs_review(i.prediction) for i in self.model.items)
            where = f"sorted hands-free · {doubt} need your review"
        self.status.setText(f"{n} photos {where} ({res.changed} updated just now)" +
                            (f" · {len(res.errors)} problems: {res.errors[0]}" if res.errors else ""))
        self.update_side()
        if self.resort:
            self.resort = False
            self.auto_sort(force=True)

    def unsorted(self) -> list[Item]:
        """Rated photos that are not (yet) in the folder their rating and kind point to."""
        out, s = self.output(), self.settings
        rated = [i for i in self.model.items if not i.failed and i.rating is not None]
        if out is None or s.action == "xmp":
            return rated if out is not None else []
        norm = lambda p: os.path.normcase(os.path.abspath(p))
        root, placed = norm(out), self.store.placements()
        todo = []
        for i in rated:
            cur = placed.get(i.path)
            if not (cur and os.path.exists(cur)):
                cur = i.path if norm(i.path).startswith(root + os.sep) else None
            target = norm(target_folder(out, i.rating, i.category, s.group_by_category))
            if cur is None or norm(os.path.dirname(cur)) != target or (
                    i.exposure is not None and not up_to_date(Path(cur), (), i.exposure)) or (   # corrected since
                    s.rename and not self.well_named(i, Path(cur))):                          # to be renamed
                todo.append(i)
        return todo

    def sort_files(self) -> None:
        """Do what was suggested and corrected: move/copy the photos into their folders, after you confirm."""
        todo, s = self.unsorted(), self.settings
        if not todo:
            self.status.setText("Everything is already in its folder.")
            return
        counts = " · ".join(f"{FOLDERS[r]}: {n}" for r in FOLDERS if (n := sum(i.rating == r for i in todo)))
        if fixed := sum(bool(i.exposure) for i in todo):
            counts += f"\n{fixed} with an exposure correction (written to their XMP sidecars)"
        verb = {"copy": "Copy", "move": "Move", "xmp": "Write the ratings to XMP for"}[s.action]
        where = "" if s.action == "xmp" else f" into\n{self.output()}"
        extra = "\n\nThe originals leave the folder you opened." if s.action == "move" else ""
        if QMessageBox.question(self, "Sort files", f"{verb} {len(todo)} photos{where}?\n\n{counts}{extra}"
                                ) == QMessageBox.StandardButton.Yes:
            self.auto_sort(force=True)

    def show_output(self) -> None:
        if out := self.output():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))

    def _develop_menu(self) -> None:
        n = len(self.selected())
        self.develop_photos.setText(f"The {n} selected photos" if n > 1 else "This photo")
        self.develop_photos.setEnabled(bool(n))

    def develop(self, whole_folder: bool) -> None:
        """Go on in RAW Developer with the selected photos, or with the whole folder and the current photo selected."""
        places = [p for i in self.selected() if (p := Path(self.place(i))).exists()]       # sorting may have moved them
        item = self.current()
        photo = Path(self.place(item)) if item else None
        photo = photo if photo and photo.exists() else None
        if whole_folder:
            self._start_developer(photo.parent if photo else self.folder, photo)
        elif places:
            photo = photo if photo in places else places[0]
            self._start_developer(Path(os.path.commonpath([p.parent for p in places])), photo, places)

    def compare_exports(self) -> None:
        """Find the RAW files whose export is missing or was thrown away, and go on with those by hand."""
        dialog = CompareDialog(self.folder, self.recursive.isChecked(), self._job,
                               lambda photo, place: self.store.save_placements({photo: place}), self)
        dialog.exec()
        if dialog.moved and self.folder and not self.watching:
            self.open_folder(self.folder)
        if dialog.develop:
            self._start_developer(Path(dialog.target.text().strip()), dialog.develop[0], dialog.develop)

    def _start_developer(self, folder: Path, photo: Path | None, only: list[Path] | None = None) -> None:
        exe = developer.find()
        if exe:
            try:
                developer.start(exe, folder, photo, only)
                self.status.setText("Opening RAW Developer…")
            except OSError as exc:
                QMessageBox.warning(self, APP, f"RAW Developer could not be started:\n{exc}")
        elif QMessageBox.question(self, APP, "RAW Developer turns your RAW photos into JPEGs, with AI suggestions that "
                                  "learn your taste. It is not installed yet.\n\nOpen the download page?"
                                  ) == QMessageBox.StandardButton.Yes:
            QDesktopServices.openUrl(QUrl(developer.PAGE))

    # ------------------------------------------------------------------ rating & learning
    def repredict(self) -> None:
        items = self.model.items
        self.rater = Rater(self.settings, self.taste, self.kinds)
        for item, pred in zip(items, self.rater.predict([i.analysis for i in items], self.chosen)):
            item.prediction = pred
            item.suggested = self.name_model.suggest(item.analysis, item.category) if pred else {}
        self.refs = references([i.analysis for i in items], [i.category for i in items], self.settings)
        self.model.changed()
        self.proxy.invalidate()
        self.update_side()
        self.show_detail()

    def current(self) -> Item | None:
        idx = self.grid.currentIndex()
        return idx.data(ItemRole) if idx.isValid() else None

    def selected(self) -> list[Item]:
        """The selected photos (Ctrl/Shift+click), or else the current one; unreadable ones left out."""
        rows = sorted(self.grid.selectionModel().selectedIndexes(), key=lambda i: i.row())
        items = [i.data(ItemRole) for i in rows]
        cur = self.current()
        return [i for i in (items or [cur] * bool(cur)) if not i.failed]

    def selection_changed(self, *_) -> None:
        n = len(self.grid.selectionModel().selectedIndexes())
        self.detail.set_count(n)
        if n > 1:
            self.status.setText(f"{n} photos selected: 1–5, X, Space, kind and names apply to all of them")

    def select(self, row: int) -> None:
        if n := self.proxy.rowCount():
            idx = self.proxy.index(max(0, min(n - 1, row)), 0)
            self.grid.selectionModel().setCurrentIndex(idx, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            self.grid.scrollTo(idx)
        else:
            self.detail.show_item(None, 1.0)

    def step(self, delta: int) -> None:
        if self.stack.currentIndex() == 1:
            self.select(self.grid.currentIndex().row() + delta if self.grid.currentIndex().isValid() else 0)

    def rate(self, rating: int | None) -> None:
        self._rate([(i, rating) for i in self.selected()], advance=rating is not None)

    def accept(self) -> None:
        """Agree with the suggestions (rating and names) for the selected photos."""
        items = self.selected()
        todo = [(i, i.prediction.rating) for i in items if i.prediction and not i.confirmed]
        for type_ in (PERSON, TYPE):
            for i in items:
                if i.suggested.get(type_) and not i.names.get(type_):
                    self._name(i, type_, i.suggested[type_])
        if todo:
            self._rate(todo, advance=True)
        elif items and self.advance.isChecked() and len(items) == 1:
            self.step(1)
        if any(i.suggested.get(t) for i in items for t in (PERSON, TYPE)):
            self.names_learned()

    def _rate(self, pairs: list[tuple[Item, int | None]], advance: bool) -> None:
        if not pairs:
            return
        row, single = self.grid.currentIndex().row(), len(pairs) == 1
        self.undo_stack.append([(i.path, i.user_rating) for i, _ in pairs])
        self.apply(pairs)
        if not single:
            self.status.setText(f"{len(pairs)} photos rated")
        if advance and single and self.advance.isChecked():
            self.select(row + 1 if self.current() is pairs[0][0] else row)   # it may have left the filter
        elif not self.grid.currentIndex().isValid():
            self.select(row)

    def apply(self, pairs: list[tuple[Item, int | None]]) -> None:
        vecs = None
        for item, rating in pairs:
            item.user_rating = rating
            features, kind = None, item.category
            if rating is not None:   # features are relative to the folder ("sharper than most of this shoot")
                if vecs is None:
                    vecs = self.rater.feature_vectors([i.analysis for i in self.model.items], self.chosen)
                features, kind = vecs.get(item.path, (None, kind))
                self.store.set_kind(item.path, kind, scene_features(item.analysis), explicit=False)
            self.store.set_label(item.path, rating, features, kind)
        self.model.changed()
        self.update_side()
        self.show_detail()
        self.learn_timer.start()

    def undo(self) -> None:
        if self.undo_stack:
            group = self.undo_stack.pop()
            by_path = {i.path: i for i in self.model.items}
            self.apply([(by_path[p], old) for p, old in group if p in by_path])
            row = next(r for r, i in enumerate(self.model.items) if i.path == group[0][0])
            if (idx := self.proxy.mapFromSource(self.model.index(row))).isValid():
                self.grid.setCurrentIndex(idx)
            self.status.setText(f"Undone: {Path(group[0][0]).name}" + (f" and {len(group) - 1} more" if len(group) > 1 else ""))

    def set_kind(self, kind: str) -> None:
        items = [i for i in self.selected() if i.category != kind]
        if not items:
            return
        for item in items:
            self.chosen[item.path] = kind
            self.store.set_kind(item.path, kind, scene_features(item.analysis))
        rated = [(i, i.user_rating) for i in items if i.user_rating is not None]
        if rated:
            self.apply(rated)
        self.status.setText(f"{items[0].name if len(items) == 1 else f'{len(items)} photos'}: {LABELS[kind]}")
        self.repredict()
        self.learn_timer.start()

    def _name(self, item: Item, type_: str, names: list[str]) -> None:
        self.store.set_names(item.analysis, type_, names, item.category, self.name_model)
        item.names = {**item.names, type_: names}
        if not names:
            item.names.pop(type_)
        self.named[item.path] = item.names

    def set_names(self, type_: str, names: list[str]) -> None:
        """Name the people (or the aircraft / subject type) in the selected photos; it learns from it."""
        items = self.selected()
        for item in items:
            self._name(item, type_, names)
        what = ", ".join(names) or "no names"
        if items:
            self.status.setText(f"{items[0].name if len(items) == 1 else f'{len(items)} photos'}: {what}")
        self.names_learned()
        self.grid.setFocus()        # back to the photos, so 1-5 / X rate again

    def set_exposure(self, value) -> None:
        """Keep an exposure correction for the selected photos: a number of stops, "auto" (each dark photo
        its own suggestion) or None (take it back). Written to the XMP sidecars when you sort."""
        done = []
        for item in self.selected():
            ev = dark_ev(item.analysis, item.category) if value == "auto" else value
            if value == "auto" and not ev:
                continue                            # not dark: leave it
            if ev is None:
                ev = 0.0 if item.exposure else None # taken back: reset it in the sidecar as well
            item.exposure = ev
            self.edits[item.path] = ev
            self.store.set_exposure(item.path, ev)
            done.append(item)
        self.model.changed()
        self.update_side()
        self.show_detail()
        if done:
            what = "taken back" if value is None else "corrected"
            self.status.setText(f"{done[0].name if len(done) == 1 else f'{len(done)} photos'}: exposure {what}. "
                                "Press Sort files to write it to the XMP sidecars.")
        else:
            self.status.setText("None of the selected photos is too dark.")

    def names_learned(self) -> None:
        self.name_model = self.store.name_model()
        self.repredict()
        self.sort_timer.start()     # keywords in the XMP sidecars

    def retrain(self) -> None:
        self.taste, self.kinds = self.store.retrain()
        self.repredict()
        self.sort_timer.start()

    def update_side(self) -> None:
        t = self.taste
        pct = int(100 * max(t.star_weight_for(), t.reject_weight)) if t else 0
        self.learn_label.setText(
            f"Learned from <b>{t.n_labels}</b> of your ratings.<br><span style='color:{theme.MUTED}'>"
            f"Suggestions follow your taste for {pct}%.</span>" if t and t.n_labels else
            "Not trained yet. Correct the ratings (1–5, X) and the app learns what you like.")
        if t and t.ready:
            self.learn_label.setText(self.learn_label.text() + "<br><b style='color:" + theme.ACCENT + "'>Ready for "
                                     "hands-free</b>" + ("" if self.watching else f"<span style='color:{theme.MUTED}'>: "
                                     "set an inbox in the preferences</span>"))
        self.learn_bar.setValue(pct)
        if not self.worker and not self.sorter:
            n = len(self.unsorted())
            self.sort_btn.setText(f"Sort files ({n})" if n else "Sort files")
            self.sort_btn.setEnabled(bool(n))
        out = self.output()
        self.open_out.setEnabled(bool(out and out.is_dir() and self.settings.action != "xmp"))
        self.rename_btn.setEnabled(any(not i.failed for i in self.model.items))
        ok = [i for i in self.model.items if not i.failed]
        counts = {ALL: len(self.model.items), TODO: sum(not i.confirmed for i in ok),
                  REVIEW: sum(not i.confirmed and needs_review(i.prediction) for i in ok),
                  DARK: sum(not i.exposure and dark_ev(i.analysis, i.category) > 0 for i in ok),
                  ERRORS: len(self.model.items) - len(ok), **{r: sum(i.rating == r for i in ok) for r in FOLDERS}}
        for key, it in self.rating_items.items():
            it.setText({ALL: "All photos", REVIEW: "Needs review", DARK: "Too dark", TODO: "Not reviewed", ERRORS: "Unreadable", UNSHARP: "Unsharp"}.get(
                key) or "★" * key + "  " + FOLDERS[key])
            it.setData(CountRole, counts[key])
            it.setHidden(key == ERRORS and not counts[key])
        names = sorted({n for i in ok for n in i.all_names}, key=str.lower)
        if names != [self.who_box.itemData(i) for i in range(1, self.who_box.count())]:
            keep = self.who_box.currentData()
            self.who_box.blockSignals(True)
            self.who_box.clear()
            self.who_box.addItem("Everyone & everything", ALL)
            for n in names:
                self.who_box.addItem(n, n)
            self.who_box.setCurrentIndex(max(0, self.who_box.findData(keep)))
            self.who_box.blockSignals(False)
            self.proxy.set(who=self.who_box.currentData() or ALL)
        self.detail.set_completions(self.store.known_names(PERSON), self.store.known_names(TYPE))
        for key, it in self.kind_items.items():
            n = len(ok) if key == ALL else sum(i.category == key for i in ok)
            it.setText("All kinds" if key == ALL else LABELS[key])
            it.setData(CountRole, n)
            it.setHidden(key != ALL and not n and bool(ok))

    # ------------------------------------------------------------------ detail
    def show_detail(self, load: bool = False) -> None:
        item = self.current()
        self.detail.set_focus_points(focus_points(self.place(item)) if item and not item.failed else ())
        self.detail.show_item(item, self.refs.get(item.category, 1.0) if item else 1.0)
        if self.viewer and self.viewer.isVisible():
            self.show_full()
        if not load or item is None or item.failed:
            return
        if item.path in self.previews:
            return self.detail.set_images(*self.previews[item.path])
        self.detail.set_images(QPixmap.fromImage(item.thumb) if item.thumb else None, None, loading=True)
        self.token += 1
        self.pool.start(Preview(self.token, item.path, self.place(item), (item.analysis.focus_x, item.analysis.focus_y), self.ready))

    def place(self, item: Item) -> str:
        """Where the file is now: sorting may have moved it."""
        return item.path if Path(item.path).exists() else self.store.placements().get(item.path, item.path)

    def set_marks(self, clipping: bool, focus: bool) -> None:
        self.settings.show_clipping, self.settings.show_focus = clipping, focus
        self.store.save_settings(self.settings)
        if self.viewer:
            self.mark_viewer()

    def mark_viewer(self) -> None:
        self.viewer.clipping = self.settings.show_clipping
        self.viewer.focus = self.detail.focus_points if self.settings.show_focus else ()
        self.viewer.update()

    def preview_ready(self, token: int, path: str, preview, crop) -> None:
        pms = tuple(QPixmap.fromImage(x) if x is not None else None for x in (preview, crop))
        if len(self.previews) > 12:
            self.previews.pop(next(iter(self.previews)))
        self.previews[path] = pms
        if token == self.token:
            self.detail.set_images(*pms)

    # ------------------------------------------------------------- full screen
    def full_screen(self) -> None:
        """Show the current photo full screen (double-click, F or Enter)."""
        if self.stack.currentIndex() != 1 or not (item := self.current()) or item.failed:
            return
        if self.viewer is None:
            keys = {getattr(Qt.Key, f"Key_{n}"): (lambda n=n: self.rate(n)) for n in range(1, 6)}
            keys.update({Qt.Key.Key_X: lambda: self.rate(UNSHARP), Qt.Key.Key_0: lambda: self.rate(None),
                         Qt.Key.Key_Space: self.accept, Qt.Key.Key_Right: lambda: self.step(1),
                         Qt.Key.Key_Left: lambda: self.step(-1), Qt.Key.Key_PageUp: lambda: self.step(-1),
                         Qt.Key.Key_PageDown: lambda: self.step(1), "undo": self.undo,
                         Qt.Key.Key_O: self.detail.clipping.click, Qt.Key.Key_P: self.detail.focus.click})
            self.viewer = Viewer(keys, self.full_closed)
        self.full_key = None
        self.viewer.setScreen(self.screen())
        self.viewer.showFullScreen()
        self.viewer.activateWindow()
        self.show_full()

    def full_closed(self) -> None:
        self.full_key = self.full_pm = None
        self.activateWindow()
        self.grid.setFocus()

    def _caption(self, item: Item) -> str:
        r = item.rating
        stars = "Unsharp" if r == UNSHARP else ("★" * r + "☆" * (5 - r)) if r else "not rated"
        parts = [item.name, stars + ("" if item.confirmed or r is None else " (suggested)"),
                 LABELS.get(item.category, item.category), ", ".join(item.all_names)]
        if item.exposure:
            parts.append(f"exposure {item.exposure:+.1f} EV")
        rows = self.proxy.rowCount()
        parts.append(f"{self.grid.currentIndex().row() + 1} / {rows}")
        return "   ·   ".join(p for p in parts if p)

    def show_full(self) -> None:
        self.mark_viewer()
        item = self.current()
        if item is None or item.failed:
            return self.viewer.set(None, "", new=True)
        ev = item.exposure or (self.detail.ev.value() if self.detail.show_fix.isChecked() else 0)
        key = f"{item.path}|{ev}"
        if key == self.full_key:                   # same photo: only the caption (rating) changed
            return self.viewer.set(self.full_pm or self.viewer.pm, self._caption(item), self.full_pm is None)
        self.full_key, self.full_pm = key, None
        quick = self.previews.get(item.path, (None,))[0] or (QPixmap.fromImage(item.thumb) if item.thumb else None)
        from .widgets import brighter
        self.viewer.set(brighter(quick, ev) if quick else None, self._caption(item), loading=True, new=True)
        self.full_token += 1
        self.pool.start(FullImage(self.full_token, key, self.place(item), ev, self.full_ready))

    def full_loaded(self, token: int, key: str, img, _) -> None:
        if token != self.full_token or key != self.full_key or not self.viewer:
            return
        self.full_pm = QPixmap.fromImage(img) if img is not None else None
        item = self.current()
        self.viewer.set(self.full_pm or self.viewer.pm, self._caption(item) if item else "")

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, str(self.output() or "<folder>/Sorted"), self.store.label_count(),
                             self.readiness(), self)
        dlg.check_now.clicked.connect(lambda: self.check_updates(quiet=False))
        if not dlg.exec():
            return
        dlg.apply_to(self.settings)
        self.store.save_settings(self.settings)
        self.show_rename_button()
        if dlg.reset_requested:
            self.store.clear_labels()
            self.chosen, self.undo_stack = {}, []
            for item in self.model.items:
                item.user_rating = None
            self.taste, self.kinds = self.store.retrain()
        self.repredict()
        self.auto_sort()
        if self.hands_free_ready():
            if not (self.watching and self.folder == Path(self.settings.watch_folder)):
                self.start_hands_free()
        elif self.watching:
            self.watching = False
            self.watch_timer.stop()
            self.status.setText("Hands-free stopped")

    def readiness(self) -> str:
        t, need = self.taste, FULL_AT["stars"]
        if t and t.ready:
            return "✔ Your taste is learned: ready for hands-free."
        done = t.n_stars if t else 0
        return f"Starts once your taste is learned: {done} of {need} star ratings so far."

    # ------------------------------------------------------------------ names
    def show_rename_button(self) -> None:
        """Renaming by hand only when it does not happen automatically while sorting."""
        self.rename_btn.setVisible(not self.settings.rename)

    def originals(self, paths) -> dict[str, str]:
        """Each photo's first known file name (for {original}), also after it was renamed."""
        return {p: Path(self.store.aliases(p)[-1]).stem for p in paths}

    def well_named(self, item: Item, f: Path) -> bool:
        """Does the file already have its name from the pattern (any number)? Photos without a date: yes."""
        shot = exif.read(f)
        if shot is None:
            return True
        pre, post, optional = exif.render(self.settings.rename_pattern, shot, self.originals([item.path])[item.path])
        stem = f.stem
        if optional:
            return stem == pre or (stem.startswith(pre + "_") and stem[len(pre) + 1:].isdigit())
        return stem.startswith(pre) and stem.endswith(post) and stem[len(pre):len(stem) - len(post)].isdigit()

    def rename_files(self) -> None:
        """Rename the selected photos (or all in view) after the pattern: sorted ones in the sorted folder,
        the others where they are."""
        sel = self.selected()
        items = sel if len(sel) > 1 else [self.proxy.index(r, 0).data(ItemRole) for r in range(self.proxy.rowCount())]
        placed = self.store.placements()
        files = {}
        for i in items:
            if i.failed:
                continue
            f = Path(placed[i.path]) if i.path in placed and Path(placed[i.path]).exists() else Path(i.path)
            if f.exists() and not self.well_named(i, f):
                files[i.path] = f
        if not files:
            return self.status.setText("These photos already have their names (or no date in their EXIF).")
        first = next(iter(files.values()))
        if QMessageBox.question(
                self, "Rename files",
                f"Rename {len(files)} photo{'s' * (len(files) > 1)} after when they were taken?\n\n"
                f"For example: {first.name}  →  {exif.example(self.settings.rename_pattern, first.suffix)}\n\n"
                "Sorted photos are renamed in the sorted folder, the others where they are, together with their "
                "XMP sidecars and JPEG partners. The format is in the preferences.") != QMessageBox.StandardButton.Yes:
            return
        done, errors = rename(files, self.settings.rename_pattern, self.originals(files),
                              record=lambda p, d: self.store.save_placements({p: d}))
        self.status.setText(f"{len(done)} photos renamed" + (f", {len(errors)} failed: {errors[0]}" if errors else ""))
        if any(Path(k) == f for k, f in files.items() if k in done) and self.folder:   # originals renamed: reload
            self.open_folder(self.folder)

    # ------------------------------------------------------------------ updates
    def _job(self, fn, done, progress=None) -> None:
        job = Job(fn, self)
        self.jobs.append(job)
        job.done.connect(lambda r: (self.jobs.remove(job), done(r)))
        if progress:
            job.progress.connect(progress)
        job.start()

    def check_updates(self, quiet: bool = True) -> None:
        def found(rel):
            if isinstance(rel, updater.Release):
                self.release = rel
                self.update_btn.setText(f"Update to {rel.version}")
                self.update_btn.show()
                self.status.setText(f"RAW Sorter {rel.version} is available.")
                if not quiet:
                    self.update_now()
            elif not quiet:
                QMessageBox.information(self, "Updates", f"You have the latest version (v{__version__}), "
                                        "or GitHub could not be reached.")
        self._job(lambda _: updater.check(__version__), found)

    def update_now(self) -> None:
        rel = self.release
        if rel is None:
            return
        notes = rel.notes.strip()[:1200]
        if not updater.installed() or not rel.url:
            if QMessageBox.question(self, "Update", f"RAW Sorter {rel.version} is available.\n\n{notes}\n\n"
                                    "Open the download page?") == QMessageBox.StandardButton.Yes:
                QDesktopServices.openUrl(QUrl(rel.page))
            return
        if QMessageBox.question(self, "Update", f"Install RAW Sorter {rel.version} now? It downloads from GitHub, "
                                f"installs and restarts; your ratings and settings stay.\n\n{notes}"
                                ) != QMessageBox.StandardButton.Yes:
            return
        self.update_btn.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.status.setText(f"Downloading {rel.version}…")

        def progress(done, total):
            if total:
                self.progress.setRange(0, total)
                self.progress.setValue(done)

        def downloaded(setup):
            self.progress.hide()
            self.update_btn.setEnabled(True)
            if isinstance(setup, Exception):
                QMessageBox.warning(self, "Update", f"Download failed: {setup}")
                return
            try:
                updater.install(setup)
            except OSError as e:
                QMessageBox.warning(self, "Update", f"Could not start the installer: {e}")
                return
            self.close()
            QApplication.quit()
        self._job(lambda p: updater.download(rel.url, p), downloaded, progress)

    def closeEvent(self, e):
        if self.viewer:
            self.viewer.close()
        self.stop()
        for key, value in (("geometry", self.saveGeometry()), ("recursive", self.recursive.isChecked()),
                           ("jpeg", self.jpeg.isChecked()), ("thumb", self.size.value()),
                           ("advance", self.advance.isChecked())):
            self.qs.setValue(key, value)
        self.pool.waitForDone(3000)
        for job in list(self.jobs):
            job.wait(5000)
        super().closeEvent(e)


def run(argv: list[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName(APP)
    app.setOrganizationName("RAWSorter")
    theme.apply_theme(app)
    win = MainWindow()
    win.trouble.connect(win.status.setText)
    safe.watch(win.store.folder, win.trouble.emit)
    win.show()
    if win.hands_free_ready():
        win.start_hands_free()
    if win.settings.check_updates:
        QTimer.singleShot(1500, win.check_updates)
    return app.exec()
