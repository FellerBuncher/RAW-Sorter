"""Widgets: thumbnail cards, star control, detail panel, settings dialog."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, QStringListModel, Qt, QTimer, Signal
import numpy as np
from PIL import Image
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSpinBox, QStyle, QStyledItemDelegate, QTabWidget, QVBoxLayout, QWidget,
)

from .. import __version__, exif
from ..classify import CATEGORIES, LABELS
from ..names import PERSON, TYPE, split
from ..scoring import (UNSHARP, Settings, brighten, composition, dark_ev, effective_sharpness, exposure, profile,
                       subject_size)
from ..store import data_dir
from . import theme

ItemRole = Qt.ItemDataRole.UserRole + 1
CountRole = Qt.ItemDataRole.UserRole + 2


def label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    w.setIndent(0)
    return w


def qimage(img: Image.Image) -> QImage:
    img = img.convert("RGB")
    return QImage(img.tobytes(), img.width, img.height, 3 * img.width, QImage.Format.Format_RGB888).copy()


def pixels(pm: QPixmap) -> np.ndarray:
    img = pm.toImage().convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    return np.frombuffer(img.constBits(), np.uint8, img.sizeInBytes()).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3).copy()


def picture(rgb: np.ndarray) -> QPixmap:
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())


def clipped(pm: QPixmap | None) -> QPixmap | None:
    """The picture with red where it is burnt out and blue where the shadows are solid black."""
    if pm is None or pm.isNull():
        return pm
    import cv2                  # fast enough for a full-size photo
    rgb = pixels(pm)
    burnt, black = cv2.bitwise_not(cv2.inRange(rgb, (0, 0, 0), (253, 253, 253))), cv2.inRange(rgb, (0, 0, 0), (1, 1, 1))
    cv2.copyTo(np.full_like(rgb, (255, 30, 40)), burnt, rgb)
    cv2.copyTo(np.full_like(rgb, (30, 90, 255)), black, rgb)
    return picture(rgb)


def draw_focus(p: QPainter, r: QRectF, points) -> None:
    """Boxes around the focus points of the photo shown in ``r``."""
    p.setBrush(Qt.BrushStyle.NoBrush)
    for x, y, w, h in points:
        box = QRectF(r.x() + (x - w / 2) * r.width(), r.y() + (y - h / 2) * r.height(), w * r.width(), h * r.height())
        for colour, width in (("#000000", 3.5), ("#ff3b30", 1.8)):      # visible on any picture
            p.setPen(QPen(QColor(colour), width))
            p.drawRect(box)


def brighter(pm: QPixmap | None, ev: float) -> QPixmap | None:
    """The picture ``ev`` stops brighter (preview of an exposure correction)."""
    if pm is None or pm.isNull() or not ev:
        return pm
    return picture(np.ascontiguousarray(brighten(pixels(pm), ev)))


def draw_stars(p: QPainter, rect: QRectF, filled: int, solid: bool, size: float) -> None:
    for i in range(5):
        path = theme.star_path(QPointF(rect.left() + i * size * 1.25 + size / 2, rect.center().y()), size / 2)
        if i < filled:
            c = QColor(theme.ACCENT if solid else theme.ACCENT_DARK)
            c.setAlpha(255 if solid else 150)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
        else:
            p.setPen(QPen(QColor(theme.BORDER), 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)


def draw_tag(p: QPainter, rect: QRectF, text: str, fg: str, bg, size: float = 7.5, outline: bool = False) -> None:
    f = QFont(p.font())
    f.setPointSizeF(size)
    f.setBold(True)
    p.setFont(f)
    p.setPen(QPen(QColor(fg), 1.2) if outline else Qt.PenStyle.NoPen)
    p.setBrush(QColor(bg) if bg is not None else Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(rect, 4, 4)
    p.setPen(QColor(fg))
    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


class StarRating(QWidget):
    rated = Signal(int)

    def __init__(self, size: int = 28):
        super().__init__()
        self.size_, self.value, self.solid, self.hover = size, 0, False, 0
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(int(size * 6) + 2, size + 4)
        self.setToolTip("Click or press 1-5")

    def set_value(self, value: int, solid: bool) -> None:
        self.value, self.solid = value, solid
        self.update()

    def _at(self, x: float) -> int:
        return max(1, min(5, int(x // (self.size_ * 1.25)) + 1))

    def mouseMoveEvent(self, e):
        self.hover = self._at(e.position().x())
        self.update()

    def leaveEvent(self, e):
        self.hover = 0
        self.update()

    def mousePressEvent(self, e):
        self.rated.emit(self._at(e.position().x()))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        draw_stars(p, QRectF(1, 0, self.width(), self.height()), self.hover or self.value,
                   self.solid or bool(self.hover), self.size_)


class PhotoDelegate(QStyledItemDelegate):
    """Thumbnail card: image, kind, file name, stars or UNSHARP, check mark when you rated it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.width, self.cache = 200, {}

    def set_width(self, w: int) -> None:
        self.width, self.cache = w, {}

    def sizeHint(self, option, index) -> QSize:
        return QSize(self.width + 16, int(self.width * 2 / 3) + 58)

    def paint(self, p: QPainter, option, index) -> None:
        item = index.data(ItemRole)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(option.rect).adjusted(4, 4, -4, -4)
        sel = bool(option.state & QStyle.StateFlag.State_Selected)
        p.setPen(QPen(QColor(theme.ACCENT), 2) if sel else Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.CARD_HOVER if sel else theme.CARD if option.state & QStyle.StateFlag.State_MouseOver else theme.PANEL))
        p.drawRoundedRect(r, 5, 5)
        img = QRectF(r.left() + 6, r.top() + 6, r.width() - 12, r.width() * 2 / 3 - 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.BG))
        p.drawRoundedRect(img, 3, 3)
        if item.thumb is not None:
            key = (item.path, int(img.width()), item.exposure or 0)
            if key not in self.cache:
                self.cache[key] = brighter(QPixmap.fromImage(item.thumb), item.exposure or 0).scaled(
                    img.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            pm = self.cache[key]
            p.setOpacity(0.55 if item.rating == UNSHARP else 1)
            p.drawPixmap(QPointF(img.center().x() - pm.width() / 2, img.center().y() - pm.height() / 2), pm)
            p.setOpacity(1)
        elif item.failed:
            p.setPen(QColor(theme.REJECT))
            p.drawText(img, Qt.AlignmentFlag.AlignCenter, "Cannot read file")
        if item.prediction:
            text = LABELS[item.category].split(" &")[0].upper()
            tw = QFontMetrics(QFont(p.font())).horizontalAdvance(text) * 0.85 + 12
            draw_tag(p, QRectF(img.left() + 6, img.top() + 6, tw, 15), text,
                     theme.ACCENT if item.prediction.category_source == "you" else "#d7dbe0", QColor(0, 0, 0, 150), 6.8)
        if item.confirmed:
            b = QRectF(img.right() - 22, img.top() + 6, 16, 16)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.OK))
            p.drawEllipse(b)
            p.setPen(QPen(QColor("white"), 2))
            p.drawPolyline([QPointF(b.left() + 4, b.center().y()), QPointF(b.left() + 7, b.bottom() - 4),
                            QPointF(b.right() - 3.5, b.top() + 4.5)])
        f = QFont(p.font())
        f.setPointSizeF(8.5)
        f.setBold(False)
        p.setFont(f)
        p.setPen(QColor(theme.MUTED))
        name = QRectF(r.left() + 8, img.bottom() + 6, r.width() - 16, 16)
        who = ", ".join(item.all_names)
        if who:     # the names matter more than the file name
            p.setPen(QColor(theme.TEXT if item.names else "#c9cdd2"))
        p.drawText(name, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   QFontMetrics(f).elidedText(who or item.name, Qt.TextElideMode.ElideRight if who else
                                              Qt.TextElideMode.ElideMiddle, int(name.width())))
        row = QRectF(r.left() + 8, name.bottom() + 3, r.width() - 16, 16)
        if item.rating == UNSHARP:
            draw_tag(p, QRectF(row.left(), row.top(), 70, 16), "UNSHARP", "white" if item.confirmed else theme.REJECT,
                     theme.REJECT if item.confirmed else None, outline=True)
        elif item.rating:
            draw_stars(p, row, item.rating, item.confirmed, 13)
        p.restore()


class CountDelegate(QStyledItemDelegate):
    """Filter list row with the count right-aligned."""

    def paint(self, p, option, index) -> None:
        super().paint(p, option, index)
        p.save()
        p.setPen(QColor(theme.ACCENT if option.state & QStyle.StateFlag.State_Selected else theme.MUTED))
        p.drawText(option.rect.adjusted(0, 0, -18, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                   str(index.data(CountRole) or 0))
        p.restore()


class ImageLabel(QLabel):
    """Keeps its picture scaled to fit."""

    def __init__(self, min_h: int):
        super().__init__()
        self.pm, self.focus = None, ()
        self.setMinimumHeight(min_h)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background: {theme.BG}; border-radius: 5px; color: {theme.MUTED};")

    def set(self, pm: QPixmap | None, text: str = "") -> None:
        self.pm = pm
        self.setText(text if pm is None else "")
        self.update()

    def paintEvent(self, e) -> None:
        """Painted, not set as the label's pixmap: that asks for a new layout at every resize, without end."""
        super().paintEvent(e)
        if self.pm is None or self.pm.isNull():
            return
        ratio = self.devicePixelRatioF()
        shown = self.pm.scaled(self.size() * ratio, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        shown.setDevicePixelRatio(ratio)
        size = shown.deviceIndependentSize()
        place = QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2, size.width(), size.height())
        p = QPainter(self)
        p.drawPixmap(place.topLeft(), shown)
        if self.focus:
            draw_focus(p, place, self.focus)
        p.end()


class DetailPanel(QWidget):
    """Preview, 100% focus check, kind, rating controls and the analysis."""

    rate = Signal(object)       # 0..5, or None to clear
    accept = Signal()
    kind_changed = Signal(str)
    names_changed = Signal(str, list)   # PERSON | TYPE, names
    exposure_set = Signal(object)       # stops, "auto" (each its own suggestion) or None (take back)
    marks_changed = Signal(bool, bool)  # show overexposure, show focus points

    def __init__(self):
        super().__init__()
        self.setObjectName("DetailPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)       # otherwise the style sheet's colour is not painted
        self.setMinimumWidth(360)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 12, 0, 12)
        self.preview, self.crop = ImageLabel(200), ImageLabel(140)
        self.clipping, self.focus = QCheckBox("Overexposure"), QCheckBox("Focus points")
        self.clipping.setToolTip("Red: burnt out, blue: solid black, in the camera's own picture (O). "
                                 "The RAW file often still holds a little more.")
        for check in (self.clipping, self.focus):
            check.toggled.connect(lambda _: self._render())
            check.toggled.connect(lambda _: self.marks_changed.emit(self.clipping.isChecked(), self.focus.isChecked()))
        self.focus_points = ()
        self.title, self.subtitle = label("No photo selected", "Heading"), label("", "Muted")
        self.kind, self.kind_info = QComboBox(), label("", "Scene")
        for c in CATEGORIES:
            self.kind.addItem(LABELS[c], c)
        self.kind.setToolTip("Wrong? Pick the right kind: the app learns from it")
        self.kind.activated.connect(lambda i: self.kind_changed.emit(self.kind.itemData(i)))
        self.edits, self.shown, self.sugg, self.models = {}, {PERSON: [], TYPE: []}, {PERSON: [], TYPE: []}, {}
        for type_, tip in ((PERSON, "Who is in it? Names, comma separated. It learns their faces."),
                           (TYPE, "What is it? e.g. F-4 Phantom, Eurofighter, Merlin. It learns the look.")):
            e = QLineEdit()
            e.setClearButtonEnabled(True)
            e.setToolTip(tip + " Enter saves (for all selected photos); Enter on an empty field accepts the suggestion.")
            self.models[type_] = QStringListModel()
            comp = QCompleter(self.models[type_], e)
            comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            comp.setFilterMode(Qt.MatchFlag.MatchContains)
            e.setCompleter(comp)
            e.returnPressed.connect(lambda t=type_: self._names_done(t, True))
            e.editingFinished.connect(lambda t=type_: self._names_done(t, False))
            self.edits[type_] = e
        self.count, self.base = 1, (None, None)
        self.exp_info = label("", "Muted", wrap=True)
        self.ev = QDoubleSpinBox()
        self.ev.setRange(-2, 4)
        self.ev.setSingleStep(0.1)
        self.ev.setDecimals(1)
        self.ev.setSuffix(" EV")
        self.ev.setToolTip("Exposure correction in stops")
        self.show_fix = QCheckBox("Show corrected")
        self.show_fix.setToolTip("See the photo with this correction (before you apply it)")
        self.fix_btn, self.unfix_btn = QPushButton("Correct"), QPushButton("Undo")
        self.fix_btn.setToolTip("Keep this correction. Your RAW file is not changed: the correction goes into "
                                "its XMP sidecar when you sort, and Lightroom / Camera Raw apply it.")
        self.ev.valueChanged.connect(lambda _: self.show_fix.isChecked() and self._render())
        self.show_fix.toggled.connect(lambda _: self._render())
        self.fix_btn.clicked.connect(lambda: self.exposure_set.emit("auto" if self.count > 1 else self.ev.value()))
        self.unfix_btn.clicked.connect(lambda: self.exposure_set.emit(None))
        self.stars = StarRating()
        self.stars.rated.connect(self.rate.emit)
        self.reject = QPushButton("Unsharp")
        self.reject.setObjectName("Reject")
        self.reject.setCheckable(True)
        self.reject.setToolTip("Mark as unsharp / reject (X)")
        self.reject.clicked.connect(lambda: self.rate.emit(UNSHARP))
        self.suggestion = label("", "Muted", wrap=True)
        self.accept_btn, self.clear_btn = QPushButton("✦  Accept suggestion"), QPushButton("Clear")
        self.accept_btn.setObjectName("Ai")
        self.accept_btn.setToolTip("Agree with the suggestion; it is learned too (Space)")
        self.accept_btn.clicked.connect(self.accept.emit)
        self.clear_btn.clicked.connect(lambda: self.rate.emit(None))
        self.bars = {}
        for key in ("Sharpness", "Exposure", "Subject size", "Composition"):
            bar = QProgressBar()
            bar.setFixedHeight(6)
            self.bars[key] = (label(key, "Muted"), bar, label(""))
        self.notes = label("", "Muted", wrap=True)

        box = lay

        def put(what, stretch: int = 0) -> None:
            """Section titles have a line over the full width; the rest keeps its distance from the edge."""
            row = QHBoxLayout()
            if what.isWidgetType() and what.objectName() == "Section":
                return box.addWidget(what)
            row.setContentsMargins(12, 0, 12, 0)
            row.addWidget(what) if what.isWidgetType() else row.addLayout(what)
            box.addLayout(row, stretch)

        self.who_section = label("Who / what", "Section")
        names = []
        for type_, text in ((PERSON, "People"), (TYPE, "Type")):
            name = label(text, "Muted")
            name.setFixedWidth(50)
            names.append(self._row(name, self.edits[type_], stretch_mid=True))
        put(self.preview, 2)
        for part in (self._row(self.clipping, self.focus, None), self.title, self.subtitle):
            put(part)
        panels, scroll = QWidget(objectName="Panels"), QScrollArea()     # the photo stays, the rest scrolls on a small screen
        scroll.setWidget(panels)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)     # coming and going, it would rewrap the texts
        lay.addWidget(scroll, 7)
        box = QVBoxLayout(panels)
        box.setContentsMargins(0, 0, 0, 0)
        put(label("Focus check at 100%", "Section"))
        put(self.crop, 2)
        for part in (label("Kind of photo", "Section"), self._row(self.kind, self.kind_info, stretch_first=True), self.who_section, *names,
                     label("Your rating", "Section"), self._row(self.stars, None, self.reject), self.suggestion,
                     self._row(self.accept_btn, self.clear_btn, stretch_first=True), label("Exposure", "Section"), self.exp_info,
                     self._row(self.ev, self.show_fix, None, self.fix_btn, self.unfix_btn), label("Analysis", "Section")):
            put(part)
        for name, bar, value in self.bars.values():
            name.setFixedWidth(92)
            value.setFixedWidth(40)
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            put(self._row(name, bar, value, stretch_mid=True))
        put(self.notes)
        self.show_item(None, 1.0)

    @staticmethod
    def _row(*widgets, stretch_first=False, stretch_mid=False) -> QHBoxLayout:
        row = QHBoxLayout()
        for i, w in enumerate(widgets):
            if w is None:
                row.addStretch(1)
            else:
                row.addWidget(w, 1 if (stretch_first and i == 0) or (stretch_mid and i == 1) else 0)
        return row

    def set_count(self, n: int) -> None:
        self.count = max(1, n)
        self.fix_btn.setText(f"Correct {n} photos" if n > 1 else "Correct")
        self.fix_btn.setToolTip(self.fix_btn.toolTip() if n <= 1 else
                                "Give every selected dark photo its own suggested correction")
        self.who_section.setText(f"Who / what  ·  {n} photos selected" if n > 1 else "Who / what")

    def set_completions(self, people: list[str], types: list[str]) -> None:
        for type_, names in ((PERSON, people), (TYPE, types)):
            if self.models[type_].stringList() != names:
                self.models[type_].setStringList(names)

    def _names_done(self, type_: str, enter: bool) -> None:
        e = self.edits[type_]
        if not e.isEnabled():
            return
        names = split(e.text())
        if not names and enter and self.sugg[type_]:
            names = self.sugg[type_]
        if names != self.shown[type_] or (enter and names):
            self.shown[type_] = names
            self.names_changed.emit(type_, names)

    def _show_names(self, item) -> None:
        for type_, e in self.edits.items():
            mine = item.names.get(type_, []) if item else []
            self.shown[type_], self.sugg[type_] = mine, (item.suggested.get(type_, []) if item else [])
            e.setText(", ".join(mine))
            hint = {PERSON: "Who is in it?", TYPE: "e.g. F-4 Phantom, Eurofighter, Merlin"}[type_]
            e.setPlaceholderText(f"Recognised: {', '.join(self.sugg[type_])} · Enter to confirm"
                                 if self.sugg[type_] and not mine else hint)

    def show_item(self, item, ref: float) -> None:
        ok = item is not None and not item.failed
        for w in (self.stars, self.reject, self.accept_btn, self.clear_btn, self.kind, *self.edits.values(),
                  self.ev, self.show_fix, self.fix_btn, self.unfix_btn):
            w.setEnabled(ok)
        if not any(e.hasFocus() for e in self.edits.values()):
            self._show_names(item if ok else None)
        self.title.setText(item.name if item else "No photo selected")
        if not ok:
            self.subtitle.setText(item.analysis.error if item else "Select a photo, then press 1-5 or X.")
            for t in (self.suggestion, self.kind_info, self.notes, self.exp_info):
                t.setText("")
            self.stars.set_value(0, False)
            for _, bar, value in self.bars.values():
                bar.setValue(0)
                value.setText("")
            if not item:
                self.set_images(None, None)
            return
        a, p, cat = item.analysis, item.prediction, item.category
        self.subtitle.setText(f"{a.width} × {a.height}")
        self.subtitle.setToolTip(item.path)
        self.stars.set_value(item.rating if item.rating else 0, item.confirmed)
        self.reject.setChecked(item.rating == UNSHARP)
        self.kind.setCurrentIndex(self.kind.findData(cat))
        faces = f" · {a.n_faces} face{'s' * (a.n_faces != 1)}" if a.n_faces else ""
        self.kind_info.setText("set by you" if p.category_source == "you" else f"{p.category_confidence:.0%} sure{faces}")
        what = "Unsharp" if p.rating == UNSHARP else f"{p.rating} star{'s' * (p.rating > 1)}"
        how = {"rules": "built-in rules", "learned": "your taste", "rules+learned": "rules + your taste"}[p.source]
        self.suggestion.setText(f"Suggested: <b>{what}</b> (from {how}). "
                                + ("You rated this photo." if item.confirmed else "Not reviewed yet."))
        self.accept_btn.setEnabled(not item.confirmed)
        sharp = effective_sharpness(a, cat)
        comp, notes = composition(a, cat)
        self.bars["Sharpness"][0].setText({"face": "Eyes sharp", "global": "Overall sharp"}.get(profile(cat).sharp, "Sharpness"))
        for key, frac, text in (("Sharpness", sharp / ref, f"{sharp:.1f}"), ("Exposure", exposure(a, cat), None),
                                ("Subject size", subject_size(a), f"{a.subject_fraction:.0%}"),
                                ("Composition", comp, None)):
            self.bars[key][1].setValue(int(max(0, min(1, frac)) * 100))
            self.bars[key][2].setText(text or f"{frac:.0%}")
        self.notes.setText(" · ".join(n[0].upper() + n[1:] for n in notes))
        self._show_exposure(item)

    def _show_exposure(self, item) -> None:
        a, cat, cur = item.analysis, item.category, item.exposure
        sugg = dark_ev(a, cat)
        if cur:
            text = (f"<b>Corrected {cur:+.1f} EV.</b> Goes into the XMP sidecar when you sort; Lightroom and "
                    "Camera Raw apply it to the RAW file (which itself is not changed).")
        elif sugg:
            text = f"<b style='color:{theme.ACCENT}'>Too dark</b>: about {sugg:+.1f} EV would fix it. Tick " \
                   "<i>Show corrected</i> to see it, then <b>Correct</b>."
        elif profile(cat).dark_ok and a.brightness < 70:
            text = "Dark on purpose (night / stage): left as it is."
        else:
            text = "Exposure looks fine."
        self.exp_info.setText(text)
        self.ev.blockSignals(True)
        self.ev.setValue(cur if cur else sugg)
        self.ev.blockSignals(False)
        self.show_fix.blockSignals(True)
        self.show_fix.setChecked(bool(cur))
        self.show_fix.blockSignals(False)
        self.unfix_btn.setEnabled(bool(cur))
        self._render()

    def set_images(self, preview, crop, loading: bool = False) -> None:
        self.base, self.loading = (preview, crop), loading
        self._render()

    def _render(self) -> None:
        ev = self.ev.value() if self.show_fix.isChecked() else 0
        text = "Loading…" if getattr(self, "loading", False) else ""
        mark = clipped if self.clipping.isChecked() else lambda pm: pm
        self.preview.focus = self.focus_points if self.focus.isChecked() else ()
        self.preview.set(mark(brighter(self.base[0], ev)), text)
        self.crop.set(mark(brighter(self.base[1], ev)), text)

    def set_focus_points(self, points) -> None:
        self.focus_points = points
        self.focus.setText("Focus points" if points else "Focus points: none")
        self.focus.setToolTip("Where the camera focused (P)" if points else
                              "This photo does not say where the camera focused. Canon RAW files do, and Nikon "
                              "files from mirrorless cameras or live view")


class SettingsDialog(QDialog):
    """The preferences, in tabs like those of RAW Developer."""

    def __init__(self, s: Settings, default_output: str, label_count: int, readiness: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(620)
        self.reset_requested = False
        tabs = QTabWidget()

        def page(title: str) -> QWidget:
            tabs.addTab(widget := QWidget(), title)
            return widget


        box = QVBoxLayout(page("General"))
        self.updates = QCheckBox("Check for a new version at start")
        self.updates.setChecked(s.check_updates)
        self.check_now = QPushButton("Check for updates now")
        for w in (self.updates, label("New versions come from GitHub. The app asks before it installs one.", "Muted", wrap=True), self.check_now,
                  label("The accent colour and background follow the ones you choose in RAW Developer.", "Muted", wrap=True),
                  label(f"RAW Sorter {__version__} · your ratings are kept in {data_dir()}", "Muted", wrap=True)):
            box.addWidget(w)
        box.addStretch()

        form = QFormLayout(page("Sorting"))
        self.auto = QCheckBox("Move/copy files automatically (off: only suggest, you press Sort files)")
        self.auto.setChecked(s.auto_move)
        form.addRow(self.auto)
        self.action = QComboBox()
        for text, key in (("Copy (originals stay untouched)", "copy"), ("Move", "move"),
                          ("Only write ratings to XMP, move nothing", "xmp")):
            self.action.addItem(text, key)
        self.action.setCurrentIndex(self.action.findData(s.action))
        form.addRow("Files", self.action)
        self.output = QLineEdit(s.output)
        self.output.setPlaceholderText(default_output)
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: (f := QFileDialog.getExistingDirectory(self, "Destination")) and self.output.setText(f))
        row = QHBoxLayout()
        row.addWidget(self.output, 1)
        row.addWidget(browse)
        form.addRow("Destination", row)
        self.group = QCheckBox("Folder per kind of photo (Airshow / Portrait / … → star folders)")
        self.group.setChecked(s.group_by_category)
        self.xmp = QCheckBox("Write ratings to XMP sidecars (Lightroom, Bridge, Capture One…)")
        self.xmp.setChecked(s.write_xmp)
        form.addRow(self.group)
        form.addRow(self.xmp)

        form = QFormLayout(page("File names"))
        self.rename = QCheckBox("Rename automatically when sorting")
        self.rename.setToolTip("Off: nothing is renamed until you press Rename files in the main window")
        self.rename.setChecked(s.rename)
        form.addRow(self.rename)
        self.pattern = QComboBox()
        self.pattern.setEditable(True)
        self.pattern.addItems(exif.PRESETS)
        self.pattern.setEditText(s.rename_pattern)
        self.pattern.setToolTip("Pick one, or type your own and use the buttons below to add parts")
        form.addRow("Name", self.pattern)
        chips = QWidget()
        grid = QGridLayout(chips)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        for n, (token, (text, means)) in enumerate(exif.TOKENS.items()):
            b = QPushButton(text)
            b.setToolTip(f"{token}: {means}")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, t=token: self._insert(t))
            grid.addWidget(b, n // 6, n % 6)
        form.addRow("Add", chips)
        self.example = label("", "Muted", wrap=True)
        form.addRow("Example", self.example)
        self.pattern.editTextChanged.connect(self._example)
        self._example()

        form = QFormLayout(page("Rating"))
        self.mode = QComboBox()
        for text, key in (("Automatic: spread per folder until it knows your taste", "auto"),
                          ("Always spread over 1-5 stars per folder", "relative"),
                          ("Absolute: same standard for every folder", "absolute")):
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex(self.mode.findData(s.mode))
        form.addRow("Mode", self.mode)
        dist = QHBoxLayout()
        self.dist = []
        for stars, pct in zip((5, 4, 3, 2, 1), s.distribution):
            sb = QSpinBox()
            sb.setRange(0, 100)
            sb.setSuffix("%")
            sb.setValue(int(pct))
            dist.addWidget(QLabel(f"{stars}★"))
            dist.addWidget(sb)
            self.dist.append(sb)
        form.addRow("Spread", dist)
        self.blur, self.rel = QDoubleSpinBox(), QDoubleSpinBox()
        self.blur.setRange(0, 100)
        self.blur.setValue(s.blur_threshold)
        self.blur.setToolTip("Always unsharp below this sharpness")
        self.rel.setRange(0, 1)
        self.rel.setSingleStep(0.05)
        self.rel.setValue(s.relative_blur)
        self.rel.setToolTip("Unsharp below this fraction of the sharpest shots of the same kind")
        form.addRow("Minimum sharpness", self.blur)
        form.addRow("Relative to best shots", self.rel)

        box = QVBoxLayout(page("Your taste"))
        box.addWidget(label(f"Learned from {label_count} of your ratings, stored only on this PC.", wrap=True))
        reset = QPushButton("Forget what it learned…")
        reset.clicked.connect(self._reset)
        box.addWidget(reset)
        box.addStretch()

        form = QFormLayout(page("Hands-free"))
        self.hands_free = QCheckBox("Run hands-free: rate new photos in the inbox as they arrive, I only review")
        self.hands_free.setChecked(s.hands_free)
        form.addRow(self.hands_free)
        self.watch = QLineEdit(s.watch_folder)
        self.watch.setPlaceholderText("e.g. the folder your card reader imports to")
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: (f := QFileDialog.getExistingDirectory(self, "Inbox folder")) and self.watch.setText(f))
        row = QHBoxLayout()
        row.addWidget(self.watch, 1)
        row.addWidget(browse)
        form.addRow("Inbox", row)
        form.addRow("", label(readiness))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        for i in range(tabs.count()):
            tabs.widget(i).layout().setContentsMargins(16, 16, 16, 16)
            tabs.widget(i).layout().setSpacing(10)
        box = QVBoxLayout(self)
        box.addWidget(tabs)
        box.addWidget(buttons)

    def _reset(self) -> None:
        self.reset_requested = QMessageBox.question(
            self, "Forget ratings", "Delete everything learned from your ratings? This cannot be undone."
        ) == QMessageBox.StandardButton.Yes

    def _accept(self) -> None:
        if self.action.currentData() == "move" and self.auto.isChecked() and QMessageBox.question(
                self, "Move photos", "Photos will be moved out of the folders you open into the destination, "
                "automatically. Continue?") != QMessageBox.StandardButton.Yes:
            return
        self.accept()

    def _insert(self, token: str) -> None:
        """Add a part where the cursor is, with a separator when needed."""
        edit = self.pattern.lineEdit()
        text, pos = edit.text(), edit.cursorPosition()
        sep = "_" if pos and text[pos - 1] not in "_- ." else ""
        edit.setText(text[:pos] + sep + token + text[pos:])
        edit.setCursorPosition(pos + len(sep + token))
        edit.setFocus()

    def _example(self, *_) -> None:
        text = self.pattern.currentText()
        note = "" if "{nr}" in text else "<br>No Nr: _01, _02 … is added only when two photos would get the same name."
        self.example.setText(f"<b style='color:{theme.TEXT}'>{exif.example(text)}</b>{note}")

    def apply_to(self, s: Settings) -> None:
        s.auto_move, s.action, s.output = self.auto.isChecked(), self.action.currentData(), self.output.text().strip()
        s.group_by_category, s.write_xmp, s.mode = self.group.isChecked(), self.xmp.isChecked(), self.mode.currentData()
        s.rename, s.rename_pattern = self.rename.isChecked(), self.pattern.currentText().strip() or exif.DEFAULT
        s.distribution, s.blur_threshold, s.relative_blur = [b.value() for b in self.dist], self.blur.value(), self.rel.value()
        s.check_updates, s.hands_free, s.watch_folder = (self.updates.isChecked(), self.hands_free.isChecked(),
                                                         self.watch.text().strip())


class Viewer(QWidget):
    """One photo full screen. Mouse wheel: zoom in / out around the pointer; drag: move around;
    click: 100% / whole photo. Double-click or Esc: back. The keys are those of the main window."""

    HINT = "Wheel: zoom  ·  drag: move  ·  click / Z: 100%  ·  ← →: browse  ·  1–5 X 0 Space: rate  ·  O: overexposure  ·  P: focus  ·  Esc: back"
    BAR, MAX = 38, 4.0          # caption bar height; most zoom (400%)

    def __init__(self, keys: dict, on_close):
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle("RAW Sorter")
        self.setStyleSheet("background: #000;")
        self.keys, self.on_close = keys, on_close
        self.pm: QPixmap | None = None
        self.caption, self.loading = "", False
        self.clipping, self.focus = False, ()   # mark burnt out parts; focus points to show
        self._marked: tuple[int, QPixmap] | None = None
        self.s: float | None = None             # screen px per image px; None = whole photo
        self.off = QPointF(0, 0)                # top-left of the photo when zoomed
        self.press: QPointF | None = None
        self.dragged = False
        self.click = QTimer(self, singleShot=True, timeout=self._toggle)
        self.click.setInterval(QApplication.doubleClickInterval())
        self.setMouseTracking(True)

    zoom = property(lambda self: self.s is not None)

    def set(self, pm: QPixmap | None, caption: str, loading: bool = False, new: bool = False) -> None:
        if new:
            self.s = None
        elif self.s is not None and self.pm and pm and pm.width() != self.pm.width():
            self.s *= self.pm.width() / pm.width()      # full size replaced the preview: keep the view
        self.pm, self.caption, self.loading = pm, caption, loading
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom else Qt.CursorShape.ArrowCursor)
        self.update()

    def _fit(self) -> float:
        return min(self.width() / self.pm.width(), (self.height() - self.BAR) / self.pm.height())

    def _rect(self) -> QRectF:
        s = self.s or self._fit()
        w, h, W, H = self.pm.width() * s, self.pm.height() * s, self.width(), self.height()
        if self.s is None:
            return QRectF((W - w) / 2, (H - self.BAR - h) / 2, w, h)
        x = min(0, max(W - w, self.off.x())) if w > W else (W - w) / 2
        y = min(0, max(H - h, self.off.y())) if h > H else (H - h) / 2
        return QRectF(x, y, w, h)

    def zoom_at(self, pos: QPointF, s: float) -> None:
        """Zoom to ``s`` keeping the spot under ``pos`` where it is."""
        if not self.pm or self.pm.isNull():
            return
        r, fit = self._rect(), self._fit()
        u = QPointF((pos.x() - r.x()) / r.width(), (pos.y() - r.y()) / r.height())
        s = min(max(s, fit), self.MAX / self.devicePixelRatioF())
        if s <= fit * 1.001:
            self.s = None
        else:
            self.s = s
            self.off = QPointF(pos.x() - u.x() * self.pm.width() * s, pos.y() - u.y() * self.pm.height() * s)
            self.off = self._rect().topLeft()       # clamped to the screen
        self.set(self.pm, self.caption, self.loading)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#000"))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.pm and not self.pm.isNull():
            p.drawPixmap(self._rect(), self._shown(), QRectF(self.pm.rect()))
            draw_focus(p, self._rect(), self.focus)
        bar = QRectF(0, self.height() - 38, self.width(), 38)
        p.fillRect(bar, QColor(0, 0, 0, 170))
        p.setPen(QColor(theme.TEXT))
        p.drawText(bar.adjusted(16, 0, -16, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self.caption + ("   · loading full size…" if self.loading else ""))
        p.setPen(QColor(theme.MUTED))
        p.drawText(bar.adjusted(16, 0, -16, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, self.HINT)

    def _shown(self) -> QPixmap:
        if not self.clipping:
            self._marked = None
            return self.pm
        if self._marked is None or self._marked[0] != self.pm.cacheKey():
            self._marked = self.pm.cacheKey(), clipped(self.pm)
        return self._marked[1]

    def _toggle(self) -> None:
        if not self.pm or self.press is None:
            return
        if self.zoom:
            self.s = None
            self.set(self.pm, self.caption, self.loading)
        else:                                               # 100% around the spot you clicked
            self.zoom_at(self.press, 1 / self.devicePixelRatioF())

    def mousePressEvent(self, e):
        self.press, self.dragged, self.last = e.position(), False, e.position()

    def mouseMoveEvent(self, e):
        if self.press is None or not (e.buttons() & Qt.MouseButton.LeftButton) or not self.zoom:
            return
        d = e.position() - self.last
        self.last = e.position()
        if self.dragged or (e.position() - self.press).manhattanLength() > 4:
            self.dragged = True
            self.off = self._rect().topLeft() + d
            self.off = self._rect().topLeft()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()

    def mouseReleaseEvent(self, e):
        if self.zoom:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        if not self.dragged and e.button() == Qt.MouseButton.LeftButton:
            self.click.start()

    def mouseDoubleClickEvent(self, e):
        self.click.stop()
        self.close()

    def wheelEvent(self, e):
        if self.pm and (steps := e.angleDelta().y() / 120):
            self.zoom_at(e.position(), (self.s or self._fit()) * 1.25 ** steps)

    def keyPressEvent(self, e):
        key = e.key()
        if key in (Qt.Key.Key_Escape, Qt.Key.Key_F, Qt.Key.Key_F11, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return self.close()
        if key == Qt.Key.Key_Z and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            key = "undo"
        elif key == Qt.Key.Key_Z:
            self.press = QPointF(self.rect().center())
            return self._toggle()
        if fn := self.keys.get(key):
            fn()
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        self.on_close()
        super().closeEvent(e)
