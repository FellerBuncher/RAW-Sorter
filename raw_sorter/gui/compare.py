"""The window that compares a folder with RAW files with the exported photos."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QListView, QListWidget,
                               QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QVBoxLayout)

from .. import compare, developer
from ..loader import load_preview
from .widgets import label, qimage

THUMB = QSize(150, 100)
PLACE = Qt.ItemDataRole.UserRole


class _Hear(QObject):
    ready = Signal(int, int, QImage)


class _Thumb(QRunnable):
    def __init__(self, look: int, row: int, photo: Path, hear: _Hear, wanted):
        super().__init__()
        self.look, self.row, self.photo, self.hear, self.wanted = look, row, photo, hear, wanted

    def run(self) -> None:
        if not self.wanted(self.look):
            return
        try:
            image = qimage(load_preview(self.photo, 300))
        except Exception:  # noqa: BLE001  (unreadable: its name is enough)
            return
        try:
            self.hear.ready.emit(self.look, self.row, image)
        except RuntimeError:                                              # the window closed in the meantime
            pass


class CompareDialog(QDialog):
    def __init__(self, folder: Path | None, recursive: bool, job, record, parent=None):
        """``job(fn, done, progress)`` runs something in the background; ``record(photo, dest)`` remembers a move."""
        super().__init__(parent)
        self.setWindowTitle("RAW files without an export")
        self.setMinimumSize(760, 620)
        self.job, self.record = job, record
        self.look, self.busy, self.moving = 0, False, False
        self.compared: tuple[Path, Path] | None = None
        self.moved = False
        self.develop: list[Path] | None = None                            # open these in RAW Developer afterwards
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.hear = _Hear(self)
        self.hear.ready.connect(self._thumb)

        source, output = developer.last_export()
        folder = folder or source
        self.raw = QLineEdit(str(folder or ""))
        self.out = QLineEdit(str(output) if output and folder == source else "")
        self.target = QLineEdit()
        self.deep = QCheckBox("Include the sub-folders")
        self.deep.setChecked(recursive or folder == source)
        self.go = QPushButton("Compare")
        self.go.clicked.connect(self.compare)
        self.result = label("Choose both folders. A photo counts as exported if there is a JPEG or TIFF with its name.", "Muted", wrap=True)
        self.list = QListWidget()
        self.list.setViewMode(QListView.ViewMode.IconMode)
        self.list.setMovement(QListView.Movement.Static)
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setIconSize(THUMB)
        self.list.setGridSize(THUMB + QSize(16, 34))
        self.list.setUniformItemSizes(True)
        self.list.setAccessibleName("RAW files without an export")
        self.copy, self.move = QPushButton("Copy"), QPushButton("Move")
        self.copy.setObjectName("Primary")
        self.copy.clicked.connect(lambda: self.collect(False))
        self.move.clicked.connect(lambda: self.collect(True))
        self.after = QCheckBox("Then open them in RAW Developer")
        self.after.setChecked(True)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        self.progress.hide()
        form = QFormLayout()
        form.setVerticalSpacing(10)
        form.addRow("RAW files in", self._folder(self.raw, "Folder with RAW files"))
        form.addRow("Exported photos in", self._folder(self.out, "Folder with exported photos"))
        form.addRow("", self._row(self.deep, None, self.go))
        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        lay.addLayout(form)
        lay.addWidget(self.result)
        lay.addWidget(self.list, 1)
        lay.addWidget(self.progress)
        form = QFormLayout()
        form.addRow("To folder", self._folder(self.target, "Folder for the photos to adjust"))
        lay.addLayout(form)
        lay.addLayout(self._row(self.after, None, self.move, self.copy))
        lay.addWidget(label("Sub-folders are kept. XMP files and camera JPEGs go along. Nothing is overwritten.", "Muted", wrap=True))
        for edit in (self.raw, self.out):
            edit.textChanged.connect(self._changed)
        self.deep.toggled.connect(self._changed)
        self.raw.textChanged.connect(self._suggest_target)
        self._suggest_target()
        self._changed()
        if self.go.isEnabled():
            self.compare()

    @staticmethod
    def _row(*widgets) -> QHBoxLayout:
        row = QHBoxLayout()
        for w in widgets:
            row.addStretch(1) if w is None else row.addWidget(w)
        return row

    def _folder(self, edit: QLineEdit, title: str) -> QHBoxLayout:
        def browse() -> None:
            if chosen := QFileDialog.getExistingDirectory(self, title, edit.text() or self.raw.text()):
                edit.setText(str(Path(chosen)))
        button = QPushButton("Browse…")
        button.clicked.connect(browse)
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        row.addWidget(button)
        return row

    def _suggest_target(self) -> None:
        raw = Path(self.raw.text().strip())
        self.target.setText(str(raw.with_name(f"{raw.name} - to adjust")) if raw.name else "")

    def _changed(self) -> None:
        """Another folder: the list is no longer right."""
        self.look += 1
        self.compared = None
        self.list.clear()
        ok = all(e.text().strip() and Path(e.text().strip()).is_dir() for e in (self.raw, self.out))
        self.go.setEnabled(ok and not self.busy)
        self._buttons()

    def _buttons(self) -> None:
        ready = bool(self.compared and self.list.count() and not self.busy)
        self.copy.setEnabled(ready)
        self.move.setEnabled(ready)

    def _run(self, work, done) -> None:
        """In the background, with the progress bar."""
        self.busy = True
        self.go.setEnabled(False)
        self._buttons()
        self.progress.setRange(0, 0)
        self.progress.show()

        def finished(result) -> None:
            self.busy = False
            self.progress.hide()
            self.go.setEnabled(True)
            done(result)
            self._buttons()

        self.job(work, finished, lambda n, total: (self.progress.setRange(0, total), self.progress.setValue(n)))

    # ------------------------------------------------------------------ comparing
    def compare(self) -> None:
        raw, out, target = (Path(e.text().strip()) for e in (self.raw, self.out, self.target))
        look, deep = self.look, self.deep.isChecked()
        self.result.setText("Comparing…")

        def done(found) -> None:
            if look != self.look:
                return self._changed()
            if isinstance(found, Exception):
                return self.result.setText(f"Could not compare: {found}")
            photos, total = found
            self.compared = raw, out
            self.show_photos(photos)
            if not total:
                text = "There are no RAW files in this folder."
            elif not photos:
                text = f"All {total} RAW files have an export."
            else:
                text = f"{len(photos)} of {total} RAW files have no export. Select some, or leave it for all of them."
            self.result.setText(text)

        def tell(n: int, total: int) -> None:
            if look != self.look:
                raise InterruptedError
            report[0](n, total)

        report = []
        inside = target if target.is_relative_to(raw) and target != raw else None        # what was collected before
        self._run(lambda progress: (report.append(progress), compare.missing(raw, out, deep, inside, tell))[1], done)

    def show_photos(self, photos: list[Path]) -> None:
        self.pool.clear()
        self.list.clear()
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        empty = QPixmap(THUMB)
        empty.fill(Qt.GlobalColor.transparent)
        for n, p in enumerate(photos):
            item = QListWidgetItem(QIcon(empty), p.name)
            item.setData(PLACE, str(p))
            item.setToolTip(str(p))
            self.list.addItem(item)
            self.pool.start(_Thumb(self.look, n, p, self.hear, lambda look: look == self.look))

    def _thumb(self, look: int, row: int, image: QImage) -> None:
        if look == self.look and (item := self.list.item(row)):
            item.setIcon(QIcon(QPixmap.fromImage(image)))

    # ------------------------------------------------------------------ copying and moving
    def collect(self, move: bool) -> None:
        raw, target = self.compared[0], self.target.text().strip()
        chosen = [Path(i.data(PLACE)) for i in self.list.selectedItems() or [self.list.item(n) for n in range(self.list.count())]]
        if not target or Path(target) == raw:
            return self.result.setText("Choose another folder for these photos.")
        target = Path(target)
        many = f"{len(chosen)} photo{'s' * (len(chosen) != 1)}"
        if move and QMessageBox.question(self, "Move", f"Move {many} out of\n{raw}\nto\n{target}?") != QMessageBox.StandardButton.Yes:
            return
        self.pool.clear()
        self.pool.waitForDone(5000)                                       # a thumbnail still being read cannot be moved

        def done(result) -> None:
            self.moving = False
            if isinstance(result, Exception):
                return self.result.setText(f"It went wrong: {result}")
            places, errors = result
            self.moved |= move and bool(places)
            if errors:
                QMessageBox.warning(self, "Not everything went well", "\n".join(errors[:15]))
            self.result.setText(f"{len(places)} photo{'s' * (len(places) != 1)} {'moved' if move else 'copied'} to {target}")
            if move:
                self.look += 1
                self.show_photos([p for n in range(self.list.count()) if (p := Path(self.list.item(n).data(PLACE))) not in places])
            if self.after.isChecked() and places:
                self.develop = list(places.values())
                self.accept()

        self.moving = True
        self._run(lambda tell: compare.collect(chosen, raw, target, move, tell, self.record), done)

    def reject(self) -> None:
        if not self.moving:                                               # not halfway
            super().reject()

    def closeEvent(self, e) -> None:
        e.ignore() if self.moving else super().closeEvent(e)

    def done(self, result: int) -> None:
        self.look += 1
        self.pool.clear()
        self.pool.waitForDone(5000)
        super().done(result)
