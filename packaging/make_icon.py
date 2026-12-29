"""Draws the app icon into an .ico file (the same drawing the app uses for its window)."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtGui import QGuiApplication, QImage

from raw_sorter.gui.theme import app_pixmap

app = QGuiApplication([])
image = app_pixmap(256).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
Image.frombytes("RGBA", (256, 256), bytes(image.constBits())).save(sys.argv[1], sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
