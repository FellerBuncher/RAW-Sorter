"""The look of the app: the same as RAW Developer, whose choice of colours it follows."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPalette, QPixmap
from PySide6.QtWidgets import QApplication

BACKGROUNDS = {      # window, panel, card, hover, border
    "dark": ("#141518", "#1b1d21", "#24272d", "#2e323a", "#31353d"),
    "black": ("#000000", "#0c0c0e", "#17181b", "#222428", "#26282d"),
    "grey": ("#2b2b2b", "#353535", "#404040", "#4b4b4b", "#505050"),
}
TEXT, MUTED, OK, REJECT = "#e6e8eb", "#8f96a3", "#3fb950", "#e5484d"
AI = "#b794ff"                # everything the AI does has this colour
GOLD = "#f5a623"

ACCENT, ACCENT_DARK = GOLD, "#c4851c"               # `apply_theme` changes these
BG, PANEL, CARD, CARD_HOVER, BORDER = BACKGROUNDS["dark"]


def _stylesheet() -> str:
    return f"""
* {{ font-family: "Segoe UI", "Inter", sans-serif; font-size: 9.5pt; color: {TEXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QWidget#TopBar {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; }}
QWidget#Sidebar, QWidget#DetailPanel {{ background: {PANEL}; }}
QWidget#Sidebar {{ border-right: 1px solid {BORDER}; }}
QWidget#DetailPanel {{ border-left: 1px solid {BORDER}; }}
QStatusBar {{ background: {PANEL}; border-top: 1px solid {BORDER}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {MUTED}; padding: 4px 6px; }}
QLabel#Muted {{ color: {MUTED}; }}
QScrollArea, QScrollArea > QWidget > QWidget#Panels {{ background: {PANEL}; border: none; }}
QLabel#Section {{ font-weight: 600; border-top: 1px solid {BORDER}; padding: 7px 12px 1px 12px; }}
QLabel#First {{ font-weight: 600; padding: 7px 12px 1px 12px; }}
QLabel#Heading {{ font-size: 14pt; font-weight: 600; }}
QLabel#Welcome {{ font-size: 20pt; font-weight: 300; }}
QLabel#Scene {{ color: {AI}; font-weight: 600; }}
QPushButton, QToolButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 11px; }}
QPushButton:hover, QToolButton:hover {{ background: {CARD_HOVER}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled, QToolButton:disabled {{ color: #5c6370; }}
QPushButton:checked, QToolButton:checked {{ border-color: {ACCENT}; color: {ACCENT}; }}
QPushButton:focus, QToolButton:focus {{ border-color: {ACCENT}; }}
QToolButton::menu-indicator {{ image: none; }}
QToolButton[popupMode="1"] {{ padding-right: 24px; }}
QToolButton::menu-button {{ border: none; border-left: 1px solid {BORDER}; width: 18px; }}
QPushButton#Primary, QToolButton#Primary {{ background: {ACCENT}; color: #15120a; border: none; font-weight: 600; padding: 6px 16px; }}
QPushButton#Primary:disabled {{ background: {CARD_HOVER}; color: {MUTED}; }}
QPushButton#Ai {{ background: #4b3a78; border: 1px solid #6b55a5; font-weight: 600; padding: 8px; font-size: 10.5pt; }}
QPushButton#Ai:hover {{ background: #5a4790; }}
QPushButton#Ai:disabled {{ background: {CARD}; border-color: {BORDER}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px;
    padding: 4px 8px; min-height: 19px; selection-background-color: {ACCENT}; selection-color: #15120a; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT}; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ border: none; width: 0; }}
QComboBox::drop-down {{ border: none; width: 16px; }}
QAbstractItemView {{ background: {CARD}; border: 1px solid {BORDER}; outline: none; selection-background-color: {CARD_HOVER};
    selection-color: {TEXT}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 6px; }}
QTabBar::tab {{ padding: 7px 14px; color: {MUTED}; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}
QProgressBar {{ background: {CARD}; border: none; border-radius: 3px; max-height: 6px; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QSlider::groove:horizontal {{ height: 3px; background: {BORDER}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 1px; }}
QSlider::handle:horizontal {{ background: #d5d8de; width: 11px; margin: -4px 0; border-radius: 5px; }}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {ACCENT}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; }}
QScrollBar::handle {{ background: {BORDER}; border-radius: 4px; min-height: 30px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 5px; }}
QMenu {{ background: {CARD}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px; border-radius: 4px; }}
QMenu::item:selected {{ background: {CARD_HOVER}; }}
QMenu::item:disabled {{ color: #5c6370; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}
QPushButton#Reject {{ border-color: {REJECT}; color: {REJECT}; }}
QPushButton#Reject:checked {{ background: {REJECT}; color: white; }}
QListWidget#Filters {{ background: transparent; border: none; }}
QListWidget#Filters::item {{ padding: 6px 10px; border-radius: 6px; margin: 1px 6px; }}
QListWidget#Filters::item:hover {{ background: {CARD}; }}
QListWidget#Filters::item:selected {{ background: {CARD_HOVER}; color: {ACCENT}; }}
QListView#Grid {{ background: {BG}; border: none; }}
QSplitter::handle {{ background: {BORDER}; }}
"""


def _chosen() -> tuple[str, str]:
    """The accent colour and background picked in RAW Developer, if it is there."""
    home = os.environ.get("RAW_DEVELOPER_HOME") or Path(os.environ.get("LOCALAPPDATA", "")) / "RAWDeveloper"
    try:
        settings = json.loads((Path(home) / "settings.json").read_text("utf-8"))
        return str(settings.get("accent", GOLD)), str(settings.get("background", "dark"))
    except (OSError, ValueError, AttributeError):
        return GOLD, "dark"


def apply_theme(app: QApplication) -> None:
    global ACCENT, ACCENT_DARK, BG, PANEL, CARD, CARD_HOVER, BORDER
    accent, background = _chosen()
    ACCENT = accent if QColor(accent).isValid() else GOLD
    ACCENT_DARK = QColor(ACCENT).darker(125).name()
    BG, PANEL, CARD, CARD_HOVER, BORDER = BACKGROUNDS.get(background, BACKGROUNDS["dark"])
    app.setStyle("Fusion")
    palette = QPalette()
    role = QPalette.ColorRole
    for r, colour in ((role.Window, BG), (role.Base, CARD), (role.AlternateBase, PANEL), (role.Text, TEXT), (role.WindowText, TEXT),
                      (role.Button, CARD), (role.ButtonText, TEXT), (role.Highlight, ACCENT), (role.HighlightedText, "#15120a"),
                      (role.PlaceholderText, MUTED)):
        palette.setColor(r, QColor(colour))
    app.setPalette(palette)
    app.setStyleSheet(_stylesheet())


def star_path(center: QPointF, outer: float, inner_ratio: float = 0.45) -> QPainterPath:
    path = QPainterPath()
    for i in range(10):
        r = outer if i % 2 == 0 else outer * inner_ratio
        a = -math.pi / 2 + i * math.pi / 5
        p = QPointF(center.x() + r * math.cos(a), center.y() + r * math.sin(a))
        path.moveTo(p) if i == 0 else path.lineTo(p)
    path.closeSubpath()
    return path


def app_pixmap(size: int) -> QPixmap:
    """A star on the same background as the icon of RAW Developer."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    back = QLinearGradient(0, 0, 0, size)
    back.setColorAt(0, QColor("#3a2d63"))
    back.setColorAt(1, QColor("#15101f"))
    p.setBrush(back)
    p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
    p.setBrush(QColor(GOLD))
    p.drawPath(star_path(QPointF(size / 2, size * 0.53), size * 0.36))
    p.end()
    return pm


def app_icon() -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(app_pixmap(size))
    return icon
