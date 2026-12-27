"""Dark, photo-editor style theme."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPalette, QPixmap, QLinearGradient
from PySide6.QtWidgets import QApplication

BG = "#16181c"
PANEL = "#1e2127"
CARD = "#252932"
CARD_HOVER = "#2d323c"
BORDER = "#323843"
TEXT = "#e6e8eb"
MUTED = "#8b93a1"
ACCENT = "#f5a623"      # star gold
ACCENT_DARK = "#c7831a"
REJECT = "#e5484d"
OK = "#3fb950"

STYLESHEET = f"""
* {{ font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QWidget#Sidebar, QWidget#DetailPanel {{ background: {PANEL}; }}
QWidget#Sidebar {{ border-right: 1px solid {BORDER}; }}
QWidget#DetailPanel {{ border-left: 1px solid {BORDER}; }}
QToolBar {{ background: {PANEL}; border: none; border-bottom: 1px solid {BORDER};
            padding: 6px 10px; spacing: 8px; }}
QToolBar QLabel {{ color: {MUTED}; }}
QLabel#Title {{ font-size: 15pt; font-weight: 600; }}
QLabel#Subtitle, QLabel#Muted {{ color: {MUTED}; }}
QLabel#Section {{ color: {MUTED}; font-size: 8pt; font-weight: 600; letter-spacing: 1px;
                  padding-top: 10px; }}
QLabel#Welcome {{ font-size: 20pt; font-weight: 300; }}
QPushButton, QToolButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px;
                            padding: 6px 14px; }}
QPushButton:hover, QToolButton:hover {{ background: {CARD_HOVER}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled, QToolButton:disabled {{ color: #5c6370; }}
QPushButton#Primary {{ background: {ACCENT}; color: #1a1300; border: none; font-weight: 600; }}
QPushButton#Primary:hover {{ background: #ffb83d; }}
QPushButton#Primary:disabled {{ background: #5a4a2c; color: #2a2210; }}
QPushButton#Reject {{ border-color: {REJECT}; color: {REJECT}; }}
QPushButton#Reject:checked {{ background: {REJECT}; color: white; }}
QListWidget#Filters {{ background: transparent; border: none; outline: none; }}
QListWidget#Filters::item {{ padding: 7px 10px; border-radius: 6px; margin: 1px 6px; }}
QListWidget#Filters::item:hover {{ background: {CARD}; }}
QListWidget#Filters::item:selected {{ background: {CARD_HOVER}; color: {ACCENT}; }}
QListView#Grid {{ background: {BG}; border: none; outline: none; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {CARD}; border: 1px solid {BORDER};
    border-radius: 6px; padding: 4px 8px; min-height: 20px; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid {BORDER};
    selection-background-color: {CARD_HOVER}; }}
QCheckBox, QRadioButton {{ spacing: 8px; }}
QProgressBar {{ background: {CARD}; border: none; border-radius: 3px; height: 6px;
                text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QProgressBar#Metric::chunk {{ background: #5b8def; }}
QStatusBar {{ background: {PANEL}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; padding: 0 6px; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QSplitter::handle {{ background: {BORDER}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 8px; margin-top: 14px; padding: 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu {{ background: {CARD}; border: 1px solid {BORDER}; }}
QMenu::item:selected {{ background: {CARD_HOVER}; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in [
        (QPalette.ColorRole.Window, BG), (QPalette.ColorRole.Base, CARD),
        (QPalette.ColorRole.AlternateBase, PANEL), (QPalette.ColorRole.Text, TEXT),
        (QPalette.ColorRole.WindowText, TEXT), (QPalette.ColorRole.Button, CARD),
        (QPalette.ColorRole.ButtonText, TEXT), (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, "#1a1300"), (QPalette.ColorRole.ToolTipBase, CARD),
        (QPalette.ColorRole.ToolTipText, TEXT),
    ]:
        pal.setColor(role, QColor(color))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)


def star_path(center: QPointF, outer: float, inner_ratio: float = 0.45) -> QPainterPath:
    import math

    path = QPainterPath()
    for i in range(10):
        r = outer if i % 2 == 0 else outer * inner_ratio
        a = -math.pi / 2 + i * math.pi / 5
        p = QPointF(center.x() + r * math.cos(a), center.y() + r * math.sin(a))
        path.moveTo(p) if i == 0 else path.lineTo(p)
    path.closeSubpath()
    return path


def app_icon() -> QIcon:
    icon = QIcon()
    for size in (16, 32, 48, 64, 128, 256):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        grad = QLinearGradient(0, 0, 0, size)
        grad.setColorAt(0, QColor("#2c6bd6"))
        grad.setColorAt(1, QColor("#0f2a5c"))
        p.setBrush(grad)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
        p.setBrush(QColor(ACCENT))
        p.drawPath(star_path(QPointF(size / 2, size * 0.53), size * 0.36))
        p.end()
        icon.addPixmap(pm)
    return icon
