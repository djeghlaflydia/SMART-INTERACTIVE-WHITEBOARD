"""
ui.py - Elements d'interface de P5 : couleurs, boutons, texte.

Les rectangles utilisent nos primitives NumPy (draw_ops.py).
Le texte utilise cv2.putText (police Hershey, sans accents : l'interface
est donc ecrite en anglais).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2

from .draw_ops import fill_rect, rect_outline

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Couleurs (BGR)
BAR = (52, 46, 43)
BAR_DARK = (38, 33, 30)
BTN = (96, 86, 78)
BTN_HOVER = (140, 122, 108)
BTN_ACTIVE = (200, 132, 40)
BTN_DISABLED = (66, 60, 56)
TEXT = (245, 245, 245)
TEXT_DARK = (45, 40, 38)
TEXT_DIM = (190, 185, 180)
WHITE = (255, 255, 255)
PAPER = (252, 250, 247)
ACCENT = (200, 132, 40)


@dataclass
class Button:
    """Un element cliquable (devient aussi une UIZone pour P4)."""
    id: str
    label: str
    x: int
    y: int
    w: int
    h: int
    kind: str = "normal"          # normal | toggle | swatch | tile | panel
    active: bool = False
    color: Optional[Tuple[int, int, int]] = None
    z: int = 10
    enabled: bool = True

    @property
    def rect(self):
        return self.x, self.y, self.x + self.w, self.y + self.h


def text_size(text, scale=0.6, thickness=1):
    (w, h), base = cv2.getTextSize(text, FONT, scale, thickness)
    return w, h, base


def put_text(img, text, x, y, scale=0.6, color=TEXT, thickness=1):
    """Ecrit du texte avec (x, y) = coin bas-gauche."""
    cv2.putText(img, text, (int(x), int(y)), FONT, scale, color,
                thickness, cv2.LINE_AA)


def put_text_center(img, text, rect, scale=0.6, color=TEXT, thickness=1):
    """Ecrit du texte centre dans un rectangle (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = rect
    w, h, _ = text_size(text, scale, thickness)
    put_text(img, text, x0 + (x1 - x0 - w) / 2, y0 + (y1 - y0 + h) / 2,
             scale, color, thickness)


def draw_button(img, b: Button, hovered=False):
    """Dessine un bouton selon son type et son etat."""
    x0, y0, x1, y1 = b.rect

    if b.kind == "panel":
        fill_rect(img, x0, y0, x1, y1, BAR_DARK)
        rect_outline(img, x0, y0, x1, y1, BTN_HOVER, 2)
        return

    if b.kind == "tile":
        base = b.color or BTN
        fill_rect(img, x0, y0, x1, y1, base)
        if hovered:
            rect_outline(img, x0, y0, x1, y1, WHITE, 6)
        else:
            rect_outline(img, x0, y0, x1, y1, tuple(int(c * 0.7) for c in base), 4)
        put_text_center(img, b.label, b.rect, 1.2, WHITE, 3)
        return

    if b.kind == "swatch":
        fill_rect(img, x0, y0, x1, y1, b.color or BTN)
        edge = WHITE if (b.active or hovered) else BAR_DARK
        rect_outline(img, x0, y0, x1, y1, edge, 4 if b.active else 3)
        return

    # normal / toggle
    if not b.enabled:
        fill = BTN_DISABLED
    elif b.active:
        fill = BTN_ACTIVE
    elif hovered:
        fill = BTN_HOVER
    else:
        fill = BTN
    fill_rect(img, x0, y0, x1, y1, fill)
    if hovered and b.enabled:
        rect_outline(img, x0, y0, x1, y1, WHITE, 2)

    label_rect = (x0, y0, x1, y1)
    if b.color is not None:                   # petit carre de couleur a gauche
        fill_rect(img, x0 + 8, y0 + 9, x0 + 8 + b.h - 18, y1 - 9, b.color)
        rect_outline(img, x0 + 8, y0 + 9, x0 + 8 + b.h - 18, y1 - 9, WHITE, 1)
        label_rect = (x0 + b.h - 6, y0, x1, y1)

    put_text_center(img, b.label, label_rect, 0.55,
                    TEXT if b.enabled else TEXT_DIM, 1)


def wrap_text(text, max_chars):
    """Coupe un texte en lignes de max_chars caracteres (mots entiers)."""
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + (1 if line else 0) > max_chars:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return lines
