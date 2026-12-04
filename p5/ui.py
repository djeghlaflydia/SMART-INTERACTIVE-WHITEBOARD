"""
ui.py - Elements d'interface de P5 : couleurs, boutons, icones, texte.

Design inspire du template "Smart Board" : fond clair, cartes pastel a coins
arrondis avec ombres douces, bleu marine pour l'element actif, police
manuscrite pour les titres et les boutons.

Tout est dessine avec nos primitives NumPy (draw_ops.py) : rectangles
arrondis, ombres, disques et traits lisses, icones. Seul le TEXTE utilise
cv2.putText (polices Hershey, sans accents : l'interface est en anglais).
"""

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

from .draw_ops import (
    fill_disc,
    fill_round_rect,
    line_aa,
    ring_aa,
    round_rect_outline,
    shadow_round_rect,
)

FONT = cv2.FONT_HERSHEY_SIMPLEX                 # texte courant
FONT_SCRIPT = cv2.FONT_HERSHEY_SCRIPT_COMPLEX   # titres / boutons

_FONT_PATH_REG = None
_FONT_PATH_BOLD = None
for _p in ("/System/Library/Fonts/SFNS.ttf",
           "/System/Library/Fonts/Helvetica.ttc",
           "/System/Library/Fonts/Supplemental/Arial.ttf"):
    if os.path.isfile(_p):
        _FONT_PATH_REG = _p
        _FONT_PATH_BOLD = _p
        break

_PIL_FONT_CACHE = {}
_TEXT_MASK_CACHE = {}


def _get_pil_font(px_size):
    f = _PIL_FONT_CACHE.get(px_size)
    if f is None and _HAS_PIL and _FONT_PATH_REG is not None:
        f = ImageFont.truetype(_FONT_PATH_REG, px_size)
        _PIL_FONT_CACHE[px_size] = f
    return f


def _get_text_mask(text, px_size, bold):
    key = (text, px_size, bold)
    cached = _TEXT_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    pil_font = _get_pil_font(px_size)
    if pil_font is None:
        return None
    bbox = pil_font.getbbox(text, anchor="ls")
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    pad = 2 if bold else 1
    w = max(1, (x1 - x0) + 2 * pad)
    h = max(1, (y1 - y0) + 2 * pad)
    ascent = max(1, -y0)
    baseline_off = pad - y0

    im = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(im)
    draw.text((pad - x0, baseline_off), text, font=pil_font, fill=255,
              anchor="ls", stroke_width=(1 if bold else 0), stroke_fill=255)
    mask = np.asarray(im, dtype=np.float32) / 255.0
    if len(_TEXT_MASK_CACHE) > 600:
        _TEXT_MASK_CACHE.clear()
    res = (mask, w, h, pad - x0, baseline_off, ascent)
    _TEXT_MASK_CACHE[key] = res
    return res

# ----------------------------------------------------------------------
# Couleurs (BGR). Valeurs RGB indiquees pour reference.
# ----------------------------------------------------------------------
NAVY = (120, 40, 28)            # RGB 28, 40, 120   : element actif, titres
BLUE = (214, 91, 47)            # RGB 47, 91, 214   : accent principal
RED = (48, 64, 184)             # RGB 184, 64, 48   : Reset, alertes
PURPLE = (206, 52, 104)         # RGB 104, 52, 206
AMBER = (40, 150, 215)          # RGB 215, 150, 40

BG = (248, 249, 252)            # fond de l'ecran (blanc chaud)
CARD = (255, 255, 255)
BORDER = (220, 210, 214)        # RGB 214, 210, 220 (contour net)
INK = (36, 20, 18)              # texte principal (contraste eleve)
INK_DIM = (105, 88, 84)         # texte secondaire lisible
INK_OFF = (168, 160, 158)       # texte desactive
HOVER_FILL = (252, 238, 236)    # survol (lavande tres claire)
SHADOW = (120, 60, 50)

# Cartes pastel du menu
PASTEL_BLUE = (253, 238, 229)
PASTEL_PURPLE = (252, 232, 238)
PASTEL_PINK = (230, 232, 252)
PASTEL_YELLOW = (222, 245, 254)
PASTEL_WHITE = (255, 255, 255)

# Noms conserves pour les autres modules (content.py, tools/common.py)
BAR = BG
BAR_DARK = BG
BTN = CARD
BTN_HOVER = HOVER_FILL
BTN_ACTIVE = NAVY
BTN_DISABLED = (242, 240, 243)
TEXT = INK
TEXT_DARK = INK
TEXT_DIM = INK_DIM
WHITE = (255, 255, 255)
PAPER = CARD
ACCENT = BLUE


@dataclass
class Button:
    """Un element cliquable (devient aussi une UIZone pour P4)."""
    id: str
    label: str
    x: int
    y: int
    w: int
    h: int
    kind: str = "normal"          # normal | toggle | swatch | tile | panel | nav
    active: bool = False
    color: Optional[Tuple[int, int, int]] = None
    z: int = 10
    enabled: bool = True
    icon: Optional[str] = None    # nom d'une icone (voir ICONS)
    style: Optional[str] = None   # None | "primary" | "danger"
    accent: Optional[Tuple[int, int, int]] = None   # couleur d'icone (tuile)
    sub: str = ""                 # sous-titre (tuile)

    @property
    def rect(self):
        return self.x, self.y, self.x + self.w, self.y + self.h


# ----------------------------------------------------------------------
# Texte
# ----------------------------------------------------------------------

def _px_size(scale, font):
    base = 24.0 if font == FONT_SCRIPT else 23.0
    return max(11, int(round(scale * base)))


def text_size(text, scale=0.6, thickness=1, font=FONT):
    if not text:
        return 0, 0, 0
    if _HAS_PIL and _FONT_PATH_REG is not None:
        px = _px_size(scale, font)
        bold = thickness >= 2 or font == FONT_SCRIPT
        info = _get_text_mask(text, px, bold)
        if info is not None:
            _, w, h, _, _, ascent = info
            return w, ascent, max(2, h - ascent)
    (w, h), base = cv2.getTextSize(text, font, scale, thickness)
    return w, h, base


def put_text(img, text, x, y, scale=0.6, color=INK, thickness=1, font=FONT):
    """Ecrit du texte avec (x, y) = coin bas-gauche."""
    if not text:
        return
    if _HAS_PIL and _FONT_PATH_REG is not None:
        px = _px_size(scale, font)
        bold = thickness >= 2 or font == FONT_SCRIPT
        info = _get_text_mask(text, px, bold)
        if info is not None:
            mask, mw, mh, _, base_off, _ = info
            ih, iw = img.shape[:2]
            gx0 = int(round(x))
            gy0 = int(round(y)) - base_off
            sx0, sy0 = max(0, -gx0), max(0, -gy0)
            dx0, dy0 = max(0, gx0), max(0, gy0)
            dx1, dy1 = min(iw, gx0 + mw), min(ih, gy0 + mh)
            if dx1 > dx0 and dy1 > dy0:
                m = mask[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)][..., None]
                reg = img[dy0:dy1, dx0:dx1].astype(np.float32)
                col = np.array(color, dtype=np.float32)
                img[dy0:dy1, dx0:dx1] = np.clip(reg * (1.0 - m) + col * m + 0.5, 0, 255).astype(np.uint8)
            return
    cv2.putText(img, text, (int(x), int(y)), font, scale, color,
                thickness, cv2.LINE_AA)


def put_text_center(img, text, rect, scale=0.6, color=INK, thickness=1, font=FONT):
    """Ecrit du texte centre dans un rectangle (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = rect
    w, h, _ = text_size(text, scale, thickness, font)
    put_text(img, text, x0 + (x1 - x0 - w) / 2, y0 + (y1 - y0 + h) / 2,
             scale, color, thickness, font)


# ----------------------------------------------------------------------
# Icones (traits lisses NumPy)
# s = demi-taille de l'icone, w = epaisseur du trait
# ----------------------------------------------------------------------

def _pl(img, pts, w, c, closed=False):
    """Ligne brisee lisse."""
    n = len(pts)
    for i in range(n if closed else n - 1):
        a, b = pts[i], pts[(i + 1) % n]
        line_aa(img, a[0], a[1], b[0], b[1], w, c)


def _arc(img, cx, cy, r, a0, a1, w, c, n=16):
    """Arc de cercle de a0 a a1 (degres)."""
    pts = [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
            cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    _pl(img, pts, w, c)
    return pts


def _head(img, tip, frm, size, w, c):
    """Pointe de fleche en 'V' arrivant en tip depuis la direction frm."""
    ang = math.atan2(tip[1] - frm[1], tip[0] - frm[0])
    for da in (math.radians(150), math.radians(-150)):
        line_aa(img, tip[0], tip[1], tip[0] + size * math.cos(ang + da),
                tip[1] + size * math.sin(ang + da), w, c)


def _i_home(img, cx, cy, s, c, w):
    _pl(img, [(cx - s, cy - 0.1 * s), (cx, cy - s), (cx + s, cy - 0.1 * s)], w, c)
    _pl(img, [(cx - 0.7 * s, cy - 0.2 * s), (cx - 0.7 * s, cy + s),
              (cx + 0.7 * s, cy + s), (cx + 0.7 * s, cy - 0.2 * s)], w, c)


def _i_pen(img, cx, cy, s, c, w):
    line_aa(img, cx - 0.9 * s, cy + 0.9 * s, cx + 0.8 * s, cy - 0.8 * s, w * 2.2, c)
    line_aa(img, cx - s, cy + s, cx - 0.55 * s, cy + 0.95 * s, w, c)
    line_aa(img, cx - s, cy + s, cx - 0.95 * s, cy + 0.55 * s, w, c)


def _i_eraser(img, cx, cy, s, c, w):
    p = [(cx - s, cy + 0.1 * s), (cx - 0.1 * s, cy - 0.9 * s),
         (cx + s, cy - 0.1 * s), (cx + 0.1 * s, cy + 0.9 * s)]
    _pl(img, p, w, c, closed=True)
    line_aa(img, cx - 0.55 * s, cy + 0.5 * s, cx + 0.55 * s, cy - 0.5 * s, w, c)


def _i_undo(img, cx, cy, s, c, w):
    pts = _arc(img, cx, cy + 0.1 * s, 0.8 * s, 200, 20, w, c)
    _head(img, pts[0], pts[1], 0.7 * s, w, c)


def _i_trash(img, cx, cy, s, c, w):
    _pl(img, [(cx - 0.7 * s, cy - 0.4 * s), (cx - 0.55 * s, cy + s),
              (cx + 0.55 * s, cy + s), (cx + 0.7 * s, cy - 0.4 * s)], w, c)
    line_aa(img, cx - s, cy - 0.5 * s, cx + s, cy - 0.5 * s, w, c)
    line_aa(img, cx - 0.3 * s, cy - 0.5 * s, cx - 0.3 * s, cy - 0.9 * s, w, c)
    line_aa(img, cx + 0.3 * s, cy - 0.5 * s, cx + 0.3 * s, cy - 0.9 * s, w, c)


def _i_image(img, cx, cy, s, c, w):
    round_rect_outline(img, cx - s, cy - 0.8 * s, cx + s, cy + 0.8 * s, 3, c, w)
    fill_disc(img, cx - 0.35 * s, cy - 0.25 * s, 0.22 * s, c)
    _pl(img, [(cx - 0.9 * s, cy + 0.6 * s), (cx - 0.1 * s, cy - 0.1 * s),
              (cx + 0.3 * s, cy + 0.3 * s), (cx + 0.55 * s, cy + 0.05 * s),
              (cx + 0.9 * s, cy + 0.6 * s)], w, c)


def _i_book(img, cx, cy, s, c, w):
    _pl(img, [(cx, cy - 0.6 * s), (cx - s, cy - 0.8 * s), (cx - s, cy + 0.7 * s),
              (cx, cy + 0.9 * s)], w, c)
    _pl(img, [(cx, cy - 0.6 * s), (cx + s, cy - 0.8 * s), (cx + s, cy + 0.7 * s),
              (cx, cy + 0.9 * s)], w, c)
    line_aa(img, cx, cy - 0.6 * s, cx, cy + 0.9 * s, w, c)


def _i_shapes(img, cx, cy, s, c, w):
    round_rect_outline(img, cx - s, cy - s, cx + 0.1 * s, cy + 0.1 * s, 2, c, w)
    ring_aa(img, cx + 0.45 * s, cy + 0.45 * s, 0.6 * s, w, c)


def _i_help(img, cx, cy, s, c, w):
    ring_aa(img, cx, cy, s, w, c)
    put_text_center(img, "?", (cx - s, cy - s, cx + s, cy + s), 0.55 * s / 8.0 + 0.1, c, 2)


def _i_reset(img, cx, cy, s, c, w):
    pts = _arc(img, cx, cy, 0.8 * s, -60, 250, w, c)
    _head(img, pts[0], pts[1], 0.7 * s, w, c)


def _i_zoom(img, cx, cy, s, c, w, sign):
    ring_aa(img, cx - 0.15 * s, cy - 0.15 * s, 0.7 * s, w, c)
    line_aa(img, cx + 0.35 * s, cy + 0.35 * s, cx + 0.95 * s, cy + 0.95 * s, w * 1.4, c)
    line_aa(img, cx - 0.4 * s, cy - 0.15 * s, cx + 0.1 * s, cy - 0.15 * s, w, c)
    if sign > 0:
        line_aa(img, cx - 0.15 * s, cy - 0.4 * s, cx - 0.15 * s, cy + 0.1 * s, w, c)


def _i_frame(img, cx, cy, s, c, w):
    k = 0.45 * s
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = cx + sx * s, cy + sy * 0.8 * s
            line_aa(img, x, y, x - sx * k, y, w, c)
            line_aa(img, x, y, x, y - sy * k, w, c)


def _i_chev(img, cx, cy, s, c, w, dx, dy):
    tip = (cx + dx * 0.5 * s, cy + dy * 0.5 * s)
    a = (cx - dx * 0.4 * s - dy * 0.7 * s, cy - dy * 0.4 * s + dx * 0.7 * s)
    b = (cx - dx * 0.4 * s + dy * 0.7 * s, cy - dy * 0.4 * s - dx * 0.7 * s)
    _pl(img, [a, tip, b], w * 1.2, c)


def _i_palette(img, cx, cy, s, c, w):
    ring_aa(img, cx, cy, s, w, c)
    for ang, rr in ((200, 0.45), (290, 0.45), (20, 0.45)):
        fill_disc(img, cx + rr * s * math.cos(math.radians(ang)),
                  cy + rr * s * math.sin(math.radians(ang)), 0.15 * s + 0.5, c)


def _i_dot(img, cx, cy, s, c, w, r):
    fill_disc(img, cx, cy, r, c)


def _i_cursor(img, cx, cy, s, c, w):
    ring_aa(img, cx, cy, s, w, c)
    fill_disc(img, cx, cy, 0.35 * s, c)


ICONS = {
    "home": _i_home, "pen": _i_pen, "eraser": _i_eraser, "undo": _i_undo,
    "trash": _i_trash, "image": _i_image, "book": _i_book, "shapes": _i_shapes,
    "help": _i_help, "reset": _i_reset, "frame": _i_frame, "palette": _i_palette,
    "zoom_in": lambda i, x, y, s, c, w: _i_zoom(i, x, y, s, c, w, +1),
    "zoom_out": lambda i, x, y, s, c, w: _i_zoom(i, x, y, s, c, w, -1),
    "left": lambda i, x, y, s, c, w: _i_chev(i, x, y, s, c, w, -1, 0),
    "right": lambda i, x, y, s, c, w: _i_chev(i, x, y, s, c, w, 1, 0),
    "up": lambda i, x, y, s, c, w: _i_chev(i, x, y, s, c, w, 0, -1),
    "down": lambda i, x, y, s, c, w: _i_chev(i, x, y, s, c, w, 0, 1),
    "dot1": lambda i, x, y, s, c, w: _i_dot(i, x, y, s, c, w, 2.5),
    "dot2": lambda i, x, y, s, c, w: _i_dot(i, x, y, s, c, w, 4.5),
    "dot3": lambda i, x, y, s, c, w: _i_dot(i, x, y, s, c, w, 7.0),
    "cursor": _i_cursor,
}


def draw_icon(img, name, cx, cy, size=9, color=INK, width=2.0):
    fn = ICONS.get(name)
    if fn is not None:
        fn(img, cx, cy, size, color, width)


# ----------------------------------------------------------------------
# Elements composes
# ----------------------------------------------------------------------

LABEL_SCALE = 0.78              # taille de la police manuscrite des boutons


def draw_card(img, x0, y0, x1, y1, r=16, fill=CARD, border=BORDER, shadow=True):
    """Carte blanche a coins arrondis avec ombre douce."""
    if shadow:
        shadow_round_rect(img, x0, y0, x1, y1, r)
    fill_round_rect(img, x0, y0, x1, y1, r, fill)
    if border is not None:
        round_rect_outline(img, x0, y0, x1, y1, r, border, 1.5)


def draw_tile_static(img, b: Button):
    """Partie fixe d'une tuile du menu : ombre, fond pastel, icone, titres.
    (dessinee une seule fois dans le fond mis en cache)"""
    x0, y0, x1, y1 = b.rect
    base = b.color or PASTEL_WHITE
    accent = b.accent or NAVY
    shadow_round_rect(img, x0, y0, x1, y1, 22, blur=16, dy=6)
    fill_round_rect(img, x0, y0, x1, y1, 22, base)
    round_rect_outline(img, x0, y0, x1, y1, 22, tuple(int(c * 0.93) for c in base), 2)

    # pastille blanche + icone
    fill_round_rect(img, x0 + 22, y0 + 22, x0 + 74, y0 + 74, 14, WHITE)
    draw_icon(img, b.icon or "cursor", x0 + 48, y0 + 48, 14, accent, 2.6)

    # petite fleche en haut a droite
    ax, ay = x1 - 34, y0 + 40
    line_aa(img, ax - 9, ay, ax + 9, ay, 2.4, accent)
    _head(img, (ax + 9, ay), (ax - 9, ay), 8, 2.4, accent)

    put_text(img, b.label, x0 + 24, y1 - 62, 1.5, NAVY, 2, FONT_SCRIPT)
    if b.sub:
        put_text(img, b.sub, x0 + 24, y1 - 28, 0.55, INK_DIM, 1)


def _fit_label(b, scale):
    """Largeur et hauteur du texte du bouton."""
    tw, th, _ = text_size(b.label, scale, 1, FONT_SCRIPT)
    return tw, th


def draw_button(img, b: Button, hovered=False):
    """Dessine un bouton selon son type et son etat."""
    x0, y0, x1, y1 = b.rect

    # ---- panneau (palette) -------------------------------------------------
    if b.kind == "panel":
        draw_card(img, x0, y0, x1, y1, 16)
        return

    # ---- tuile du menu : le fond est dans le cache, ici le survol ----------
    if b.kind == "tile":
        if hovered:
            round_rect_outline(img, x0, y0, x1, y1, 22, NAVY, 4)
            cx0, cy0 = x1 - 112, y0 + 14
            fill_round_rect(img, cx0, cy0, cx0 + 76, cy0 + 26, 13, WHITE)
            put_text_center(img, "Select", (cx0, cy0, cx0 + 76, cy0 + 26), 0.5, NAVY, 1)
        return

    # ---- pastille de couleur (cercle) ---------------------------------------
    if b.kind == "swatch":
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        r = min(b.w, b.h) / 2.0 - 6
        fill_disc(img, cx, cy, r, b.color or NAVY)
        if b.active:
            ring_aa(img, cx, cy, r + 5, 2.6, NAVY)
        elif hovered:
            ring_aa(img, cx, cy, r + 5, 2.6, BLUE)
        return

    # ---- couleurs selon l'etat ---------------------------------------------
    radius = b.h / 2.0 if b.kind == "nav" else 12
    fill, text_c, border = CARD, INK, BORDER
    if b.kind == "nav":
        fill, border = None, None
        text_c = INK_DIM
    if b.style == "primary":
        fill, text_c, border = NAVY, WHITE, None
    elif b.style == "danger":
        fill, text_c, border = PASTEL_PINK, RED, (205, 210, 240)

    if not b.enabled:
        fill, text_c, border = (BTN_DISABLED if b.kind != "nav" else None), INK_OFF, None
    elif b.active:
        fill, text_c, border = NAVY, WHITE, None
    elif hovered and b.style is None and b.kind != "nav":
        fill, text_c = HOVER_FILL, INK
        border = NAVY

    if b.kind != "nav" and fill is not None and not (hovered and b.enabled):
        shadow_round_rect(img, x0, y0, x1, y1, radius, blur=7, dy=2, strength=0.10)
    if hovered and b.enabled and b.kind == "nav" and not b.active:
        fill, text_c = HOVER_FILL, NAVY
    if fill is not None:
        fill_round_rect(img, x0, y0, x1, y1, radius, fill)
    if border is not None:
        round_rect_outline(img, x0, y0, x1, y1, radius, border, 2 if hovered else 1.5)
    if hovered and b.enabled and b.style is not None and not b.active:
        round_rect_outline(img, x0, y0, x1, y1, radius, text_c, 2.5)

    # ---- contenu : icone / pastille + texte -------------------------------
    cy = (y0 + y1) / 2.0
    isz = 8.5
    scale = LABEL_SCALE
    tw, th = _fit_label(b, scale)
    pad = 12
    icon_w = 2 * isz + 8

    swatch = b.color is not None
    has_icon = (b.icon is not None) or swatch
    if (b.icon is not None and not swatch and b.label
            and tw + icon_w + 2 * pad > b.w):
        has_icon = False                # pas la place : texte seul
    if b.label and b.w < 2 * pad + tw:
        scale = max(0.5, scale * (b.w - 2 * pad) / max(1, tw))
        tw, th = _fit_label(b, scale)

    total = tw + (icon_w if has_icon and b.label else (2 * isz if has_icon else 0))
    sx = x0 + (b.w - total) / 2.0
    if has_icon:
        icx = sx + isz
        if swatch:
            fill_disc(img, icx, cy, isz + 1.5, b.color)
            ring_aa(img, icx, cy, isz + 1.5, 1.5, WHITE if b.active else BORDER)
        else:
            draw_icon(img, b.icon, icx, cy, isz, text_c, 2.0)
        sx += icon_w if b.label else 0
    if b.label:
        put_text(img, b.label, sx, cy + th / 2.0 - 1, scale, text_c, 1, FONT_SCRIPT)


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
