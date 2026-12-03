"""
draw_ops.py - Primitives de dessin et de redimensionnement en NumPy (P5).

Le sujet encourage a implementer soi-meme les operations de base
(acces aux pixels, primitives de dessin...). Ce fichier contient donc :

  - fill_rect / rect_outline / blend_rect : rectangles
  - capsule_region / draw_segment         : trait epais (segment + bouts ronds)
                                            = disque si les 2 points sont egaux
  - draw_ring                             : anneau (curseur, ondes de clic)
  - fill_polygon_convex                   : polygone convexe plein
  - vertical_gradient                     : degrade vertical
  - resize_bilinear / downscale_mean      : zoom et reduction d'image

Convention (identique a OpenCV) : image uint8 (H, W, 3) en BGR,
x = colonne, y = ligne, origine en haut a gauche.

Seul le TEXTE utilise cv2.putText (voir ui.py) : ecrire du texte avec
des polices vectorielles n'est pas une operation de traitement d'image.
"""

import numpy as np


# ----------------------------------------------------------------------
# Rectangles
# ----------------------------------------------------------------------

def _clip_rect(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    return x0, y0, x1, y1


def fill_rect(img, x0, y0, x1, y1, color):
    """Remplit le rectangle [x0, x1) x [y0, y1) avec une couleur."""
    x0, y0, x1, y1 = _clip_rect(img, x0, y0, x1, y1)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = color


def blend_rect(img, x0, y0, x1, y1, color, alpha):
    """Rectangle semi-transparent : pixel = (1 - alpha) * pixel + alpha * couleur."""
    x0, y0, x1, y1 = _clip_rect(img, x0, y0, x1, y1)
    if x1 > x0 and y1 > y0:
        region = img[y0:y1, x0:x1].astype(np.float32)
        mixed = region * (1.0 - alpha) + np.array(color, np.float32) * alpha
        img[y0:y1, x0:x1] = mixed.astype(np.uint8)


def rect_outline(img, x0, y0, x1, y1, color, t=2):
    """Contour de rectangle d'epaisseur t (4 petits rectangles)."""
    fill_rect(img, x0, y0, x1, y0 + t, color)
    fill_rect(img, x0, y1 - t, x1, y1, color)
    fill_rect(img, x0, y0, x0 + t, y1, color)
    fill_rect(img, x1 - t, y0, x1, y1, color)


def vertical_gradient(img, x0, y0, x1, y1, top_color, bottom_color):
    """Degrade vertical entre deux couleurs (interpolation lineaire)."""
    x0, y0, x1, y1 = _clip_rect(img, x0, y0, x1, y1)
    if x1 <= x0 or y1 <= y0:
        return
    t = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32)[:, None]
    top = np.array(top_color, np.float32)[None, :]
    bottom = np.array(bottom_color, np.float32)[None, :]
    column = (top * (1.0 - t) + bottom * t).astype(np.uint8)      # (h, 3)
    img[y0:y1, x0:x1] = column[:, None, :]


# ----------------------------------------------------------------------
# Traits epais (capsules)
# ----------------------------------------------------------------------

def capsule_region(width, height, x0, y0, x1, y1, radius):
    """
    Zone touchee par un trait epais entre (x0, y0) et (x1, y1).

    Un pixel appartient au trait si sa distance au SEGMENT est <= radius.
    Pour un pixel p, le point le plus proche du segment est
        q = A + t (B - A),  t = clamp( (p - A).(B - A) / |B - A|^2 , 0, 1 )
    Retourne (bx0, by0, bx1, by1, masque) ou None si rien n'est visible.
    Le masque est un tableau bool de taille (by1 - by0, bx1 - bx0).
    """
    bx0 = max(0, int(np.floor(min(x0, x1) - radius)))
    by0 = max(0, int(np.floor(min(y0, y1) - radius)))
    bx1 = min(width, int(np.ceil(max(x0, x1) + radius)) + 1)
    by1 = min(height, int(np.ceil(max(y0, y1) + radius)) + 1)

    if bx1 <= bx0 or by1 <= by0:
        return None

    xs = np.arange(bx0, bx1, dtype=np.float32)[None, :]
    ys = np.arange(by0, by1, dtype=np.float32)[:, None]

    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy

    if length2 < 1e-9:
        t = 0.0
    else:
        t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / length2, 0.0, 1.0)

    qx = x0 + t * dx
    qy = y0 + t * dy
    mask = (xs - qx) ** 2 + (ys - qy) ** 2 <= radius * radius

    return bx0, by0, bx1, by1, mask


def draw_segment(img, x0, y0, x1, y1, radius, color):
    """Dessine un trait epais (ou un disque si les 2 points sont egaux)."""
    h, w = img.shape[:2]
    region = capsule_region(w, h, x0, y0, x1, y1, radius)
    if region is None:
        return
    bx0, by0, bx1, by1, mask = region
    img[by0:by1, bx0:bx1][mask] = color


def draw_ring(img, cx, cy, r_out, r_in, color):
    """Anneau : pixels dont la distance au centre est dans [r_in, r_out]."""
    h, w = img.shape[:2]
    bx0, by0 = max(0, int(cx - r_out) - 1), max(0, int(cy - r_out) - 1)
    bx1, by1 = min(w, int(cx + r_out) + 2), min(h, int(cy + r_out) + 2)
    if bx1 <= bx0 or by1 <= by0:
        return
    xs = np.arange(bx0, bx1, dtype=np.float32)[None, :]
    ys = np.arange(by0, by1, dtype=np.float32)[:, None]
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    mask = (d2 <= r_out * r_out) & (d2 >= r_in * r_in)
    img[by0:by1, bx0:bx1][mask] = color


def fill_polygon_convex(img, points, color):
    """
    Remplit un polygone CONVEXE (sommets dans le sens horaire ou
    anti-horaire). Un pixel est dedans s'il est du meme cote de
    chaque arete (signe du produit vectoriel constant).
    """
    pts = np.asarray(points, dtype=np.float32)
    h, w = img.shape[:2]
    bx0 = max(0, int(np.floor(pts[:, 0].min())))
    by0 = max(0, int(np.floor(pts[:, 1].min())))
    bx1 = min(w, int(np.ceil(pts[:, 0].max())) + 1)
    by1 = min(h, int(np.ceil(pts[:, 1].max())) + 1)
    if bx1 <= bx0 or by1 <= by0:
        return

    xs = np.arange(bx0, bx1, dtype=np.float32)[None, :]
    ys = np.arange(by0, by1, dtype=np.float32)[:, None]

    inside_pos = np.ones((by1 - by0, bx1 - bx0), dtype=bool)
    inside_neg = np.ones_like(inside_pos)

    for i in range(len(pts)):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % len(pts)]
        cross = (bx - ax) * (ys - ay) - (by - ay) * (xs - ax)
        inside_pos &= cross >= 0
        inside_neg &= cross <= 0

    img[by0:by1, bx0:bx1][inside_pos | inside_neg] = color


# ----------------------------------------------------------------------
# Redimensionnement
# ----------------------------------------------------------------------

def downscale_mean(img, factor):
    """Reduit l'image d'un facteur entier par moyenne de blocs."""
    if factor <= 1:
        return img
    h, w = img.shape[:2]
    h2, w2 = h // factor, w // factor
    block = img[:h2 * factor, :w2 * factor].astype(np.float32)
    block = block.reshape(h2, factor, w2, factor, -1).mean(axis=(1, 3))
    return np.round(block).astype(np.uint8)


def resize_bilinear(img, new_w, new_h):
    """
    Redimensionnement bilineaire (equivalent : cv2.resize INTER_LINEAR).

    Pour chaque pixel de sortie (i, j), on calcule la position source
        sx = (j + 0.5) * w / new_w - 0.5     sy = (i + 0.5) * h / new_h - 0.5
    puis on melange les 4 pixels voisins avec des poids lineaires.
    """
    h, w = img.shape[:2]
    new_w, new_h = max(1, int(new_w)), max(1, int(new_h))

    if (new_w, new_h) == (w, h):
        return img.copy()

    sx = np.clip((np.arange(new_w) + 0.5) * w / new_w - 0.5, 0, w - 1)
    sy = np.clip((np.arange(new_h) + 0.5) * h / new_h - 0.5, 0, h - 1)

    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (sx - x0).astype(np.float32)[None, :, None]
    wy = (sy - y0).astype(np.float32)[:, None, None]

    src = img.astype(np.float32)
    rows0 = src[y0]                      # (new_h, w, 3)
    rows1 = src[y1]
    top = rows0[:, x0] * (1.0 - wx) + rows0[:, x1] * wx
    bottom = rows1[:, x0] * (1.0 - wx) + rows1[:, x1] * wx
    out = top * (1.0 - wy) + bottom * wy

    return np.clip(np.round(out), 0, 255).astype(np.uint8)
