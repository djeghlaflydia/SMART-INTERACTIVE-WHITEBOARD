"""
layers.py - Calque de dessin (P5) : traits, gomme, annulation.

Un calque contient :
  - color : image BGR des traits
  - alpha : masque bool (True = un trait est present sur ce pixel)
  - strokes : liste des traits (points, couleur, rayon, gomme ou non)

Garder la liste des traits permet d'ANNULER (undo) le dernier trait :
on efface le calque puis on rejoue tous les traits restants.
"""

import numpy as np


def _capsule_aa(width, height, x0, y0, x1, y1, radius):
    """Zone et couverture anti-aliasee (0..1) d'un segment epais."""
    bx0 = max(0, int(np.floor(min(x0, x1) - radius)) - 1)
    by0 = max(0, int(np.floor(min(y0, y1) - radius)) - 1)
    bx1 = min(width, int(np.ceil(max(x0, x1) + radius)) + 2)
    by1 = min(height, int(np.ceil(max(y0, y1) + radius)) + 2)
    if bx1 <= bx0 or by1 <= by0:
        return None

    xs = (np.arange(bx0, bx1, dtype=np.float32) + 0.5)[None, :]
    ys = (np.arange(by0, by1, dtype=np.float32) + 0.5)[:, None]
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 < 1e-9 else np.clip(((xs - x0) * dx + (ys - y0) * dy) / l2, 0.0, 1.0)
    dist = np.sqrt((xs - (x0 + t * dx)) ** 2 + (ys - (y0 + t * dy)) ** 2) - radius
    cov = np.clip(0.5 - dist, 0.0, 1.0)
    return bx0, by0, bx1, by1, cov


class DrawingLayer:

    def __init__(self, width, height):
        self.width = int(width)
        self.height = int(height)
        self.strokes = []
        self._current = None
        self._clear_pixels()

    # ------------------------------------------------------------------
    def _clear_pixels(self):
        self.color = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.alpha = np.zeros((self.height, self.width), dtype=np.float32)
        self.bbox = None                  # zone touchee (x0, y0, x1, y1)

    def _apply(self, x0, y0, x1, y1, radius, color, erase):
        """Applique un segment epais anti-aliase sur color / alpha."""
        region = _capsule_aa(self.width, self.height, x0, y0, x1, y1, radius)
        if region is None:
            return
        bx0, by0, bx1, by1, cov = region
        if not np.any(cov > 0.0):
            return

        a_dst = self.alpha[by0:by1, bx0:bx1]
        if erase:
            a_dst *= (1.0 - cov)
        else:
            c_dst = self.color[by0:by1, bx0:bx1].astype(np.float32)
            c_src = np.array(color, dtype=np.float32)
            inv = 1.0 - cov
            new_a = cov + a_dst * inv
            safe_a = np.maximum(new_a, 1e-6)[..., None]
            out_c = (c_src * cov[..., None] + c_dst * (a_dst * inv)[..., None]) / safe_a
            mask = cov > 0.0
            c_dst[mask] = out_c[mask]
            self.color[by0:by1, bx0:bx1] = np.clip(c_dst + 0.5, 0, 255).astype(np.uint8)
            a_dst[:] = new_a

        if self.bbox is None:
            self.bbox = [bx0, by0, bx1, by1]
        else:
            self.bbox = [min(self.bbox[0], bx0), min(self.bbox[1], by0),
                         max(self.bbox[2], bx1), max(self.bbox[3], by1)]

    # ------------------------------------------------------------------
    # Traits
    # ------------------------------------------------------------------
    def begin_stroke(self, x, y, color, radius, erase=False):
        """Commence un trait (un point est dessine tout de suite)."""
        stroke = {
            "points": [(float(x), float(y))],
            "color": tuple(int(c) for c in color),
            "radius": float(radius),
            "erase": bool(erase),
        }
        self.strokes.append(stroke)
        self._current = stroke
        self._apply(x, y, x, y, radius, color, erase)

    def extend_stroke(self, x, y):
        """Prolonge le trait en cours jusqu'a (x, y)."""
        s = self._current
        if s is None:
            return
        px, py = s["points"][-1]
        s["points"].append((float(x), float(y)))
        self._apply(px, py, x, y, s["radius"], s["color"], s["erase"])

    def end_stroke(self):
        self._current = None

    @property
    def drawing(self):
        return self._current is not None

    # ------------------------------------------------------------------
    def undo(self):
        """Annule le dernier trait. Retourne True si quelque chose a change."""
        if not self.strokes:
            return False
        self._current = None
        self.strokes.pop()
        self._clear_pixels()
        for s in self.strokes:
            pts = s["points"]
            self._apply(pts[0][0], pts[0][1], pts[0][0], pts[0][1],
                        s["radius"], s["color"], s["erase"])
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                self._apply(ax, ay, bx, by, s["radius"], s["color"], s["erase"])
        return True

    def clear(self):
        self._current = None
        self.strokes = []
        self._clear_pixels()

    def is_empty(self):
        return not self.strokes

    # ------------------------------------------------------------------
    def composite_onto(self, target):
        """Copie les traits anti-aliases sur 'target' (image BGR de meme taille)."""
        if self.bbox is None:
            return
        x0, y0, x1, y1 = self.bbox
        a = self.alpha[y0:y1, x0:x1][..., None]
        if not np.any(a > 0.0):
            return
        dst = target[y0:y1, x0:x1].astype(np.float32)
        src = self.color[y0:y1, x0:x1].astype(np.float32)
        target[y0:y1, x0:x1] = np.clip(dst * (1.0 - a) + src * a + 0.5, 0, 255).astype(np.uint8)
