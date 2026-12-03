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

from .draw_ops import capsule_region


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
        self.alpha = np.zeros((self.height, self.width), dtype=bool)
        self.bbox = None                  # zone touchee (x0, y0, x1, y1)

    def _apply(self, x0, y0, x1, y1, radius, color, erase):
        """Applique un segment epais sur les tableaux color / alpha."""
        region = capsule_region(self.width, self.height, x0, y0, x1, y1, radius)
        if region is None:
            return
        bx0, by0, bx1, by1, mask = region

        if erase:
            self.alpha[by0:by1, bx0:bx1][mask] = False
        else:
            self.color[by0:by1, bx0:bx1][mask] = color
            self.alpha[by0:by1, bx0:bx1][mask] = True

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
        """Copie les traits sur 'target' (image BGR de meme taille)."""
        if self.bbox is None:
            return
        x0, y0, x1, y1 = self.bbox
        m = self.alpha[y0:y1, x0:x1]
        target[y0:y1, x0:x1][m] = self.color[y0:y1, x0:x1][m]
