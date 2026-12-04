"""
common.py - Outils partages par demo_p2.py, demo_p3_p4.py et run_app.py.

  - add_common_args / load_configuration : options communes + config.json
  - BoardWindow       : fenetre du tableau (projecteur), reduite ou plein ecran
  - calibration_pattern : image projetee pendant la calibration
  - draw_camera_view  : fenetre CAMERA (image + coins + pointeur + mini-tableau)
  - IdentityTransformer : transformation identite pour le mode --simulate

Les chemins sont relatifs a la RACINE du projet (et non au dossier
courant), donc les scripts marchent quel que soit l'endroit d'ou on les lance.
"""

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from p1.tracker import load_config                                    # noqa: E402
from p2.calibration import BoardCalibration                          # noqa: E402
from p5.draw_ops import blend_rect, draw_segment, fill_rect, rect_outline  # noqa: E402
from p5.ui import put_text, put_text_center                           # noqa: E402

CONFIG = os.path.join(ROOT, "config.json")
BOARD_W, BOARD_H = 1280, 720

CAMERA_WINDOW = "Camera view (P1 + P2)"
BOARD_WINDOW = "Board (projected interface)"

STATUS_COLORS = {"TRACKING": (0, 200, 0), "HOLD": (0, 165, 255), "LOST": (0, 0, 255)}


# ----------------------------------------------------------------------
# Options et configuration
# ----------------------------------------------------------------------

def add_common_args(ap):
    ap.add_argument("--config", default=CONFIG, help="fichier config.json")
    ap.add_argument("--video", help="video a la place de la camera (tests)")
    ap.add_argument("--simulate", action="store_true",
                    help="sans camera : la souris sur le tableau sert de pointeur")
    ap.add_argument("--fullscreen", action="store_true",
                    help="tableau en plein ecran (a mettre sur le projecteur)")
    ap.add_argument("--board-pos", default=None, metavar="X,Y",
                    help="position de la fenetre du tableau (ex. 1920,0 pour le projecteur)")
    ap.add_argument("--camera-pos", default="0,0", metavar="X,Y",
                    help="position de la fenetre camera")
    ap.add_argument("--board-scale", type=float, default=None,
                    help="echelle d'affichage du tableau (defaut : 1.0 en fenetre et plein ecran)")
    ap.add_argument("--no-camera-view", action="store_true",
                    help="ne pas afficher la fenetre camera")
    ap.add_argument("--no-mirror", action="store_true",
                    help="desactiver camera.mirror meme si true dans config.json")
    return ap


def parse_pos(text):
    if not text:
        return None
    x, y = text.split(",")
    return int(x), int(y)


def load_configuration(args):
    """Charge config.json ; respecte camera.mirror sauf si --no-mirror est passe."""
    cfg = load_config(args.config)
    if args.video:
        cfg["camera"]["index"] = args.video

    if getattr(args, "no_mirror", False):
        cfg["camera"]["mirror"] = False
    return cfg


# ----------------------------------------------------------------------
# Fenetre du tableau
# ----------------------------------------------------------------------

class BoardWindow:
    """Fenetre qui affiche l'interface 1280 x 720 (native ou plein ecran)."""

    def __init__(self, scale=None, fullscreen=False, pos=None, name=BOARD_WINDOW):
        self.name = name
        self.fullscreen = fullscreen
        self.scale = scale if scale is not None else 1.0
        self.pos = pos

    def open(self):
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        if not self.fullscreen:
            cv2.resizeWindow(self.name, int(BOARD_W * self.scale), int(BOARD_H * self.scale))
        if self.pos is not None:
            cv2.moveWindow(self.name, *self.pos)
        if self.fullscreen:
            cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(self, image):
        """Affiche l'image (redimensionnement haute qualite seulement si scale != 1)."""
        if not self.fullscreen and abs(self.scale - 1.0) > 1e-6:
            interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_CUBIC
            image = cv2.resize(image, (int(BOARD_W * self.scale), int(BOARD_H * self.scale)),
                               interpolation=interp)
        cv2.imshow(self.name, image)

    def set_mouse(self, callback, on_left_down=None, on_left_up=None, on_right_down=None):
        """Gere deplacement et clics souris en coordonnees TABLEAU (1280 x 720)."""
        def _on_mouse(event, x, y, flags, param):
            bx, by = x / self.scale, y / self.scale
            if event == cv2.EVENT_MOUSEMOVE:
                callback(bx, by)
            elif event == cv2.EVENT_LBUTTONDOWN:
                callback(bx, by)
                if on_left_down is not None:
                    on_left_down(bx, by)
            elif event == cv2.EVENT_LBUTTONUP:
                callback(bx, by)
                if on_left_up is not None:
                    on_left_up(bx, by)
            elif event == cv2.EVENT_RBUTTONDOWN:
                callback(bx, by)
                if on_right_down is not None:
                    on_right_down(bx, by)
        cv2.setMouseCallback(self.name, _on_mouse)

    def close(self):
        try:
            cv2.destroyWindow(self.name)
        except cv2.error:
            pass


def calibration_pattern(width=BOARD_W, height=BOARD_H):
    """
    Image projetee pendant la calibration : fond blanc, cadre noir, 4 coins
    marques. La camera voit clairement la ZONE PROJETEE, dont on clique
    les 4 coins (c'est elle qui correspond au repere 1280 x 720).
    """
    img = np.full((height, width, 3), 255, np.uint8)
    rect_outline(img, 0, 0, width, height, (20, 20, 20), 16)
    size = 70
    corners = [("TL", 0, 0), ("TR", width - size, 0),
               ("BR", width - size, height - size), ("BL", 0, height - size)]
    for name, x, y in corners:
        fill_rect(img, x, y, x + size, y + size, (60, 60, 220))
        put_text_center(img, name, (x, y, x + size, y + size), 0.9, (255, 255, 255), 2)
    put_text_center(img, "CALIBRATION", (0, 250, width, 330), 1.8, (40, 40, 40), 4)
    put_text_center(img, "In the Camera window, click the 4 corners of this projected area",
                    (0, 340, width, 390), 0.9, (60, 60, 60), 2)
    put_text_center(img, "(the red squares). Order does not matter. Q = quit.",
                    (0, 390, width, 440), 0.9, (60, 60, 60), 2)
    return img


class IdentityTransformer:
    """Transformation identite (mode --simulate : pas de camera)."""

    def __init__(self, width=BOARD_W, height=BOARD_H):
        self.w, self.h = width, height

    def transform_clamped(self, x, y):
        inside = (0.0 <= x < self.w) and (0.0 <= y < self.h)
        return (max(0.0, min(self.w - 1.0, float(x))),
                max(0.0, min(self.h - 1.0, float(y))), inside)


# ----------------------------------------------------------------------
# Fenetre camera
# ----------------------------------------------------------------------

def draw_camera_view(frame, state=None, transformer=None, snapshot=None, fps=0.0):
    """
    Image de la fenetre CAMERA :
      - image de la camera
      - contour du tableau calibre (coins TL, TR, BR, BL)
      - pointeur detecte par P1 (position brute et lissee)
      - texte : etat, coordonnees camera, coordonnees tableau, FPS
      - mini-tableau (en bas a droite) montrant ou le pointeur tombe sur le tableau
    """
    if frame is None:
        out = np.zeros((480, 640, 3), np.uint8)
        put_text(out, "No camera image", 20, 40, 0.8, (0, 0, 255), 2)
        return out

    out = frame.copy()
    h, w = out.shape[:2]

    # Contour du tableau calibre
    pts = getattr(transformer, "camera_points", None)
    if pts is not None:
        cv2.polylines(out, [np.asarray(pts, np.int32)], True, (255, 200, 0), 2)
        for name, (x, y) in zip(("TL", "TR", "BR", "BL"), pts):
            put_text(out, name, int(x) + 6, int(y) - 6, 0.55, (255, 200, 0), 2)

    # Pointeur P1
    lines = []
    if state is not None:
        color = STATUS_COLORS.get(state.status, (255, 255, 255))
        if state.detected:
            cv2.circle(out, (int(state.raw_x), int(state.raw_y)), 3, (0, 0, 255), -1)
        if state.valid:
            cv2.drawMarker(out, (int(state.x), int(state.y)), color, cv2.MARKER_CROSS, 24, 2)
            lines.append((f"P1 {state.status}  camera=({state.x:.0f}, {state.y:.0f})", color))
        else:
            lines.append((f"P1 {state.status}", color))

    # Coordonnees tableau (P2 + P4)
    board_pos = None
    if snapshot is not None:
        board_pos = snapshot.position()
        if board_pos is not None:
            lines.append((f"P4 {snapshot.status}  board=({board_pos[0]:.0f}, {board_pos[1]:.0f})",
                          (255, 255, 255)))
        else:
            lines.append((f"P4 {snapshot.status}", (0, 120, 255)))
    if fps:
        lines.append((f"FPS {fps:.0f}   {w}x{h}", (200, 200, 200)))

    if lines:                                   # bandeau sombre semi-transparent derriere le texte
        blend_rect(out, 0, 0, 380, 8 + 22 * len(lines), (0, 0, 0), 0.55)
    y = 22
    for text, color in lines:
        put_text(out, text, 10, y, 0.55, color, 1)
        y += 22

    # Mini-tableau : meme position, vue "tableau"
    mw, mh = 224, 126
    x0, y0 = w - mw - 10, h - mh - 10
    fill_rect(out, x0, y0, x0 + mw, y0 + mh, (245, 245, 245))
    rect_outline(out, x0, y0, x0 + mw, y0 + mh, (60, 60, 60), 2)
    put_text(out, "Board", x0 + 6, y0 + 16, 0.45, (60, 60, 60), 1)
    if board_pos is not None:
        px = x0 + board_pos[0] / BOARD_W * mw
        py = y0 + board_pos[1] / BOARD_H * mh
        draw_segment(out, px, py, px, py, 5, (0, 160, 0))

    return out


# ----------------------------------------------------------------------
# Calibration avec la mire projetee
# ----------------------------------------------------------------------

def run_calibration(tracker, board, camera_pos=None):
    """
    Affiche la mire sur le tableau puis laisse cliquer les 4 coins dans la
    fenetre camera. Retourne (coins ordonnes, taille de l'image) ou
    (None, None) si l'utilisateur quitte.
    """
    board.open()
    board.show(calibration_pattern())

    calibration = BoardCalibration()
    cv2.namedWindow(calibration.window_name)      # cree d'avance pour pouvoir le placer
    if camera_pos is not None:
        cv2.moveWindow(calibration.window_name, *camera_pos)

    corners = calibration.select_corners(tracker)
    return corners, calibration.image_size
