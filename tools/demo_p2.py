"""
demo_p2.py - Demonstration de P2 : calibration, homographie, transformation.

Lancer depuis la racine du projet :
    python -m tools.demo_p2
    python -m tools.demo_p2 --rectified      (ajoute la vue "tableau redresse")

Deux fenetres, ouvertes ensemble pour comparer :
  - Camera view : image camera, contour du tableau calibre, pointeur P1
  - Board       : le tableau (1280 x 720) avec le pointeur a la position
                  calculee par l'homographie (si les deux bougent pareil,
                  la calibration est bonne)

Touche Q ou Echap : quitter.
"""

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from p1.tracker import PointerTracker                                    # noqa: E402
from p2.transformer import BoardTransformer                              # noqa: E402
from p5.draw_ops import draw_ring, draw_segment, fill_rect               # noqa: E402
from p5.ui import put_text                                                # noqa: E402
from tools.common import (                                               # noqa: E402
    BOARD_H,
    BOARD_W,
    CAMERA_WINDOW,
    BoardWindow,
    add_common_args,
    draw_camera_view,
    load_configuration,
    parse_pos,
    run_calibration,
)


class _Snap:
    """Petit objet compatible avec draw_camera_view (position tableau)."""

    def __init__(self, pos, inside):
        self._pos = pos
        self.status = "TRACKING" if inside else "OUT_OF_BOARD"

    def position(self):
        return self._pos


def board_map(pos, inside):
    """Tableau 1280 x 720 avec grille, coins et position du pointeur."""
    img = np.full((BOARD_H, BOARD_W, 3), 250, np.uint8)
    for x in range(0, BOARD_W, 160):
        fill_rect(img, x, 0, x + 2, BOARD_H, (215, 215, 215))
    for y in range(0, BOARD_H, 160):
        fill_rect(img, 0, y, BOARD_W, y + 2, (215, 215, 215))
    fill_rect(img, 0, 0, BOARD_W, 6, (60, 60, 60))
    fill_rect(img, 0, BOARD_H - 6, BOARD_W, BOARD_H, (60, 60, 60))
    fill_rect(img, 0, 0, 6, BOARD_H, (60, 60, 60))
    fill_rect(img, BOARD_W - 6, 0, BOARD_W, BOARD_H, (60, 60, 60))
    for name, x, y in (("TL (0,0)", 14, 36), ("TR", BOARD_W - 60, 36),
                       ("BL", 14, BOARD_H - 16), ("BR", BOARD_W - 60, BOARD_H - 16)):
        put_text(img, name, x, y, 0.7, (90, 90, 90), 2)
    if pos is not None:
        x, y = pos
        color = (0, 170, 0) if inside else (0, 0, 220)
        draw_segment(img, x - 40, y, x + 40, y, 1.5, color)
        draw_segment(img, x, y - 40, x, y + 40, 1.5, color)
        draw_ring(img, x, y, 16, 11, color)
        put_text(img, f"({x:.0f}, {y:.0f})", min(x + 24, BOARD_W - 190), max(y - 16, 60),
                 0.8, color, 2)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demo P2 : calibration et homographie")
    add_common_args(ap)
    ap.add_argument("--rectified", action="store_true",
                    help="afficher aussi la vue redressee (plus lent)")
    args = ap.parse_args(argv)

    cfg = load_configuration(args)
    camera_pos = parse_pos(args.camera_pos)
    board = BoardWindow(scale=args.board_scale, fullscreen=args.fullscreen,
                        pos=parse_pos(args.board_pos))
    tracker = PointerTracker(config=cfg)

    try:
        tracker.start()
        print("Camera demarree.")

        corners, image_size = run_calibration(tracker, board, camera_pos)
        if corners is None:
            print("Calibration annulee.")
            return 1

        transformer = BoardTransformer(BOARD_W, BOARD_H)
        transformer.calibrate(corners, image_size)

        print("\nCoins (TL, TR, BR, BL) :")
        for i, p in enumerate(corners):
            print(f"  {i + 1} : {p}")
        print("\nMatrice d'homographie :")
        print(transformer.get_matrix())
        print(f"\nErreur de reprojection : {transformer.verify():.2e} px")
        print("\nQ ou Echap pour quitter.")

        cv2.namedWindow(CAMERA_WINDOW)
        if camera_pos is not None:
            cv2.moveWindow(CAMERA_WINDOW, *camera_pos)

        while True:
            key = cv2.waitKeyEx(1)
            if key in (ord("q"), ord("Q"), 27):
                break

            frame = tracker.get_frame()
            state = tracker.get_pointer()
            position = state.position()

            snap, board_pos, inside = None, None, False
            if position is not None:
                try:
                    bx, by = transformer.transform(*position)
                    inside = transformer.is_inside(bx, by)
                    board_pos = (bx, by)
                    snap = _Snap(board_pos, inside)
                except ValueError:
                    pass                      # point invalide : ignore

            cv2.imshow(CAMERA_WINDOW,
                       draw_camera_view(frame, state, transformer, snap, tracker.fps))
            board.show(board_map(board_pos, inside))

            if args.rectified and frame is not None:
                warped = cv2.warpPerspective(frame, transformer.get_matrix(), (BOARD_W, BOARD_H))
                cv2.imshow("Rectified view", cv2.resize(warped, (BOARD_W // 2, BOARD_H // 2)))
    finally:
        tracker.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
