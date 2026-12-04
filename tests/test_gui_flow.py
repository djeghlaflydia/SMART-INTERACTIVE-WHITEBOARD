"""
test_gui_flow.py - Test de bout en bout avec de VRAIES fenetres OpenCV
mais une camera SIMULEE (aucun materiel necessaire).

    python -m tests.test_gui_flow                 (sur un PC avec ecran)
    xvfb-run -a python -m tests.test_gui_flow     (Linux sans ecran)

Le test :
  1. lance tools.run_app (calibration par 4 clics simules sur la mire)
  2. verifie que les fenetres CAMERA et TABLEAU sont ouvertes EN MEME TEMPS
  3. pilote le pointeur et la telecommande : menu -> dessin -> trait -> retour
"""

import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tools.run_app as run_app                                     # noqa: E402
from p1.stabilizer import PointerState                              # noqa: E402
from p2.homography import compute_homography, apply_homography      # noqa: E402
from tools.common import BOARD_H, BOARD_W, CAMERA_WINDOW, BOARD_WINDOW  # noqa: E402

# Zone projetee vue par la camera (quadrilatere en perspective)
QUAD = np.array([[120, 90], [520, 70], [560, 400], [90, 410]], dtype=np.float64)
BOARD_CORNERS = np.array([[0, 0], [BOARD_W - 1, 0], [BOARD_W - 1, BOARD_H - 1],
                          [0, BOARD_H - 1]], dtype=np.float64)
H_BOARD_TO_CAM = compute_homography(BOARD_CORNERS, QUAD)


class FakeTracker:
    """Remplace PointerTracker : image synthetique + pointeur pilotable."""

    def __init__(self, config=None, **_):
        self.fps = 30.0
        self.board_target = (BOARD_W / 2, BOARD_H / 2)

    def start(self):
        return self

    def stop(self):
        pass

    def get_frame(self):
        frame = np.full((480, 640, 3), 70, np.uint8)
        cv2.fillConvexPoly(frame, QUAD.astype(np.int32), (255, 255, 255))
        return frame

    def get_pointer(self):
        x, y = apply_homography(H_BOARD_TO_CAM, *self.board_target)
        return PointerState(valid=True, detected=True, status="TRACKING", x=x, y=y,
                            raw_x=x, raw_y=y, frame_size=(640, 480))


def visible(name):
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def main():
    tracker_holder, app_holder = {}, {}
    callbacks = {}
    log = []

    class SpyTracker(FakeTracker):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            tracker_holder["t"] = self

    real_app_cls = run_app.WhiteboardApp

    def spy_app(*a, **k):
        app_holder["a"] = real_app_cls(*a, **k)
        return app_holder["a"]

    run_app.PointerTracker = SpyTracker
    run_app.WhiteboardApp = spy_app

    # ---- capture des callbacks souris (pour simuler les 4 clics) ----
    real_set_mouse = cv2.setMouseCallback

    def set_mouse(name, cb, *a):
        callbacks[name] = cb
        return real_set_mouse(name, cb, *a)

    cv2.setMouseCallback = set_mouse

    # ---- pendant la calibration : cv2.waitKey injecte les clics ----
    clicks = [tuple(p) for p in QUAD[[2, 0, 3, 1]]]       # ordre melange expres
    real_waitkey = cv2.waitKey

    def wait_key(ms=0):
        cb = callbacks.get("P2 - Calibration")
        if cb is not None and clicks:
            x, y = clicks.pop(0)
            cb(cv2.EVENT_LBUTTONDOWN, int(x), int(y), 0, None)
        return real_waitkey(1)

    cv2.waitKey = wait_key

    # ---- boucle principale : waitKeyEx suit un scenario ----
    step = {"i": 0}

    def point(bx, by):
        tracker_holder["t"].board_target = (bx, by)

    def scenario(i):
        app = app_holder["a"]
        if i == 3:
            log.append(("windows", visible(CAMERA_WINDOW), visible(BOARD_WINDOW)))
        if i == 5:
            point(240, 260)                                   # tuile "Draw"
        if i == 8:
            return ord("n")                                   # NEXT = clic gauche
        if i == 10:
            log.append(("screen_after_click", app.screen))
            point(300, 300)
        if i == 12:
            return ord("n")                                   # debut maintien actif
        if 13 <= i <= 40:
            point(300 + 12 * (i - 13), 300 + 4 * (i - 13))
            if i % 3 == 0:
                return ord("n")                               # bouton maintenu
        if i == 55:
            # Relachement : apres timeout, le stylo s'est releve tout seul
            log.append(("strokes", len(app.draw_layer.strokes),
                        int(app.draw_layer.alpha.sum())))
            point(70, 28)                                     # bouton Home
        if i == 57:
            return ord("n")
        if i == 59:
            log.append(("screen_end", app.screen))
            log.append(("windows_end", visible(CAMERA_WINDOW), visible(BOARD_WINDOW)))
            return ord("q")
        return -1

    def wait_key_ex(ms=1):
        real_waitkey(1)
        step["i"] += 1
        k = scenario(step["i"])
        if step["i"] in (8, 57):
            time.sleep(0.25)                                  # > anti-rebond de P3
        elif step["i"] == 41:
            time.sleep(0.30)                                  # > timeout maintien actif
        return k

    cv2.waitKeyEx = wait_key_ex

    code = run_app.main(["--board-scale", "0.5"])
    d = {entry[0]: entry[1:] for entry in log}
    print("journal :", d)

    assert code == 0
    assert d["windows"] == (True, True), "les 2 fenetres doivent etre ouvertes ensemble"
    assert d["windows_end"] == (True, True)
    assert d["screen_after_click"] == ("draw",), d["screen_after_click"]
    strokes, ink = d["strokes"]
    assert strokes == 1 and ink > 800, (strokes, ink)
    assert d["screen_end"] == ("menu",)
    print("OK  calibration (clics melanges), 2 fenetres ouvertes ensemble, "
          "menu -> dessin -> trait -> Home")


if __name__ == "__main__":
    main()
