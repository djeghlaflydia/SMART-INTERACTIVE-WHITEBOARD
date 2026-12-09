"""
run_app.py - APPLICATION COMPLETE : P1 + P2 + P3 + P4 + P5.

Lancer depuis la racine du projet :

    python -m tools.run_app                      # camera reelle
    python -m tools.run_app --simulate           # sans camera (la souris = le pointeur)
    python -m tools.run_app --fullscreen --board-pos 1920,0 --board-scale 1
                                                 # tableau en plein ecran sur le projecteur

Deux fenetres s'ouvrent EN MEME TEMPS pour pouvoir comparer :
  - "Camera view"  : l'image de la camera, le tableau calibre, le pointeur,
                     les coordonnees camera / tableau et un mini-tableau
  - "Board"        : l'interface projetee (P5) avec le pointeur

Deroulement :
  1. le tableau affiche une mire de calibration (zone projetee + 4 coins)
  2. cliquez les 4 coins de cette zone dans la fenetre camera (ordre libre)
  3. l'interface s'affiche ; NEXT = clic gauche, PREVIOUS = clic droit

Touches : Q ou Echap = quitter. (L en mode --simulate : simule une perte du pointeur.)
"""

import argparse
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from p1.tracker import PointerTracker                                    # noqa: E402
from p2.transformer import BoardTransformer                              # noqa: E402
from p3.remote import CODES_NEXT, RemoteController                       # noqa: E402
from p4 import InteractionManager, UIZoneManager                         # noqa: E402
from p5 import WhiteboardApp                                             # noqa: E402
from tools.common import (                                               # noqa: E402
    BOARD_H,
    BOARD_W,
    CAMERA_WINDOW,
    BoardWindow,
    IdentityTransformer,
    add_common_args,
    draw_camera_view,
    load_configuration,
    parse_pos,
    run_calibration,
)

QUIT_KEYS = (ord("q"), ord("Q"), 27)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Smart Interactive Whiteboard (P1 a P5)")
    add_common_args(ap)
    ap.add_argument("--images", default=os.path.join(ROOT, "assets", "images"),
                    help="dossier d'images pour l'ecran Images (sinon images generees)")
    args = ap.parse_args(argv)

    cfg = load_configuration(args)
    camera_pos = parse_pos(args.camera_pos)
    board = BoardWindow(scale=args.board_scale, fullscreen=args.fullscreen,
                        pos=parse_pos(args.board_pos))

    zones = UIZoneManager()
    app = WhiteboardApp(zones, images_dir=args.images)

    tracker = None
    sim = {"pos": (BOARD_W / 2, BOARD_H / 2), "lost": False}

    try:
        # ---------------- 1. Camera + calibration ----------------
        if args.simulate:
            transformer = IdentityTransformer()
            board.open()
            board.set_mouse(
                lambda x, y: sim.update(pos=(x, y)),
                on_left_down=lambda x, y: (sim.update(pos=(x, y)), app.handle_pointer_down(x, y)),
                on_left_up=lambda x, y: app.handle_pointer_up(x, y),
                on_right_down=lambda x, y: (sim.update(pos=(x, y)),
                                            manager.step((x, y), key_code=ord("p"))),
            )
        else:
            tracker = PointerTracker(config=cfg).start()
            print("Camera demarree.")
            corners, image_size = run_calibration(tracker, board, camera_pos)
            if corners is None:
                print("Calibration annulee.")
                return 1
            transformer = BoardTransformer(BOARD_W, BOARD_H)
            transformer.calibrate(corners, image_size)
            print("Calibration terminee. Erreur de reprojection : "
                  f"{transformer.verify():.2e} px")

        # ---------------- 2. P3 + P4 + P5 ----------------
        remote = RemoteController.from_config(args.config)
        manager = InteractionManager.from_config(
            board_transformer=transformer,
            config_path=args.config,
            remote_controller=remote,
            ui_zones=zones,
        )
        manager.on_event(app.handle_event)

        show_camera = tracker is not None and not args.no_camera_view
        if show_camera:
            cv2.namedWindow(CAMERA_WINDOW)
            if camera_pos is not None:
                cv2.moveWindow(CAMERA_WINDOW, *camera_pos)

        print("\nInterface prete. NEXT = clic gauche, PREVIOUS = clic droit. Q = quitter.")

        # ---------------- 3. Boucle principale ----------------
        while True:
            key = cv2.waitKeyEx(1)
            if key in QUIT_KEYS:
                break

            if args.simulate:
                if key in (ord("l"), ord("L")):
                    sim["lost"] = not sim["lost"]
                pointer = None if sim["lost"] else sim["pos"]
                state = None
            else:
                state = tracker.get_pointer()
                pointer = state

            step_key = key
            can_hold_draw = (
                app.screen == "draw"
                or (app.screen == "lesson" and len(app.pages) > 0)
                or (app.screen == "images" and len(app.images) > 0 and app.img_tool_mode == "draw")
            )
            if (key in CODES_NEXT and can_hold_draw
                    and app.popup is None and app.file_browser is None):
                snap_now = manager.update_pointer(pointer)
                pos_now = snap_now.position()
                if pos_now is not None:
                    z = zones.hit_test(pos_now[0], pos_now[1])
                    if z is not None and z.zone_id == "canvas":
                        if app.pen_down:
                            app.on_hold_keepalive(timeout=0.22)
                        else:
                            app.pen_press(pos_now[0], pos_now[1], timeout=0.50)
                        step_key = -1

            snapshot, _ = manager.step(pointer, key_code=step_key)
            app.update(snapshot)

            board.show(app.render(snapshot))
            if show_camera:
                cv2.imshow(CAMERA_WINDOW,
                           draw_camera_view(tracker.get_frame(), state, transformer,
                                            snapshot, tracker.fps))
    finally:
        if tracker is not None:
            tracker.stop()
        cv2.destroyAllWindows()
        print("Statistiques P4 :", manager.get_stats() if "manager" in locals() else {})
    return 0


if __name__ == "__main__":
    sys.exit(main())
