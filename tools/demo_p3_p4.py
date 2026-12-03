"""
demo_p3_p4.py - Demonstration integree P1 + P2 + P3 + P4 (tableau 1280x720).

Lancer depuis la racine du projet :
    python -m tools.demo_p3_p4                 # camera reelle
    python -m tools.demo_p3_p4 --simulate      # sans camera (souris = pointeur)

Deux fenetres s'ouvrent EN MEME TEMPS :
  - "Camera view" : image camera, tableau calibre, pointeur, coordonnees
  - "Board"       : la mini-application de test (palette, gomme, effacer)

Controles :
  - NEXT (ou touche n)     : CLIC GAUCHE (bouton ou dessin)
  - PREVIOUS (ou touche p) : CLIC DROIT  (couleur suivante)
  - touche c               : effacer le tableau
  - touche l (--simulate)  : simuler une perte du pointeur
  - Q ou Echap             : quitter
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from p1.tracker import PointerTracker                                    # noqa: E402
from p2.transformer import BoardTransformer                              # noqa: E402
from p3.remote import RemoteController                                   # noqa: E402
from p4 import ClickType, InteractionManager, PointerStatus, UIZone, UIZoneManager  # noqa: E402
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

TOOLBAR_H = 70

PALETTE = [
    ("btn_blue", "Bleu", (230, 130, 30)),
    ("btn_green", "Vert", (60, 190, 75)),
    ("btn_orange", "Orange", (30, 140, 255)),
    ("btn_purple", "Violet", (200, 80, 180)),
]


def build_ui_zones(state):
    """Enregistre les boutons de la barre d'outils dans UIZoneManager (P4)."""
    zones = UIZoneManager()
    x_cursor = 20

    for idx, (zid, label, bgr) in enumerate(PALETTE):
        def make_color_cb(color_idx, color_name):
            def _cb(event):
                if event.click_type == ClickType.LEFT:
                    state["color_idx"] = color_idx
                    state["eraser"] = False
                    state["status_msg"] = f"Couleur selectionnee : {color_name}"
            return _cb

        zones.add_zone(UIZone(zone_id=zid, x=x_cursor, y=12, width=110, height=46,
                              label=label, z_index=10,
                              on_click=make_color_cb(idx, label)))
        x_cursor += 125

    def on_eraser(event):
        if event.click_type == ClickType.LEFT:
            state["eraser"] = not state["eraser"]
            state["status_msg"] = "Mode Gomme" if state["eraser"] else "Mode Dessin"

    zones.add_zone(UIZone(zone_id="btn_eraser", x=x_cursor, y=12, width=120, height=46,
                          label="Gomme", z_index=10, on_click=on_eraser))
    x_cursor += 135

    def on_clear(event):
        if event.click_type == ClickType.LEFT:
            state["canvas"][TOOLBAR_H:, :] = 250
            state["last_draw_pt"] = None
            state["status_msg"] = "Tableau efface !"

    zones.add_zone(UIZone(zone_id="btn_clear", x=x_cursor, y=12, width=120, height=46,
                          label="Effacer", z_index=10, on_click=on_clear))

    def on_canvas_click(event):
        bx, by = int(event.x), int(event.y)
        if event.click_type == ClickType.LEFT:
            if state["eraser"]:
                cv2.circle(state["canvas"], (bx, by), 22, (250, 250, 250), -1)
                state["status_msg"] = f"Gomme appliquee en ({bx}, {by})"
            else:
                color = PALETTE[state["color_idx"]][2]
                prev = state["last_draw_pt"]
                if prev is not None and (abs(prev[0] - bx) + abs(prev[1] - by)) < 160:
                    cv2.line(state["canvas"], prev, (bx, by), color, 6)
                else:
                    cv2.circle(state["canvas"], (bx, by), 7, color, -1)
                state["last_draw_pt"] = (bx, by)
                state["status_msg"] = f"Clic Gauche (NEXT) en ({bx}, {by})"
        elif event.click_type == ClickType.RIGHT:
            state["color_idx"] = (state["color_idx"] + 1) % len(PALETTE)
            state["eraser"] = False
            state["last_draw_pt"] = None
            state["status_msg"] = f"Clic Droit (PREV) -> Couleur: {PALETTE[state['color_idx']][1]}"

    zones.add_zone(UIZone(zone_id="canvas_area", x=0, y=TOOLBAR_H, width=BOARD_W,
                          height=BOARD_H - TOOLBAR_H, label="Canvas", z_index=1,
                          on_click=on_canvas_click))
    return zones


def render_frame(state, snapshot, ripples):
    """Construit l'image 1280x720 avec barre d'outils, curseur et feedback clics."""
    frame = state["canvas"].copy()
    cv2.rectangle(frame, (0, 0), (BOARD_W, TOOLBAR_H), (40, 44, 52), -1)

    for idx, (zid, label, bgr) in enumerate(PALETTE):
        zone = next(z for z in state["zones"].zones() if z.zone_id == zid)
        x0, y0 = int(zone.x), int(zone.y)
        x1, y1 = int(zone.x + zone.width), int(zone.y + zone.height)
        cv2.rectangle(frame, (x0, y0), (x1, y1), bgr, -1)
        if not state["eraser"] and state["color_idx"] == idx:
            cv2.rectangle(frame, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (255, 255, 255), 3)
        cv2.putText(frame, label, (x0 + 14, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    for zid, active in [("btn_eraser", state["eraser"]), ("btn_clear", False)]:
        zone = next(z for z in state["zones"].zones() if z.zone_id == zid)
        x0, y0 = int(zone.x), int(zone.y)
        x1, y1 = int(zone.x + zone.width), int(zone.y + zone.height)
        fill = (120, 130, 150) if active else (70, 75, 88)
        cv2.rectangle(frame, (x0, y0), (x1, y1), fill, -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (180, 185, 195), 1)
        cv2.putText(frame, zone.label, (x0 + 16, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    hud_text = f"{snapshot.status} | {state['status_msg']}"
    cv2.putText(frame, hud_text[:58], (710, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 230, 240), 1)

    now = time.time()
    ripples[:] = [r for r in ripples if now - r["t"] < 0.45]
    for r in ripples:
        radius = int(10 + (now - r["t"]) * 70)
        col = (60, 210, 90) if r["type"] == ClickType.LEFT else (40, 160, 255)
        cv2.circle(frame, (int(r["x"]), int(r["y"])), radius, col, 2)

    pos = snapshot.position()
    if pos is not None:
        px, py = int(pos[0]), int(pos[1])
        if snapshot.status == PointerStatus.TRACKING:
            c_col = (0, 180, 0)
        elif snapshot.status == PointerStatus.HOLD:
            c_col = (0, 180, 255)
        else:
            c_col = (0, 120, 255)
        cv2.circle(frame, (px, py), 10, c_col, 2)
        cv2.circle(frame, (px, py), 3, c_col, -1)
    elif snapshot.last_valid_x is not None:
        px, py = int(snapshot.last_valid_x), int(snapshot.last_valid_y)
        cv2.drawMarker(frame, (px, py), (0, 0, 220), cv2.MARKER_CROSS, 18, 2)
    return frame


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demo integree P1 + P2 + P3 + P4")
    add_common_args(ap)
    args = ap.parse_args(argv)

    cfg = load_configuration(args)
    camera_pos = parse_pos(args.camera_pos)
    board = BoardWindow(scale=args.board_scale, fullscreen=args.fullscreen,
                        pos=parse_pos(args.board_pos))

    state = {
        "canvas": np.full((BOARD_H, BOARD_W, 3), 250, dtype=np.uint8),
        "color_idx": 0, "eraser": False, "last_draw_pt": None,
        "status_msg": "Pret (NEXT=Clic Gauche, PREV=Clic Droit)",
    }
    zones = build_ui_zones(state)
    state["zones"] = zones
    ripples = []
    sim = {"pos": (BOARD_W / 2, BOARD_H / 2), "lost": False}
    tracker = None
    manager = None

    try:
        if args.simulate:
            transformer = IdentityTransformer()
            board.open()
            board.set_mouse(lambda x, y: sim.update(pos=(x, y)))
        else:
            tracker = PointerTracker(config=cfg).start()
            print("Camera demarree.")
            corners, image_size = run_calibration(tracker, board, camera_pos)
            if corners is None:
                print("Calibration annulee.")
                return 1
            transformer = BoardTransformer(BOARD_W, BOARD_H)
            transformer.calibrate(corners, image_size)
            print(f"Calibration terminee (erreur de reprojection {transformer.verify():.2e} px).")

        remote = RemoteController.from_config(args.config)
        manager = InteractionManager.from_config(
            board_transformer=transformer, config_path=args.config,
            remote_controller=remote, ui_zones=zones)
        manager.on_event(lambda ev: ripples.append(
            {"x": ev.x, "y": ev.y, "type": ev.click_type, "t": time.time()}))

        show_camera = tracker is not None and not args.no_camera_view
        if show_camera:
            cv2.namedWindow(CAMERA_WINDOW)
            if camera_pos is not None:
                cv2.moveWindow(CAMERA_WINDOW, *camera_pos)

        while True:
            key = cv2.waitKeyEx(1)
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C")):
                state["canvas"][TOOLBAR_H:, :] = 250
                state["last_draw_pt"] = None
                state["status_msg"] = "Tableau efface !"
                key = -1
            if args.simulate and key in (ord("l"), ord("L")):
                sim["lost"] = not sim["lost"]
                state["status_msg"] = "Pointeur SIMULE PERDU" if sim["lost"] else "Pointeur retabli"
                key = -1

            if args.simulate:
                pointer, pstate = (None if sim["lost"] else sim["pos"]), None
            else:
                pstate = tracker.get_pointer()
                pointer = pstate

            snapshot, _ = manager.step(pointer, key_code=key)

            board.show(render_frame(state, snapshot, ripples))
            if show_camera:
                cv2.imshow(CAMERA_WINDOW,
                           draw_camera_view(tracker.get_frame(), pstate, transformer,
                                            snapshot, tracker.fps))
    finally:
        if tracker is not None:
            tracker.stop()
        cv2.destroyAllWindows()
        if manager is not None:
            print("Statistiques P4 :", manager.get_stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
