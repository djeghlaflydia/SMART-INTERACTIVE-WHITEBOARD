"""
app.py - Module P5 : interface graphique de l'Interactive Whiteboard.

P5 NE LIT NI LA CAMERA NI LA TELECOMMANDE : il recoit seulement
  - le PointerSnapshot de P4 (position du pointeur sur le tableau) -> update()
  - les InteractionEvent de P4 (clic gauche / clic droit)          -> handle_event()
et retourne l'image 1280 x 720 a afficher / projeter                -> render().

Branchement (voir tools/run_app.py) :

    zones = UIZoneManager()
    app = WhiteboardApp(zones)
    manager = InteractionManager.from_config(..., ui_zones=zones)
    manager.on_event(app.handle_event)
    ...
    snapshot, _ = manager.step(pointer_state, key_code=key)
    app.update(snapshot)
    image = app.render(snapshot)

Ecrans :
  menu (menu principal) -> draw | images | lesson | objects | help
  Chaque ecran a une barre d'outils (sous-menu) ; "Color" et "Size" ouvrent
  un second niveau (palette / epaisseurs).

Boutons de la telecommande :
  NEXT     = clic GAUCHE : activer un bouton, demarrer / arreter le stylo,
             zoomer, saisir / deposer un objet
  PREVIOUS = clic DROIT  : arreter le stylo / annuler, dezoomer,
             page precedente, reposer l'objet, retour
"""

import math
import os
import subprocess
import time
import traceback

import cv2
import numpy as np

from p4.events import ClickType, PointerStatus
from p4.ui_regions import UIZone

from .content import (
    DOC_EXTENSIONS,
    IMAGE_EXTENSIONS,
    load_document_pages,
    load_documents_from_folder,
    load_images,
    load_single_image,
)
from .draw_ops import (
    blend_rect,
    dot_grid,
    draw_ring,
    draw_segment,
    fill_disc,
    fill_polygon_convex,
    fill_rect,
    fill_round_rect,
    line_aa,
    resize_bilinear,
    ring_aa,
    round_rect_outline,
    shadow_round_rect,
    vertical_gradient,
)
from .layers import DrawingLayer
from .ui import (
    AMBER,
    BG,
    BLUE,
    BORDER,
    CARD,
    FONT_SCRIPT,
    INK,
    INK_DIM,
    NAVY,
    PASTEL_BLUE,
    PASTEL_PINK,
    PASTEL_PURPLE,
    PASTEL_WHITE,
    PASTEL_YELLOW,
    PURPLE,
    RED,
    WHITE,
    Button,
    draw_button,
    draw_card,
    draw_icon,
    draw_tile_static,
    put_text,
    put_text_center,
    text_size,
)

# ----------------------------------------------------------------------
# Geometrie de l'ecran (repere tableau : 1280 x 720)
# ----------------------------------------------------------------------
W, H = 1280, 720
TOP_H = 56                     # barre du haut (Home / titre / Reset)
SUB_H = 56                     # barre d'outils de l'ecran (sous-menu)
BOT_H = 34                     # barre d'aide en bas
Y0 = TOP_H + SUB_H             # debut de la zone de contenu
CW = W
CH = H - Y0 - BOT_H            # hauteur de la zone de contenu
SUB_Y = TOP_H + 8              # y des boutons de la barre d'outils
BTN_H = 40

TOOL_SCREENS = ("draw", "images", "lesson", "objects")

# Barre de navigation en haut (comme dans le template) : raccourcis vers
# les ecrans. Memes actions que les tuiles du menu (id "goto:...").
NAV_ITEMS = [("goto:draw", "Draw", "pen"), ("goto:images", "Images", "image"),
             ("goto:lesson", "Lesson", "book"), ("goto:objects", "Objects", "shapes"),
             ("goto:help", "Help", "help")]
NAV_W = 150
NAV_X0 = (W - (len(NAV_ITEMS) * NAV_W + 12)) // 2          # debut de la pastille

PALETTE = [
    ("Blue", (208, 77, 37)),
    ("Red", (48, 64, 184)),
    ("Navy", (62, 24, 22)),
    ("Purple", (210, 48, 112)),
    ("Brown", (12, 44, 74)),
]
THICKNESS = [("Thin", 4), ("Medium", 9), ("Thick", 18)]       # diametres (px)
ERASER_RADIUS = 26
MAX_JUMP = 220                  # saut max (px) entre deux points d'un meme trait
MAX_ZOOM = 8.0
ZOOM_STEP = 1.5

TITLES = {"draw": "DRAW", "images": "IMAGES", "lesson": "LESSON",
          "objects": "OBJECTS", "help": "HELP"}

HINTS = {
    "menu": "NEXT (left click): open the tile under the pointer",
    "draw": "NEXT: start / stop the pen   |   PREVIOUS: stop the pen, then undo",
    "images": "NEXT: zoom in where you point   |   PREVIOUS: zoom out",
    "lesson": "NEXT: start / stop the pen   |   PREVIOUS: stop the pen, then previous page",
    "objects": "NEXT: grab / drop an object   |   PREVIOUS: put it back, then reset all",
    "help": "PREVIOUS: back to the main menu",
}

HELP_LINES = [
    "Two remote buttons (or mouse) control everything:",
    "   NEXT = LEFT click / hold to draw      PREVIOUS = RIGHT click",
    "",
    "Point at any button (it lights up) and press NEXT to use it.",
    "Draw / Lesson : Hold NEXT (or left mouse) to draw, release to stop.",
    "                PREVIOUS stops the pen, then undoes the last stroke.",
    "Images : Click Load to open real images; NEXT zooms in, PREVIOUS zooms out.",
    "Lesson : Click Load to open real PDF / TXT / MD documents or slides.",
    "Objects: NEXT grabs or drops an object; PREVIOUS puts it back.",
    "Press Q or Esc on the keyboard to quit.",
]


class _OneEuro2D:
    """Filtre One-Euro 2D + verrouillage d'immobilite par hysteresis (tableau)."""

    def __init__(self, min_cutoff=0.45, beta=0.012, d_cutoff=1.0,
                 dead_zone=4.5, unlock_zone=6.5):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.dead_zone = float(dead_zone)
        self.unlock_zone = float(unlock_zone)
        self.reset()

    def reset(self):
        self._x = None
        self._y = None
        self._dx = 0.0
        self._dy = 0.0
        self._t = None
        self._still = True

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def filter(self, x, y, t):
        x, y = float(x), float(y)
        if self._x is None or self._t is None:
            self._x, self._y, self._t = x, y, float(t)
            self._dx = self._dy = 0.0
            self._still = True
            return x, y

        dt = float(t) - self._t
        if dt <= 1e-4:
            dt = 1.0 / 30.0
        if dt > 0.5:
            # Saut temporel (ex. pause ou test synthetique) -> suivi direct
            self._x, self._y, self._t = x, y, float(t)
            self._dx = self._dy = 0.0
            self._still = True
            return x, y

        dist = math.hypot(x - self._x, y - self._y)
        if self._still:
            if dist <= self.unlock_zone:
                self._t = float(t)
                return self._x, self._y
            self._still = False
        elif dist <= self.dead_zone and math.hypot(self._dx, self._dy) < 15.0:
            self._still = True
            self._dx = self._dy = 0.0
            self._t = float(t)
            return self._x, self._y

        a_d = self._alpha(self.d_cutoff, dt)
        vx = (x - self._x) / dt
        vy = (y - self._y) / dt
        self._dx += a_d * (vx - self._dx)
        self._dy += a_d * (vy - self._dy)

        speed = math.hypot(self._dx, self._dy)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        self._x += a * (x - self._x)
        self._y += a * (y - self._y)
        self._t = float(t)
        return self._x, self._y


class WhiteboardApp:

    def __init__(self, ui_zones, images_dir=None, docs_dir=None):
        self.zones = ui_zones
        self.images_dir = images_dir
        if docs_dir is None:
            docs_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "assets", "documents",
            )
        self.docs_dir = docs_dir
        self._default_images = load_images(images_dir)
        self._default_doc_name, self._default_pages = load_documents_from_folder(docs_dir, CW, CH)
        self._bg_cache = {}
        self._pointer_filter = _OneEuro2D()
        self.reset()

    # ==================================================================
    # Etat
    # ==================================================================
    def reset(self):
        """Remet toute l'application a l'etat initial (menu principal)."""
        self.screen = "menu"
        self.popup = None                      # None | "color" | "thick"
        self.file_browser = None
        self.color_idx = 0
        self.thick_idx = 1
        self.eraser = False

        self.images = list(self._default_images)
        self.image_layers = [DrawingLayer(CW, CH) for _ in self.images]
        self.img_tool_mode = "draw"            # "draw" (annoter) | "move" (zoom/deplacer)
        self.pages = list(self._default_pages)
        self.doc_name = self._default_doc_name
        self.draw_layer = DrawingLayer(CW, CH)
        self.page_layers = [DrawingLayer(CW, CH) for _ in self.pages]
        self.page = 0
        self._selected_pipeline_step = None

        self.pen_down = False
        self._stroke_open = False
        self._pen_hold_until = None
        self._img_drag = None

        self.img_index = 0
        self._reset_view()

        self.objects = self._make_objects()
        self.held = None

        self.ripples = []
        self._trail = []
        self.message = ""
        self.message_until = 0.0
        self.snapshot = None
        self._smooth_pos = None
        self._pointer_filter.reset()
        self._relayout()

    def say(self, text, seconds=2.0):
        self.message = text
        self.message_until = time.time() + seconds

    @staticmethod
    def _make_objects():
        specs = [("square", 320, 330, 55, (48, 64, 184)),
                 ("circle", 640, 330, 55, (214, 91, 47)),
                 ("triangle", 960, 330, 58, (206, 52, 104))]
        return [{"kind": k, "x": x, "y": y, "home": (x, y), "size": s, "color": c}
                for k, x, y, s, c in specs]

    # ==================================================================
    # Boutons -> zones P4
    # ==================================================================
    def _build_buttons(self):
        s = self.screen
        buttons = []

        if s == "menu":
            tiles = [("goto:draw", "Draw", PASTEL_BLUE, BLUE, "pen",
                      "Freehand ink, notes & colors"),
                     ("goto:images", "Images", PASTEL_PINK, RED, "image",
                      "Inspect & zoom diagrams"),
                     ("goto:lesson", "Lesson", PASTEL_PURPLE, PURPLE, "book",
                      "Step-by-step teaching pages"),
                     ("goto:objects", "Objects", PASTEL_YELLOW, AMBER, "shapes",
                      "Drag & drop shapes"),
                     ("goto:help", "Help", PASTEL_WHITE, NAVY, "help",
                      "How the two remote buttons work"),
                     ("reset", "Reset all", PASTEL_PINK, RED, "reset",
                      "Restore the whole application")]
            margin, gap = 60, 40
            tw = (W - 2 * margin - 2 * gap) // 3
            th = 200
            for i, (bid, label, color, accent, icon, sub) in enumerate(tiles):
                col, row = i % 3, i // 3
                buttons.append(Button(bid, label,
                                      margin + col * (tw + gap),
                                      160 + row * (th + gap),
                                      tw, th, kind="tile", color=color,
                                      icon=icon, accent=accent, sub=sub))
            return buttons

        buttons.append(Button("home", "Home", 10, 8, 120, BTN_H,
                              icon="home", style="primary"))
        buttons.append(Button("reset", "Reset", W - 130, 8, 120, BTN_H,
                              icon="reset", style="danger"))
        for i, (bid, label, icon) in enumerate(NAV_ITEMS):
            buttons.append(Button(bid, label, NAV_X0 + 8 + i * NAV_W, 8, NAV_W - 4,
                                  BTN_H, kind="nav", icon=icon,
                                  active=(bid[5:] == s)))

        x = 10
        if s in ("draw", "lesson"):
            has_pages = len(self.pages) > 0
            if s == "lesson":
                buttons.append(Button("page:prev", "Prev", x, SUB_Y, 82, BTN_H,
                                      icon="left", enabled=has_pages and self.page > 0))
                x += 90
                buttons.append(Button("page:next", "Next", x, SUB_Y, 82, BTN_H,
                                      icon="right",
                                      enabled=has_pages and self.page < len(self.pages) - 1))
                x += 90
                info_lbl = f"Page {self.page + 1}/{len(self.pages)}" if has_pages else "No doc"
                buttons.append(Button("page:info", info_lbl, x, SUB_Y, 126, BTN_H,
                                      enabled=has_pages))
                x += 134
            color_x = x
            buttons.append(Button("popup:color", "Color", x, SUB_Y, 118, BTN_H,
                                  color=PALETTE[self.color_idx][1],
                                  active=self.popup == "color"))
            x += 126
            thick_x = x
            buttons.append(Button("popup:thick", "Size", x, SUB_Y, 96, BTN_H,
                                  icon="dot3", active=self.popup == "thick"))
            x += 104
            buttons.append(Button("pen", "Pen", x, SUB_Y, 86, BTN_H, icon="pen",
                                  kind="toggle", active=not self.eraser))
            x += 94
            buttons.append(Button("eraser", "Eraser", x, SUB_Y, 108, BTN_H, icon="eraser",
                                  kind="toggle", active=self.eraser))
            x += 116
            buttons.append(Button("undo", "Undo", x, SUB_Y, 96, BTN_H, icon="undo"))
            x += 104
            buttons.append(Button("clear", "Clear", x, SUB_Y, 96, BTN_H, icon="trash",
                                  style="danger"))
            x += 104
            if s == "lesson":
                buttons.append(Button("doc:load", "Load", x, SUB_Y, 96, BTN_H,
                                      icon="book", style="primary"))

        elif s == "images":
            has_imgs = len(self.images) > 0
            buttons.append(Button("img:load", "Load", x, SUB_Y, 78, BTN_H,
                                  icon="image", style="primary"))
            x += 84
            buttons.append(Button("img:prev", "Prev", x, SUB_Y, 68, BTN_H,
                                  icon="left", enabled=len(self.images) > 1))
            x += 74
            buttons.append(Button("img:next", "Next", x, SUB_Y, 68, BTN_H,
                                  icon="right", enabled=len(self.images) > 1))
            x += 74
            buttons.append(Button("img:mode",
                                  "Draw" if self.img_tool_mode == "draw" else "Move",
                                  x, SUB_Y, 82, BTN_H,
                                  icon="pen" if self.img_tool_mode == "draw" else "cursor",
                                  kind="toggle", active=True, enabled=has_imgs))
            x += 88
            color_x = x
            buttons.append(Button("popup:color", "Color", x, SUB_Y, 96, BTN_H,
                                  color=PALETTE[self.color_idx][1],
                                  active=self.popup == "color", enabled=has_imgs))
            x += 102
            thick_x = x
            buttons.append(Button("popup:thick", "Size", x, SUB_Y, 80, BTN_H,
                                  icon="dot3", active=self.popup == "thick", enabled=has_imgs))
            x += 86
            buttons.append(Button("pen", "Pen", x, SUB_Y, 72, BTN_H, icon="pen",
                                  kind="toggle", active=not self.eraser, enabled=has_imgs))
            x += 78
            buttons.append(Button("eraser", "Eraser", x, SUB_Y, 88, BTN_H, icon="eraser",
                                  kind="toggle", active=self.eraser, enabled=has_imgs))
            x += 94
            buttons.append(Button("undo", "Undo", x, SUB_Y, 74, BTN_H, icon="undo",
                                  enabled=has_imgs))
            x += 80
            buttons.append(Button("clear", "Clear", x, SUB_Y, 74, BTN_H, icon="trash",
                                  style="danger", enabled=has_imgs))
            x += 80
            buttons.append(Button("zoom:in", "+", x, SUB_Y, 54, BTN_H,
                                  icon="zoom_in", enabled=has_imgs))
            x += 60
            buttons.append(Button("zoom:out", "-", x, SUB_Y, 54, BTN_H,
                                  icon="zoom_out", enabled=has_imgs))
            x += 60
            buttons.append(Button("img:rotate", "Rot", x, SUB_Y, 64, BTN_H,
                                  icon="reset", enabled=has_imgs))
            x += 70
            buttons.append(Button("zoom:reset", "Orig", x, SUB_Y, 68, BTN_H,
                                  icon="frame", enabled=has_imgs))
            self._info_x = 10

        elif s == "objects":
            buttons.append(Button("obj:reset", "Reset objects", x, SUB_Y, 190, BTN_H,
                                  icon="reset"))

        if s in ("draw", "lesson", "images"):
            if self.popup == "color":
                pw = len(PALETTE) * 72 + 8
                buttons.append(Button("popup_bg", "", color_x, Y0, pw, 60,
                                      kind="panel", z=19))
                for i, (name, color) in enumerate(PALETTE):
                    buttons.append(Button(f"color:{i}", name, color_x + 8 + i * 72,
                                          Y0 + 8, 64, 44, kind="swatch",
                                          color=color, active=i == self.color_idx,
                                          z=20))
            elif self.popup == "thick":
                pw = len(THICKNESS) * 118 + 8
                buttons.append(Button("popup_bg", "", thick_x, Y0, pw, 60,
                                      kind="panel", z=19))
                for i, (name, _) in enumerate(THICKNESS):
                    buttons.append(Button(f"thick:{i}", name, thick_x + 8 + i * 118,
                                          Y0 + 8, 110, 44, icon=f"dot{i + 1}",
                                          active=i == self.thick_idx, z=20))

        if self.file_browser is not None:
            buttons.extend(self._build_browser_buttons())

        return buttons

    def _build_browser_buttons(self):
        fb = self.file_browser
        bx0, by0, bw, bh = 160, Y0 + 24, W - 320, CH - 48
        btns = [Button("fb:bg", "", bx0, by0, bw, bh, kind="panel", z=29)]
        btns.append(Button("fb:close", "Close", bx0 + bw - 110, by0 + 14, 96, 36,
                           style="danger", z=30))
        btns.append(Button("fb:os", "Browse OS", bx0 + bw - 252, by0 + 14, 132, 36,
                           style="primary", z=30))

        # Raccourcis dossiers
        qx = bx0 + 20
        qy = by0 + 62
        for idx, (label, path) in enumerate(fb["roots"]):
            btns.append(Button(f"fb:root:{idx}", label, qx, qy, 118, 34,
                               active=(fb["dir"] == path), z=30))
            qx += 126
        btns.append(Button("fb:up", "Up", bx0 + bw - 96, qy, 76, 34, icon="up", z=30))

        # Liste des fichiers/dossiers (8 par page)
        per_page = 8
        start = fb["page"] * per_page
        items = fb["entries"][start:start + per_page]
        ly = by0 + 112
        for i, (is_dir, name, _) in enumerate(items):
            prefix = "[DIR] " if is_dir else ""
            btns.append(Button(f"fb:item:{start + i}", f"{prefix}{name}"[:58],
                               bx0 + 20, ly + i * 44, bw - 40, 38, z=30))

        total_pages = max(1, (len(fb["entries"]) + per_page - 1) // per_page)
        btns.append(Button("fb:prev", "Prev", bx0 + 20, by0 + bh - 50, 96, 36,
                           icon="left", enabled=fb["page"] > 0, z=30))
        btns.append(Button("fb:next", "Next", bx0 + 126, by0 + bh - 50, 96, 36,
                           icon="right", enabled=fb["page"] < total_pages - 1, z=30))
        return btns

    def _open_browser(self, mode):
        home = os.path.expanduser("~")
        proj_assets = os.path.dirname(self.images_dir) if self.images_dir else os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets"
        )
        candidates = [
            ("Assets", proj_assets),
            ("Desktop", os.path.join(home, "Desktop")),
            ("Documents", os.path.join(home, "Documents")),
            ("Downloads", os.path.join(home, "Downloads")),
            ("Home", home),
        ]
        roots = [(lbl, p) for lbl, p in candidates if os.path.isdir(p)]
        start_dir = self.images_dir if (mode == "images" and self.images_dir and os.path.isdir(self.images_dir)) else (
            roots[0][1] if roots else home
        )
        self.file_browser = {"mode": mode, "dir": start_dir, "roots": roots, "entries": [], "page": 0}
        self._scan_browser_dir()

    def _scan_browser_dir(self):
        fb = self.file_browser
        if fb is None:
            return
        exts = IMAGE_EXTENSIONS if fb["mode"] == "images" else DOC_EXTENSIONS
        dirs, files = [], []
        try:
            for name in sorted(os.listdir(fb["dir"]), key=str.lower):
                if name.startswith("."):
                    continue
                full = os.path.join(fb["dir"], name)
                if os.path.isdir(full):
                    dirs.append((True, name, full))
                elif name.lower().endswith(exts):
                    files.append((False, name, full))
        except OSError:
            pass
        fb["entries"] = dirs + files
        fb["page"] = 0

    def _load_file_into_mode(self, path, mode):
        if mode == "images":
            img = load_single_image(path)
            if img is None:
                self.say("Could not load image")
                return
            name = os.path.splitext(os.path.basename(path))[0]
            self.images.append((name, img))
            self.image_layers.append(DrawingLayer(CW, CH))
            self.img_index = len(self.images) - 1
            self._reset_view()
            self.say(f"Loaded: {name}")
        else:
            pages = load_document_pages(path, CW, CH)
            if not pages:
                self.say("Could not load document")
                return
            name = os.path.splitext(os.path.basename(path))[0]
            self.pages = pages
            self.doc_name = name
            self.page_layers = [DrawingLayer(CW, CH) for _ in self.pages]
            self.page = 0
            self._bg_cache.clear()
            self.say(f"Loaded: {name} ({len(pages)}p)")

    def _open_os_file_dialog(self, mode):
        """Ouvre un selecteur de fichiers natif compatible Windows, macOS et Linux."""
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            try:
                root.attributes("-topmost", True)
            except tk.TclError:
                pass

            if mode == "images":
                filetypes = [
                    ("Images", "*.png *.jpg *.jpeg *.bmp *.webp"),
                    ("All files", "*.*"),
                ]
                title = "Select an image"
            else:
                filetypes = [
                    ("Documents and images", "*.pdf *.txt *.md *.png *.jpg *.jpeg *.bmp *.webp"),
                    ("PDF files", "*.pdf"),
                    ("Text files", "*.txt *.md"),
                    ("Images", "*.png *.jpg *.jpeg *.bmp *.webp"),
                    ("All files", "*.*"),
                ]
                title = "Select a document"

            try:
                path = filedialog.askopenfilename(title=title, filetypes=filetypes)
            finally:
                root.destroy()

            if path:
                self._load_file_into_mode(path, mode)
                if self.file_browser is not None:
                    self.file_browser = None
                    self._relayout()
        except Exception as exc:
            self.say(f"File dialog unavailable: {exc}")

    def _relayout(self):
        """Reconstruit les boutons et les enregistre comme zones pour P4."""
        self.buttons = self._build_buttons()
        self.zones.clear()
        for b in self.buttons:
            self.zones.add_zone(UIZone(zone_id=b.id, x=b.x, y=b.y, width=b.w,
                                       height=b.h, label=b.label, z_index=b.z,
                                       enabled=b.enabled))
        if self.screen in TOOL_SCREENS:
            self.zones.add_zone(UIZone(zone_id="canvas", x=0, y=Y0, width=CW,
                                       height=CH, label="canvas", z_index=1))
        elif self.screen == "help":
            self.zones.add_zone(UIZone(zone_id="help:card", x=70, y=Y0 + 24,
                                       width=W - 140, height=CH - 48,
                                       label="Back to menu", z_index=2))

    # ==================================================================
    # Controle actif (press-and-hold) pour souris et telecommande
    # ==================================================================
    def pen_press(self, x, y, timeout=None):
        """Demarre le trace actif tant que le bouton est maintenu."""
        if self.popup:
            self.popup = None
            self._relayout()
            return
        if self.file_browser is not None:
            return
        can_draw = (
            self.screen == "draw"
            or (self.screen == "lesson" and len(self.pages) > 0)
            or (self.screen == "images" and len(self.images) > 0 and self.img_tool_mode == "draw")
        )
        if can_draw and Y0 <= y < Y0 + CH:
            if not self.pen_down:
                self._pen_begin(x, y)
                self.say("Eraser" if self.eraser else "Drawing")
            
            # Keep pen down until pen_release(), or until timeout expires if set
            self._pen_hold_until = (
                None if timeout is None else time.time() + float(timeout)
            )

    def on_hold_keepalive(self, timeout=0.22):
        """Prolonge le maintien actif du stylo tant que la touche est enfoncee."""
        if self.pen_down:
            self._pen_hold_until = (
                None if timeout is None else time.time() + float(timeout)
            )

    def pen_release(self):
        """Arrete le trace des que le bouton est relache."""
        self._pen_hold_until = None
        if self.pen_down:
            self._pen_up()
            self.say("Pen up")

    def handle_pointer_down(self, x, y):
        """Appui souris gauche direct sur le tableau (mode --simulate)."""
        self.ripples.append({"x": x, "y": y, "type": ClickType.LEFT, "t": time.time()})
        zone = self.zones.hit_test(x, y)
        target = zone.zone_id if zone is not None else None
        if target is None or target in ("popup_bg", "fb:bg"):
            return
        if target != "canvas":
            self._pen_up()
            self._press(target)
            self._relayout()
            return
        if self.popup:
            self.popup = None
            self._relayout()
            return
        if self.screen == "draw":
            self.pen_press(x, y, timeout=None)
        elif self.screen == "lesson":
            if not self.pages:
                self._open_browser("lesson")
            else:
                self.pen_press(x, y, timeout=None)
        elif self.screen == "images":
            if not self.images:
                self._open_browser("images")
            elif self.img_tool_mode == "draw":
                self.pen_press(x, y, timeout=None)
            elif self.zoom > 1.01:
                self._img_drag = {"start": (x, y), "last": (x, y), "moved": False}
            else:
                self._zoom_at(x, y, ZOOM_STEP)
        elif self.screen == "objects":
            self._object_click(x, y)
        self._relayout()

    def handle_pointer_up(self, x=None, y=None):
        """Relachement souris gauche sur le tableau."""
        if self._img_drag is not None:
            moved = self._img_drag["moved"]
            self._img_drag = None
            if not moved and x is not None and y is not None and self.screen == "images":
                self._zoom_at(x, y, ZOOM_STEP)
        self.pen_release()

    # ==================================================================
    # Evenements P4
    # ==================================================================
    def handle_event(self, event):
        """Callback de P4 : un clic gauche ou droit vient d'etre declenche."""
        self.ripples.append({"x": event.x, "y": event.y,
                             "type": event.click_type, "t": time.time()})
        try:
            if event.click_type == ClickType.LEFT:
                self._left(event.target_id, event.x, event.y)
            else:
                self._right(event.x, event.y)
        except Exception:                       # l'interface ne doit jamais planter en demo
            traceback.print_exc()
            self.say("Internal error (see console)")
        self._relayout()

    # ---- clic gauche -------------------------------------------------
    def _left(self, target, x, y):
        if target is None or target in ("popup_bg", "fb:bg"):
            return
        if target != "canvas":
            self._pen_up()                      # cliquer sur un bouton arrete le stylo
            self._press(target)
        else:
            self._canvas_left(x, y)

    def _press(self, bid):
        if not bid.startswith(("popup:", "color:", "thick:")):
            self.popup = None

        if bid.startswith("fb:"):
            self._browser_press(bid)
            return

        if bid == "home" or bid == "help:card":
            self.screen = "menu"
            self.file_browser = None
            self.held = None
        elif bid == "reset":
            self.reset()
            self.say("Application reset")
        elif bid.startswith("goto:"):
            self._goto(bid[5:])
        elif bid.startswith("popup:"):
            name = bid[6:]
            self.popup = None if self.popup == name else name
        elif bid.startswith("color:"):
            self.color_idx = int(bid[6:])
            self.eraser = False
            self.popup = None
            self.say(f"Color: {PALETTE[self.color_idx][0]}")
        elif bid.startswith("thick:"):
            self.thick_idx = int(bid[6:])
            self.popup = None
            self.say(f"Size: {THICKNESS[self.thick_idx][0]}")
        elif bid == "pen":
            self.eraser = False
            self.say("Pen")
        elif bid == "eraser":
            self.eraser = True
            self.say("Eraser")
        elif bid == "undo":
            layer = self._active_layer()
            if layer is not None and layer.undo():
                self.say("Undo")
        elif bid == "clear":
            layer = self._active_layer()
            if layer is not None:
                layer.clear()
                self.say("Cleared")
        elif bid in ("page:prev", "page:next"):
            self._change_page(-1 if bid == "page:prev" else 1)
        elif bid == "page:info":
            self._change_page(1 if self.page < len(self.pages) - 1 else -self.page)
        elif bid == "doc:load":
            self._open_browser("lesson")
        elif bid == "img:load" or bid == "img:info":
            self._open_browser("images")
        elif bid in ("img:prev", "img:next"):
            if self.images:
                n = len(self.images)
                self.img_index = (self.img_index + (-1 if bid == "img:prev" else 1)) % n
                self._reset_view()
        elif bid == "img:mode":
            self.img_tool_mode = "move" if self.img_tool_mode == "draw" else "draw"
            self.say("Draw on image" if self.img_tool_mode == "draw" else "Move / Zoom image")
        elif bid == "img:rotate":
            if self.images:
                name, im = self.images[self.img_index]
                self.images[self.img_index] = (name, cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE))
                self._reset_view()
                self.say("Rotated 90 deg")
        elif bid == "zoom:in":
            self._set_zoom(self.zoom * ZOOM_STEP)
        elif bid == "zoom:out":
            self._set_zoom(self.zoom / ZOOM_STEP)
        elif bid == "zoom:reset":
            self._reset_view()
            self.say("Original view")
        elif bid.startswith("pan:"):
            self._pan(bid[4:])
        elif bid == "obj:reset":
            self.objects = self._make_objects()
            self.held = None
            self.say("Objects reset")

    def _browser_press(self, bid):
        fb = self.file_browser
        if fb is None:
            return
        if bid == "fb:close":
            self.file_browser = None
        elif bid == "fb:os":
            self._open_os_file_dialog(fb["mode"])
        elif bid == "fb:up":
            parent = os.path.dirname(fb["dir"])
            if parent and parent != fb["dir"]:
                fb["dir"] = parent
                self._scan_browser_dir()
        elif bid.startswith("fb:root:"):
            idx = int(bid[8:])
            if 0 <= idx < len(fb["roots"]):
                fb["dir"] = fb["roots"][idx][1]
                self._scan_browser_dir()
        elif bid == "fb:prev":
            fb["page"] = max(0, fb["page"] - 1)
        elif bid == "fb:next":
            per_page = 8
            total_pages = max(1, (len(fb["entries"]) + per_page - 1) // per_page)
            fb["page"] = min(total_pages - 1, fb["page"] + 1)
        elif bid.startswith("fb:item:"):
            idx = int(bid[8:])
            if 0 <= idx < len(fb["entries"]):
                is_dir, _, full = fb["entries"][idx]
                if is_dir:
                    fb["dir"] = full
                    self._scan_browser_dir()
                else:
                    mode = fb["mode"]
                    self._load_file_into_mode(full, mode)
                    self.file_browser = None

    def _goto(self, name):
        self.screen = name
        self.popup = None
        self.file_browser = None
        self.held = None
        if name == "images":
            self._reset_view()

    def _canvas_left(self, x, y):
        if self.popup:                          # un clic ailleurs ferme la palette
            self.popup = None
            return
        if self.file_browser is not None:
            self.file_browser = None
            return
        s = self.screen
        if s == "lesson" and self.doc_name == "Built-in lesson" and self.page == 1:
            # Les 6 boites du pipeline sont cliquables
            box_w, gap, n = 170, 40, 6
            bx0 = (CW - (n * box_w + (n - 1) * gap)) // 2
            ly = y - Y0
            if 190 <= ly <= 290:
                for i in range(n):
                    x0 = bx0 + i * (box_w + gap)
                    if x0 <= x <= x0 + box_w:
                        self._selected_pipeline_step = i
                        msgs = [
                            "1. Camera captures 640x480 frame",
                            "2. P1 detects fingertip & stabilizes",
                            "3. P2 maps camera to 1280x720 board",
                            "4. P3 reads NEXT / PREVIOUS remote",
                            "5. P4 dispatches click at pointer",
                            "6. P5 renders updated board",
                        ]
                        self.say(msgs[i], 3.0)
                        return
        if s == "draw":
            if self.pen_down:
                self._pen_up()
                self.say("Pen up")
            else:
                self._pen_begin(x, y)
                self.say("Eraser down" if self.eraser else "Pen down")
        elif s == "lesson":
            if not self.pages:
                self._open_browser("lesson")
            elif self.pen_down:
                self._pen_up()
                self.say("Pen up")
            else:
                self._pen_begin(x, y)
                self.say("Eraser down" if self.eraser else "Pen down")
        elif s == "images":
            if not self.images:
                self._open_browser("images")
            elif self.img_tool_mode == "draw":
                if self.pen_down:
                    self._pen_up()
                    self.say("Pen up")
                else:
                    self._pen_begin(x, y)
                    self.say("Eraser down" if self.eraser else "Pen down")
            else:
                self._zoom_at(x, y, ZOOM_STEP)
        elif s == "objects":
            self._object_click(x, y)

    # ---- clic droit --------------------------------------------------
    def _right(self, x, y):
        if self.file_browser is not None:
            self.file_browser = None
            return
        if self.popup:
            self.popup = None
            return
        s = self.screen
        if s in ("draw", "lesson"):
            if self.pen_down:
                self._pen_up()
                self.say("Pen up")
            elif s == "draw":
                if self.draw_layer.undo():
                    self.say("Undo")
            else:
                self._change_page(-1)
        elif s == "images":
            if self.img_tool_mode == "draw":
                if self.pen_down:
                    self._pen_up()
                    self.say("Pen up")
                else:
                    layer = self._active_layer()
                    if layer is not None and layer.undo():
                        self.say("Undo")
            else:
                self._set_zoom(self.zoom / ZOOM_STEP)
        elif s == "objects":
            if self.held is not None:
                o = self.objects[self.held]
                o["x"], o["y"] = o["home"]
                self.held = None
                self.say("Object put back")
            else:
                self.objects = self._make_objects()
                self.say("Objects reset")
        elif s == "help":
            self.screen = "menu"

    # ==================================================================
    # Stylo (Draw et Lesson)
    # ==================================================================
    def _active_layer(self):
        if self.screen == "draw":
            return self.draw_layer
        if self.screen == "lesson" and self.pages:
            return self.page_layers[self.page]
        if self.screen == "images" and self.images:
            return self.image_layers[self.img_index]
        return None

    def _pen_params(self):
        if self.eraser:
            return (0, 0, 0), ERASER_RADIUS, True
        return PALETTE[self.color_idx][1], max(1.5, THICKNESS[self.thick_idx][1] / 2.0), False

    def _pen_begin(self, x, y):
        layer = self._active_layer()
        if layer is None:
            return
        color, radius, erase = self._pen_params()
        layer.begin_stroke(x, y - Y0, color, radius, erase)
        self.pen_down = True
        self._stroke_open = True

    def _pen_up(self):
        layer = self._active_layer()
        if layer is not None:
            layer.end_stroke()
        self.pen_down = False
        self._stroke_open = False

    def _pen_follow(self, pos):
        """Stylo baisse : le trait suit le pointeur a chaque image."""
        layer = self._active_layer()
        if layer is None:
            return
        inside = pos is not None and Y0 <= pos[1] < Y0 + CH
        if not inside:                          # hors de la zone : le trait s'interrompt
            if self._stroke_open:
                layer.end_stroke()
                self._stroke_open = False
            return

        x, y = pos[0], pos[1] - Y0
        if not self._stroke_open:
            color, radius, erase = self._pen_params()
            layer.begin_stroke(x, y, color, radius, erase)
            self._stroke_open = True
            return

        lx, ly = layer.strokes[-1]["points"][-1]
        d = math.hypot(x - lx, y - ly)
        if d > MAX_JUMP:                        # saut suspect : nouveau trait
            layer.end_stroke()
            color, radius, erase = self._pen_params()
            layer.begin_stroke(x, y, color, radius, erase)
        elif d >= 2.2:
            layer.extend_stroke(x, y)

    # ==================================================================
    # Lecon
    # ==================================================================
    def _change_page(self, delta):
        self._pen_up()
        new = min(max(self.page + delta, 0), len(self.pages) - 1)
        if new != self.page:
            self.page = new
            self.say(f"Page {self.page + 1}/{len(self.pages)}")

    # ==================================================================
    # Images : zoom et deplacement
    # ==================================================================
    def _image(self):
        if not self.images:
            return None
        return self.images[self.img_index][1]

    def _reset_view(self):
        img = self._image()
        self.zoom = 1.0
        self.center = (img.shape[1] / 2.0, img.shape[0] / 2.0) if img is not None else (0.0, 0.0)
        self._view_cache = None

    def _geometry(self):
        """Quelle partie de l'image est affichee, et ou dans la zone de contenu."""
        img = self._image()
        if img is None:
            return {"x0": 0, "y0": 0, "cw": 1, "ch": 1, "scale": 1.0,
                    "out_w": 1, "out_h": 1, "ox": 0, "oy": 0, "cx": 0.0, "cy": 0.0}
        ih, iw = img.shape[:2]
        base = min(CW / iw, CH / ih)
        scale = base * self.zoom
        crop_w = min(float(iw), CW / scale)
        crop_h = min(float(ih), CH / scale)
        cx = min(max(self.center[0], crop_w / 2), iw - crop_w / 2)
        cy = min(max(self.center[1], crop_h / 2), ih - crop_h / 2)
        x0 = int(round(cx - crop_w / 2))
        y0 = int(round(cy - crop_h / 2))
        cw = max(1, min(iw - x0, int(round(crop_w))))
        ch = max(1, min(ih - y0, int(round(crop_h))))
        out_w = min(CW, max(1, int(round(cw * scale))))
        out_h = min(CH, max(1, int(round(ch * scale))))
        return {"x0": x0, "y0": y0, "cw": cw, "ch": ch, "scale": scale,
                "out_w": out_w, "out_h": out_h,
                "ox": (CW - out_w) // 2, "oy": (CH - out_h) // 2, "cx": cx, "cy": cy}

    def _set_zoom(self, zoom):
        g = self._geometry()
        self.center = (g["cx"], g["cy"])
        self.zoom = min(MAX_ZOOM, max(1.0, zoom))
        if self.zoom <= 1.0001:
            self._reset_view()
        self.say(f"Zoom x{self.zoom:.1f}")

    def _zoom_at(self, bx, by, factor):
        """Zoom avant centre sur le point (bx, by) du tableau."""
        g = self._geometry()
        lx, ly = bx, by - Y0
        if g["ox"] <= lx < g["ox"] + g["out_w"] and g["oy"] <= ly < g["oy"] + g["out_h"]:
            self.center = (g["x0"] + (lx - g["ox"]) / g["scale"],
                           g["y0"] + (ly - g["oy"]) / g["scale"])
        else:
            self.center = (g["cx"], g["cy"])
        self.zoom = min(MAX_ZOOM, max(1.0, self.zoom * factor))
        self.say(f"Zoom x{self.zoom:.1f}")

    def _pan(self, direction):
        g = self._geometry()
        cx, cy = g["cx"], g["cy"]
        step_x, step_y = 0.25 * g["cw"], 0.25 * g["ch"]
        if direction == "left":
            cx -= step_x
        elif direction == "right":
            cx += step_x
        elif direction == "up":
            cy -= step_y
        elif direction == "down":
            cy += step_y
        self.center = (cx, cy)

    # ==================================================================
    # Objets (glisser-deposer)
    # ==================================================================
    def _object_at(self, x, y):
        for i in range(len(self.objects) - 1, -1, -1):
            o = self.objects[i]
            if math.hypot(x - o["x"], y - o["y"]) <= o["size"] * 1.3:
                return i
        return None

    def _object_click(self, x, y):
        if self.held is not None:
            self.held = None
            self.say("Object dropped")
            return
        i = self._object_at(x, y)
        if i is not None:
            self.held = i
            self.say("Object grabbed")

    def _move_held(self, pos):
        o = self.objects[self.held]
        s = o["size"]
        o["x"] = min(max(pos[0], s), CW - s)
        o["y"] = min(max(pos[1], Y0 + s), Y0 + CH - s)

    # ==================================================================
    # Mise a jour (appelee a chaque image)
    # ==================================================================
    def update(self, snapshot, now=None):
        self.snapshot = snapshot
        t = time.time() if now is None else float(now)
        ft = getattr(snapshot, "timestamp", t) if now is None and snapshot is not None else t
        raw_pos = snapshot.position() if snapshot is not None else None
        if raw_pos is not None:
            pos = self._pointer_filter.filter(raw_pos[0], raw_pos[1], ft)
        else:
            self._pointer_filter.reset()
            pos = None
        self._smooth_pos = pos

        if self.pen_down and self._pen_hold_until is not None and t > self._pen_hold_until:
            self.pen_release()

        if self.screen == "images" and self._img_drag is not None and pos is not None:
            lx, ly = self._img_drag["last"]
            dx, dy = pos[0] - lx, pos[1] - ly
            if math.hypot(pos[0] - self._img_drag["start"][0],
                          pos[1] - self._img_drag["start"][1]) > 5.0:
                self._img_drag["moved"] = True
            if abs(dx) > 0.5 or abs(dy) > 0.5:
                g = self._geometry()
                self.center = (g["cx"] - dx / g["scale"], g["cy"] - dy / g["scale"])
                self._img_drag["last"] = pos

        if (self.screen in ("draw", "lesson")
                or (self.screen == "images" and self.img_tool_mode == "draw")) and self.pen_down:
            self._pen_follow(pos)
        elif self.screen == "objects" and self.held is not None and pos is not None:
            self._move_held(pos)

        self.ripples = [r for r in self.ripples if t - r["t"] < 0.5]

    # ==================================================================
    # Affichage
    # ==================================================================
    def _background(self):
        """Fond statique de l'ecran courant (mis en cache)."""
        key = (self.screen, self.page if self.screen == "lesson" else 0)
        bg = self._bg_cache.get(key)
        if bg is not None:
            return bg

        s = self.screen
        bg = np.empty((H, W, 3), np.uint8)
        bg[:] = BG

        if s == "menu":
            put_text_center(bg, "Smart Board", (0, 24, W, 100), 2.4, NAVY, 3, FONT_SCRIPT)
            put_text_center(bg, "Point with your remote and left-click any card "
                                "to begin your lesson", (0, 100, W, 132), 0.6, INK_DIM, 1)
            for b in self._build_buttons():
                if b.kind == "tile":
                    draw_tile_static(bg, b)
        else:
            # pastille de navigation (les boutons sont dessines par-dessus)
            draw_card(bg, NAV_X0, 4, NAV_X0 + len(NAV_ITEMS) * NAV_W + 12, 52, r=24)

            top, bottom = Y0, Y0 + CH
            if s == "draw":
                fill_rect(bg, 0, top, W, bottom, CARD)
                dot_grid(bg, 0, top, W, bottom, 28, (228, 222, 222), 2)
            elif s == "images":
                fill_rect(bg, 0, top, W, bottom, (244, 240, 242))
            elif s == "lesson":
                if self.pages:
                    bg[top:bottom, 0:CW] = self.pages[self.page]
                else:
                    fill_rect(bg, 0, top, W, bottom, BG)
                    draw_card(bg, 240, top + 120, W - 240, bottom - 120, r=24)
                    put_text_center(bg, "No Document Loaded", (240, top + 150, W - 240, top + 240),
                                    1.3, NAVY, 2, FONT_SCRIPT)
                    put_text_center(bg, "Click anywhere here or press Load to open a real PDF, TXT, MD or Image",
                                    (240, top + 240, W - 240, top + 310), 0.65, INK_DIM, 1)
            elif s == "objects":
                fill_rect(bg, 0, top, W, bottom, CARD)
                dot_grid(bg, 0, top, W, bottom, 28, (228, 222, 222), 2)
                put_text(bg, "Drag and drop: NEXT grabs an object, NEXT again drops it",
                         24, top + 34, 0.7, INK_DIM, 1)
            elif s == "help":
                fill_rect(bg, 0, top, W, bottom, BG)
                draw_card(bg, 70, top + 24, W - 70, bottom - 24, r=22)
                put_text(bg, "How it works", 110, top + 84, 1.5, NAVY, 2, FONT_SCRIPT)
                y = top + 132
                for line in HELP_LINES:
                    put_text(bg, line, 110, y, 0.7, INK, 1)
                    y += 36

            # filets de separation (barre d'outils / contenu / barre du bas)
            if s in TOOL_SCREENS:
                fill_rect(bg, 0, Y0 - 1, W, Y0, BORDER)
        fill_rect(bg, 0, H - BOT_H, W, H, CARD)
        fill_rect(bg, 0, H - BOT_H, W, H - BOT_H + 1, BORDER)
        self._bg_cache[key] = bg
        return bg

    def render(self, snapshot=None):
        """Construit et retourne l'image 1280 x 720 (BGR) de l'interface."""
        snap = snapshot if snapshot is not None else self.snapshot
        frame = self._background().copy()
        s = self.screen
        content = frame[Y0:Y0 + CH]

        if s in ("draw", "lesson"):
            layer = self._active_layer()
            if layer is not None:
                layer.composite_onto(content)
        elif s == "images":
            if self.images:
                self._draw_image(content)
                layer = self._active_layer()
                if layer is not None:
                    layer.composite_onto(content)
            else:
                draw_card(frame, 240, Y0 + 120, W - 240, Y0 + CH - 120, r=24)
                put_text_center(frame, "No Image Loaded", (240, Y0 + 150, W - 240, Y0 + 240),
                                1.3, NAVY, 2, FONT_SCRIPT)
                put_text_center(frame, "Click anywhere here or press Load to upload a real image",
                                (240, Y0 + 240, W - 240, Y0 + 310), 0.65, INK_DIM, 1)
        elif s == "objects":
            self._draw_objects(frame)

        # Bouton survole par le pointeur
        pos = self._smooth_pos if (snap is self.snapshot and self._smooth_pos is not None) else (
            snap.position() if snap is not None else None
        )
        hover = None
        if pos is not None:
            zone = self.zones.hit_test(pos[0], pos[1])
            hover = zone.zone_id if zone is not None else None

        for b in sorted(self.buttons, key=lambda b: b.z):
            draw_button(frame, b, hovered=(b.id == hover and b.kind not in ("panel", "fb_bg")))

        if self.file_browser is not None:
            self._draw_browser_header(frame)

        self._draw_toolbar_texts(frame)
        self._draw_bottom_bar(frame, snap)
        self._draw_ripples(frame)
        self._draw_cursor(frame, snap, pos)
        return frame

    def _draw_browser_header(self, frame):
        fb = self.file_browser
        bx0, by0 = 160, Y0 + 24
        title = "Load Image" if fb["mode"] == "images" else "Load Document (PDF / TXT / MD / Image)"
        put_text(frame, title, bx0 + 22, by0 + 38, 0.9, NAVY, 2, FONT_SCRIPT)
        short_dir = fb["dir"]
        if len(short_dir) > 64:
            short_dir = "..." + short_dir[-61:]
        put_text(frame, short_dir, bx0 + 22, by0 + 56, 0.45, INK_DIM, 1)

    # ---- contenu -----------------------------------------------------
    def _draw_image(self, content):
        """Image + cadre blanc + ombre haute qualite (LANCZOS4 / AREA)."""
        img = self._image()
        if img is None:
            return
        g = self._geometry()
        key = (self.img_index, img.shape, g["x0"], g["y0"], g["cw"], g["ch"], g["out_w"], g["out_h"])
        if self._view_cache is None or self._view_cache[0] != key:
            crop = img[g["y0"]:g["y0"] + g["ch"], g["x0"]:g["x0"] + g["cw"]]
            interp = cv2.INTER_AREA if g["out_w"] < g["cw"] else cv2.INTER_LANCZOS4
            view = cv2.resize(crop, (g["out_w"], g["out_h"]), interpolation=interp)
            comp = content.copy()                       # fond de l'ecran Images
            x0, y0 = g["ox"], g["oy"]
            x1, y1 = x0 + view.shape[1], y0 + view.shape[0]
            shadow_round_rect(comp, x0 - 6, y0 - 6, x1 + 6, y1 + 6, 10, blur=14, dy=4)
            fill_rect(comp, x0 - 6, y0 - 6, x1 + 6, y1 + 6, CARD)
            comp[y0:y1, x0:x1] = view
            self._view_cache = (key, comp)
        content[:] = self._view_cache[1]

    def _draw_objects(self, frame):
        for i, o in enumerate(self.objects):
            cx, cy, r, color = o["x"], o["y"], o["size"], o["color"]
            shadow_round_rect(frame, cx - r, cy - r, cx + r, cy + r, r * 0.35 if
                              o["kind"] == "square" else r, blur=14, dy=6)
            if o["kind"] == "square":
                fill_round_rect(frame, cx - r, cy - r, cx + r, cy + r, 14, color)
            elif o["kind"] == "circle":
                fill_disc(frame, cx, cy, r, color)
            else:
                pts = [(cx, cy - r), (cx + r, cy + 0.8 * r), (cx - r, cy + 0.8 * r)]
                fill_polygon_convex(frame, pts, color)
                for a, b in zip(pts, pts[1:] + pts[:1]):
                    line_aa(frame, a[0], a[1], b[0], b[1], 2.0, color)
            if i == self.held:
                ring_aa(frame, cx, cy, r * 1.5 + 8, 3.5, NAVY)

    # ---- barres ------------------------------------------------------
    def _draw_toolbar_texts(self, frame):
        pass

    def _draw_bottom_bar(self, frame, snap):
        y = H - 12
        put_text(frame, HINTS[self.screen], 14, y, 0.5, INK_DIM, 1)

        if time.time() < self.message_until:
            w, _, _ = text_size(self.message, 0.62, 1, FONT_SCRIPT)
            fill_round_rect(frame, W - 345 - w - 24, H - BOT_H + 4, W - 345 + 6,
                            H - 4, 13, PASTEL_BLUE)
            put_text(frame, self.message, W - 345 - w - 8, y - 1, 0.62, NAVY, 1, FONT_SCRIPT)

        if snap is not None:
            pos = snap.position()
            if pos is not None:
                text = f"{snap.status}  ({pos[0]:.0f}, {pos[1]:.0f})"
            else:
                text = snap.status
            col = self._status_color(snap)
            fill_disc(frame, W - 322, H - BOT_H / 2, 5, col)
            put_text(frame, text, W - 308, y, 0.5, INK, 1)

    @staticmethod
    def _status_color(snap):
        if snap is None:
            return INK_DIM
        if snap.status == PointerStatus.TRACKING:
            return (90, 190, 60)
        if snap.status in (PointerStatus.HOLD, PointerStatus.LAST_VALID):
            return (0, 160, 255)
        return (70, 70, 230)

    # ---- retours visuels ---------------------------------------------
    def _draw_ripples(self, frame):
        now = time.time()
        for r in self.ripples:
            dt = now - r["t"]
            if dt >= 0.5:
                continue
            radius = 14 + dt * 90
            color = BLUE if r["type"] == ClickType.LEFT else RED
            ring_aa(frame, r["x"], r["y"], radius + 3, 4.0, color, alpha=1.0 - dt / 0.5)

    def _draw_cursor(self, frame, snap, pos=None):
        """Pointeur visible (comme dans le template) : halo bleu, anneau blanc,
        point central marine. La pastille d'etat prend la couleur de P1 / P4."""
        if snap is None:
            return
        if pos is None:
            pos = snap.position()
        if pos is None:
            if snap.last_valid_x is not None:           # perdu : croix rouge a la derniere position
                x, y = snap.last_valid_x, snap.last_valid_y
                line_aa(frame, x - 14, y - 14, x + 14, y + 14, 4, RED)
                line_aa(frame, x - 14, y + 14, x + 14, y - 14, 4, RED)
            return

        x, y = pos
        color = self._status_color(snap)
        # traine : 3 petits points qui s'estompent derriere le pointeur
        trail = self._trail
        if not trail or math.hypot(trail[-1][0] - x, trail[-1][1] - y) > 10:
            trail.append((x, y))
            del trail[:-4]
        for k, (tx, ty) in enumerate(trail[:-1]):
            fill_disc(frame, tx, ty, 3 + k, BLUE, alpha=0.25 + 0.2 * k)

        fill_disc(frame, x, y, 25, BLUE, alpha=0.18)
        ring_aa(frame, x, y, 25, 3, BLUE, alpha=0.9)
        fill_disc(frame, x, y, 17, WHITE)
        ring_aa(frame, x, y, 17, 3, color)
        fill_disc(frame, x, y, 6, NAVY)

        if self.pen_down and self.screen in ("draw", "lesson"):
            self._cursor_label(frame, x, y, "ERASER" if self.eraser else "PEN")
        if self.held is not None and self.screen == "objects":
            self._cursor_label(frame, x, y, "HOLDING")

    @staticmethod
    def _cursor_label(frame, x, y, label):
        w, _, _ = text_size(label, 0.5, 1)
        fill_round_rect(frame, x + 28, y - 34, x + 28 + w + 18, y - 12, 11, NAVY)
        put_text(frame, label, x + 37, y - 18, 0.5, WHITE, 1)
