"""
content.py - Contenu affichable par P5 : images et lecon.

  - load_images(dossier)  : charge les images d'un dossier (cv2.imread)
                            ou, a defaut, genere 3 images de demonstration
                            en NumPy (la fonction "Images" marche toujours).
  - build_lesson_pages()  : pages de la petite lecon (texte, schemas,
                            exercice a annoter, resume).

Pour changer la lecon, modifiez simplement LESSON ci-dessous.
"""

import os

import cv2
import numpy as np

from .draw_ops import (
    downscale_mean,
    draw_segment,
    fill_polygon_convex,
    fill_rect,
    rect_outline,
    vertical_gradient,
)
from .ui import TEXT_DARK, WHITE, PAPER, put_text, put_text_center

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")
MAX_IMAGE_SIDE = 1600         # les grandes images sont reduites au chargement


# ======================================================================
# Images
# ======================================================================

def _sample_sunrise(w=960, h=540):
    img = np.zeros((h, w, 3), np.uint8)
    vertical_gradient(img, 0, 0, w, int(h * 0.7), (200, 120, 40), (90, 170, 250))
    draw_segment(img, w * 0.68, h * 0.50, w * 0.68, h * 0.50, 62, (150, 230, 255))
    fill_polygon_convex(img, [(0, h * 0.7), (w * 0.28, h * 0.30), (w * 0.62, h * 0.7)], (90, 70, 60))
    fill_polygon_convex(img, [(w * 0.40, h * 0.7), (w * 0.72, h * 0.38), (w, h * 0.7)], (70, 55, 48))
    fill_rect(img, 0, int(h * 0.7), w, h, (70, 130, 60))
    put_text(img, "Sunrise (generated image)", 24, 40, 0.9, WHITE, 2)
    return img


def _sample_chart(w=960, h=540):
    img = np.full((h, w, 3), 250, np.uint8)
    fill_rect(img, 80, 70, 84, h - 70, (60, 60, 60))               # axe y
    fill_rect(img, 80, h - 74, w - 60, h - 70, (60, 60, 60))       # axe x
    colors = [(200, 120, 40), (80, 170, 80), (60, 60, 210), (170, 80, 150)]
    values = [0.45, 0.80, 0.60, 0.95]
    for i, (v, c) in enumerate(zip(values, colors)):
        x0 = 140 + i * 190
        top = int((h - 74) - v * (h - 170))
        fill_rect(img, x0, top, x0 + 120, h - 74, c)
        put_text_center(img, f"Q{i + 1}", (x0, h - 70, x0 + 120, h - 30), 0.8, TEXT_DARK, 2)
    put_text(img, "Bar chart (generated image)", 24, 40, 0.9, TEXT_DARK, 2)
    return img


def _sample_grid(w=960, h=540):
    img = np.full((h, w, 3), 245, np.uint8)
    cols, rows = 8, 6
    cw, ch = w // cols, h // rows
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                fill_rect(img, c * cw, r * ch, (c + 1) * cw, (r + 1) * ch, (225, 215, 205))
    fill_rect(img, 0, 0, w, 3, (60, 60, 60))
    fill_rect(img, 0, h - 3, w, h, (60, 60, 60))
    put_text_center(img, "Test grid (generated image)", (0, 0, w, h), 1.1, TEXT_DARK, 2)
    return img


def sample_images():
    return [
        ("Sunrise", _sample_sunrise()),
        ("Bar chart", _sample_chart()),
        ("Test grid", _sample_grid()),
    ]


def load_images(folder=None):
    """
    Charge les images du dossier (png, jpg, bmp) en BGR uint8.
    cv2.imread est utilise pour LIRE le fichier (decodage PNG / JPEG).
    Sans dossier ou sans image : images de demonstration generees.
    """
    images = []
    if folder and os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            img = cv2.imread(os.path.join(folder, name))
            if img is None:
                continue
            factor = int(np.ceil(max(img.shape[:2]) / MAX_IMAGE_SIDE))
            images.append((os.path.splitext(name)[0], downscale_mean(img, factor)))

    return images if images else sample_images()


# ======================================================================
# Lecon
# ======================================================================

LESSON = [
    {"type": "bullets",
     "title": "Lesson: from the camera to the board",
     "bullets": [
         "Goal: understand how a camera can turn a whiteboard into a touch surface.",
         "We follow one pointer position from the camera image to a click.",
         "Steps: detection, calibration, remote control, interaction, display.",
         "At the end you will annotate a diagram with the pen of the board."]},
    {"type": "pipeline",
     "title": "1. The interaction pipeline",
     "steps": ["Camera frame", "Hand detection", "Image to board", "Remote button", "Click", "Update display"],
     "caption": "The pointer is updated continuously; a remote button triggers a left or right click."},
    {"type": "homography",
     "title": "2. Perspective and homography",
     "bullets": ["The camera sees the board as a distorted quadrilateral.",
                 "4 corners give 8 equations: they define a 3x3 matrix H.",
                 "p_board = H * p_camera (then divide by w)."],
     "exercise": False},
    {"type": "homography",
     "title": "3. Exercise: mark the 4 corners",
     "bullets": ["Use the pen to mark TL, TR, BR, BL on the camera view (left).",
                 "Then draw the same corners on the rectangle (right)."],
     "exercise": True},
    {"type": "bullets",
     "title": "4. Summary",
     "bullets": [
         "A fixed camera + 4 calibration points give the image-to-board mapping.",
         "NEXT = left click, PREVIOUS = right click, at the pointer position.",
         "Limits: lighting, pointer far from the board (parallax), lens distortion."]},
]


def _title(page, text):
    fill_rect(page, 0, 0, page.shape[1], 70, (235, 225, 215))
    fill_rect(page, 0, 66, page.shape[1], 70, (200, 132, 40))
    put_text(page, text, 40, 46, 1.1, TEXT_DARK, 2)


def _bullets(page, bullets, x, y, line_gap=52, scale=0.85):
    for b in bullets:
        fill_rect(page, x, y - 12, x + 10, y - 2, (200, 132, 40))
        put_text(page, b, x + 28, y, scale, TEXT_DARK, 1)
        y += line_gap


def _arrow(page, x0, y, x1, color=(80, 70, 65)):
    draw_segment(page, x0, y, x1 - 12, y, 3, color)
    fill_polygon_convex(page, [(x1, y), (x1 - 18, y - 11), (x1 - 18, y + 11)], color)


def _poly_outline(page, pts, color, r=2.5):
    for a, b in zip(pts, pts[1:] + pts[:1]):
        draw_segment(page, a[0], a[1], b[0], b[1], r, color)


def _render_page(spec, w, h):
    page = np.full((h, w, 3), PAPER, np.uint8)
    _title(page, spec["title"])

    if spec["type"] == "bullets":
        _bullets(page, spec["bullets"], 70, 150, 70, 0.9)

    elif spec["type"] == "pipeline":
        n = len(spec["steps"])
        box_w, gap = 170, 40
        x = (w - (n * box_w + (n - 1) * gap)) // 2
        y0, y1 = 190, 290
        for i, label in enumerate(spec["steps"]):
            fill_rect(page, x, y0, x + box_w, y1, (230, 205, 170))
            rect_outline(page, x, y0, x + box_w, y1, (200, 132, 40), 3)
            words = label.split(" ", 1)
            if len(words) == 2:
                put_text_center(page, words[0], (x, y0, x + box_w, y0 + 55), 0.7, TEXT_DARK, 2)
                put_text_center(page, words[1], (x, y0 + 45, x + box_w, y1), 0.7, TEXT_DARK, 2)
            else:
                put_text_center(page, label, (x, y0, x + box_w, y1), 0.7, TEXT_DARK, 2)
            if i < n - 1:
                _arrow(page, x + box_w + 4, (y0 + y1) // 2, x + box_w + gap - 4)
            x += box_w + gap
        put_text_center(page, spec["caption"], (0, 340, w, 400), 0.8, (90, 80, 75), 1)

    elif spec["type"] == "homography":
        _bullets(page, spec["bullets"], 70, 125, 48, 0.8)
        quad = [(150, 290), (470, 270), (520, 470), (110, 480)]      # vue camera
        rect = [(780, 270), (1180, 270), (1180, 500), (780, 500)]    # tableau
        fill_polygon_convex(page, quad, (235, 215, 190))
        fill_polygon_convex(page, rect, (235, 215, 190))
        _poly_outline(page, quad, (200, 132, 40))
        _poly_outline(page, rect, (200, 132, 40))
        _arrow(page, 540, 385, 740)
        put_text_center(page, "H (3x3)", (540, 340, 740, 375), 0.8, TEXT_DARK, 2)
        put_text_center(page, "Camera view", (110, 500, 520, 540), 0.7, (90, 80, 75), 1)
        put_text_center(page, "Board (1280 x 720)", (780, 520, 1180, 560), 0.7, (90, 80, 75), 1)
        if not spec.get("exercise"):
            for (x, y), name in zip(quad, ("TL", "TR", "BR", "BL")):
                put_text(page, name, x - 4, y - 12, 0.7, (60, 60, 200), 2)
            for (x, y), name in zip(rect, ("TL", "TR", "BR", "BL")):
                put_text(page, name, x - 4, y - 12, 0.7, (60, 60, 200), 2)

    return page


def build_lesson_pages(width, height):
    """Rend les pages de la lecon (images BGR de taille width x height)."""
    return [_render_page(spec, width, height) for spec in LESSON]
