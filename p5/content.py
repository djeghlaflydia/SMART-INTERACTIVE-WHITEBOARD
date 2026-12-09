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
    fill_disc,
    fill_polygon_convex,
    fill_rect,
    fill_round_rect,
    line_aa,
    round_rect_outline,
    shadow_round_rect,
    vertical_gradient,
)
from .ui import (
    BLUE, BORDER, FONT_SCRIPT, INK, INK_DIM, NAVY, PASTEL_BLUE, PASTEL_PURPLE,
    PURPLE, RED, TEXT_DARK, WHITE, PAPER, put_text, put_text_center,
)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
DOC_EXTENSIONS = (".pdf", ".txt", ".md") + IMAGE_EXTENSIONS
MAX_IMAGE_SIDE = 3840         # les tres grandes images (>4K) sont reduites proprement au chargement


# ======================================================================
# Images
# ======================================================================

def _sample_sunrise(w=960, h=540):
    img = np.zeros((h, w, 3), np.uint8)
    vertical_gradient(img, 0, 0, w, int(h * 0.7), (214, 140, 70), (120, 180, 250))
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
    colors = [(214, 91, 47), (48, 64, 184), (206, 52, 104), (40, 150, 215)]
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


def load_single_image(path):
    """Charge une image depuis un fichier en BGR uint8 haute qualite."""
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    m = max(h, w)
    if m > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / float(m)
        img = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    return img


def load_images(folder=None):
    """
    Charge uniquement les vraies images du dossier (png, jpg, bmp, webp) en BGR uint8.
    Retourne une liste vide s'il n'y a aucune image reelle.
    """
    images = []
    if folder and os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            img = load_single_image(os.path.join(folder, name))
            if img is not None:
                images.append((os.path.splitext(name)[0], img))

    return images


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
    """En-tete de page : titre manuscrit marine + trait d'accent bleu."""
    put_text(page, text, 44, 52, 1.35, NAVY, 2, FONT_SCRIPT)
    fill_round_rect(page, 44, 66, 44 + 90, 71, 2.5, BLUE)


def _bullets(page, bullets, x, y, line_gap=52, scale=0.85):
    for b in bullets:
        fill_disc(page, x + 5, y - 8, 5.5, BLUE)
        put_text(page, b, x + 28, y, scale, INK, 1)
        y += line_gap


def _arrow(page, x0, y, x1, color=NAVY):
    line_aa(page, x0, y, x1 - 8, y, 3.5, color)
    line_aa(page, x1, y, x1 - 14, y - 9, 3.5, color)
    line_aa(page, x1, y, x1 - 14, y + 9, 3.5, color)


def _poly_outline(page, pts, color, r=2.5):
    for a, b in zip(pts, pts[1:] + pts[:1]):
        line_aa(page, a[0], a[1], b[0], b[1], 2 * r, color)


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
            shadow_round_rect(page, x, y0, x + box_w, y1, 16, blur=12, dy=4)
            fill_round_rect(page, x, y0, x + box_w, y1, 16, PASTEL_BLUE)
            round_rect_outline(page, x, y0, x + box_w, y1, 16, BLUE, 2.5)
            words = label.split(" ", 1)
            if len(words) == 2:
                put_text_center(page, words[0], (x, y0, x + box_w, y0 + 55), 0.62, NAVY, 1, FONT_SCRIPT)
                put_text_center(page, words[1], (x, y0 + 45, x + box_w, y1), 0.62, NAVY, 1, FONT_SCRIPT)
            else:
                put_text_center(page, label, (x, y0, x + box_w, y1), 0.62, NAVY, 1, FONT_SCRIPT)
            if i < n - 1:
                _arrow(page, x + box_w + 4, (y0 + y1) // 2, x + box_w + gap - 4)
            x += box_w + gap
        put_text_center(page, spec["caption"], (0, 340, w, 400), 0.75, INK_DIM, 1)

    elif spec["type"] == "homography":
        _bullets(page, spec["bullets"], 70, 125, 48, 0.8)
        quad = [(150, 290), (470, 270), (520, 470), (110, 480)]      # vue camera
        rect = [(780, 270), (1180, 270), (1180, 500), (780, 500)]    # tableau
        for shape in (quad, rect):
            xs = [q[0] for q in shape]
            ys = [q[1] for q in shape]
            shadow_round_rect(page, min(xs), min(ys), max(xs), max(ys), 6, blur=10, dy=4,
                              strength=0.10)
        fill_polygon_convex(page, quad, PASTEL_PURPLE)
        fill_polygon_convex(page, rect, PASTEL_PURPLE)
        _poly_outline(page, quad, PURPLE)
        _poly_outline(page, rect, PURPLE)
        _arrow(page, 540, 385, 740)
        put_text_center(page, "H (3x3)", (540, 330, 740, 375), 0.9, NAVY, 1, FONT_SCRIPT)
        put_text_center(page, "Camera view", (110, 500, 520, 540), 0.62, INK_DIM, 1)
        put_text_center(page, "Board (1280 x 720)", (780, 520, 1180, 560), 0.62, INK_DIM, 1)
        if not spec.get("exercise"):
            for (x, y), name in zip(quad, ("TL", "TR", "BR", "BL")):
                put_text(page, name, x - 4, y - 12, 0.7, RED, 2)
            for (x, y), name in zip(rect, ("TL", "TR", "BR", "BL")):
                put_text(page, name, x - 4, y - 12, 0.7, RED, 2)

    return page


def build_lesson_pages(width, height):
    """Rend les pages de la lecon (images BGR de taille width x height)."""
    return [_render_page(spec, width, height) for spec in LESSON]


def _fit_image_to_page(img, width, height):
    """Place une image centree sur une page PAPER de taille width x height."""
    page = np.full((height, width, 3), PAPER, np.uint8)
    ih, iw = img.shape[:2]
    pad = 20
    scale = min((width - 2 * pad) / float(iw), (height - 2 * pad) / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    ox = (width - nw) // 2
    oy = (height - nh) // 2
    page[oy:oy + nh, ox:ox + nw] = resized
    return page


def _render_text_pages(title, text, width, height):
    """Découpe un texte (TXT/MD/PDF) en pages lisibles de taille width x height."""
    from .ui import wrap_text
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            lines.append("")
        else:
            lines.extend(wrap_text(s, 78))

    per_page = max(6, (height - 130) // 34)
    chunks = [lines[i:i + per_page] for i in range(0, max(1, len(lines)), per_page)]
    pages = []
    for idx, chunk in enumerate(chunks):
        page = np.full((height, width, 3), PAPER, np.uint8)
        hdr = f"{title} ({idx + 1}/{len(chunks)})" if len(chunks) > 1 else title
        _title(page, hdr[:52])
        y = 122
        for line in chunk:
            if line:
                is_heading = line.startswith("#")
                txt = line.lstrip("# ").strip() if is_heading else line
                col = NAVY if is_heading else INK
                sc = 0.78 if is_heading else 0.65
                th = 2 if is_heading else 1
                put_text(page, txt, 56, y, sc, col, th)
            y += 34
        pages.append(page)
    return pages


def load_document_pages(path, width, height):
    """Charge un document reel (.pdf, .txt, .md, ou image) en liste de pages BGR."""
    if not path or not os.path.isfile(path):
        return []
    ext = os.path.splitext(path)[1].lower()
    name = os.path.splitext(os.path.basename(path))[0]

    if ext in IMAGE_EXTENSIONS:
        img = load_single_image(path)
        return [_fit_image_to_page(img, width, height)] if img is not None else []

    if ext in (".txt", ".md"):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            return _render_text_pages(name, text, width, height)
        except OSError:
            return []

    if ext == ".pdf":
        # 1) Rendu haute resolution des pages PDF via macOS PDFKit (swift)
        try:
            import shutil
            import subprocess
            import tempfile
            if os.path.isfile("/usr/bin/swift"):
                tmp_dir = tempfile.mkdtemp(prefix="wb_pdf_")
                try:
                    swift_code = (
                        "import Foundation\nimport PDFKit\nimport AppKit\n"
                        "let url = URL(fileURLWithPath: CommandLine.arguments[1])\n"
                        "let outDir = CommandLine.arguments[2]\n"
                        "if let doc = PDFDocument(url: url) {\n"
                        "  for i in 0..<doc.pageCount {\n"
                        "    guard let page = doc.page(at: i) else { continue }\n"
                        "    let rect = page.bounds(for: .mediaBox)\n"
                        "    let scale: CGFloat = min(2.5, max(1.5, 1800.0 / max(rect.width, 1.0)))\n"
                        "    let sz = NSSize(width: rect.width * scale, height: rect.height * scale)\n"
                        "    let img = page.thumbnail(of: sz, for: .mediaBox)\n"
                        "    if let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),\n"
                        "       let png = rep.representation(using: .png, properties: [:]) {\n"
                        "      let outPath = String(format: \"%@/page_%04d.png\", outDir, i)\n"
                        "      try? png.write(to: URL(fileURLWithPath: outPath))\n"
                        "    }\n"
                        "  }\n"
                        "}\n"
                    )
                    res = subprocess.run(
                        ["/usr/bin/swift", "-e", swift_code, path, tmp_dir],
                        capture_output=True, timeout=25,
                    )
                    if res.returncode == 0:
                        pngs = sorted(f for f in os.listdir(tmp_dir) if f.endswith(".png"))
                        pages = []
                        for f in pngs:
                            im = cv2.imread(os.path.join(tmp_dir, f))
                            if im is not None:
                                pages.append(_fit_image_to_page(im, width, height))
                        if pages:
                            return pages
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass

        # 2) Repli : pypdf pour extraire le texte par page
        try:
            import pypdf
            reader = pypdf.PdfReader(path)
            pages = []
            for idx, pdf_page in enumerate(reader.pages):
                txt = (pdf_page.extract_text() or "").strip()
                if not txt:
                    txt = f"(Page {idx + 1} - no extractable text)"
                pages.extend(_render_text_pages(f"{name} - p.{idx + 1}", txt, width, height))
            if pages:
                return pages
        except Exception:
            pass
    return []


def load_documents_from_folder(folder, width, height):
    """Charge le premier document reel trouve dans un dossier (ou [] si vide)."""
    if not folder or not os.path.isdir(folder):
        return "", []
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith(DOC_EXTENSIONS):
            full = os.path.join(folder, name)
            pages = load_document_pages(full, width, height)
            if pages:
                return os.path.splitext(name)[0], pages
    return "", []
