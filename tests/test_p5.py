"""
test_p5.py - Tests de P5 sans camera ni ecran.

Lancer depuis la racine du projet :   python -m tests.test_p5
(ajouter --png pour ecrire des captures d'ecran dans logs/p5_*.png)

P5 est pilote par le VRAI InteractionManager de P4 : un clic est simule
en envoyant la touche 'n' (NEXT = clic gauche) ou 'p' (PREVIOUS = clic droit)
a manager.step(), exactement comme le fait la telecommande.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from p4 import InteractionManager, UIZoneManager                      # noqa: E402
from p5 import WhiteboardApp                                          # noqa: E402
from p5.app import W, H                                               # noqa: E402
from p5.draw_ops import resize_bilinear, capsule_region              # noqa: E402


class Identity:
    """Transformateur identite : coordonnees camera = coordonnees tableau."""

    def transform_clamped(self, x, y):
        inside = 0 <= x < W and 0 <= y < H
        return min(max(x, 0.0), W - 1.0), min(max(y, 0.0), H - 1.0), inside


class Sim:
    """Simule pointeur + telecommande, et pilote l'application."""

    def __init__(self):
        self.zones = UIZoneManager()
        self.app = WhiteboardApp(self.zones)
        self.manager = InteractionManager(Identity(), ui_zones=self.zones)
        self.manager.on_event(self.app.handle_event)
        self.t = 1000.0

    def _step(self, x, y, key=-1):
        self.t += 1.0                              # > anti-rebond
        snap, ev = self.manager.step((x, y), key_code=key, now=self.t)
        self.app.update(snap)
        self.app.render(snap)                      # doit toujours fonctionner
        return snap, ev

    def move(self, x, y):
        return self._step(x, y)

    def left(self, x, y):
        return self._step(x, y, ord("n"))

    def right(self, x, y):
        return self._step(x, y, ord("p"))

    def press(self, button_id):
        """Clic gauche au centre du bouton (retrouve via les zones P4)."""
        for z in self.zones.zones():
            if z.zone_id == button_id:
                return self.left(z.x + z.width / 2, z.y + z.height / 2)
        raise AssertionError(f"bouton introuvable : {button_id}")

    def shot(self, name):
        if "--png" in sys.argv:
            import cv2
            os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
            cv2.imwrite(os.path.join(ROOT, "logs", f"p5_{name}.png"), self.app.render())


def ink(layer):
    return int(layer.alpha.sum())


# ----------------------------------------------------------------------
def test_primitives():
    # bilineaire = OpenCV (a +-1 niveau pres)
    import cv2
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    for (nw, nh) in [(100, 80), (20, 15), (53, 37), (211, 190)]:
        ours = resize_bilinear(img, nw, nh).astype(int)
        ref = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(int)
        assert np.abs(ours - ref).max() <= 2, (nw, nh, np.abs(ours - ref).max())
    # un disque de rayon r a une aire proche de pi r^2
    x0, y0, x1, y1, mask = capsule_region(200, 200, 100, 100, 100, 100, 20)
    assert abs(mask.sum() - np.pi * 400) < 0.05 * np.pi * 400
    print("OK  primitives NumPy (bilineaire = OpenCV, disque)")


def test_menu_et_navigation():
    s = Sim()
    assert s.app.screen == "menu"
    s.shot("menu")
    s.press("goto:draw")
    assert s.app.screen == "draw"
    s.press("home")
    assert s.app.screen == "menu"
    for name in ("images", "lesson", "objects", "help"):
        s.press(f"goto:{name}")
        assert s.app.screen == name
        s.shot(name)
        s.press("home") if name != "help" else s.right(600, 400)
        assert s.app.screen == "menu"
    print("OK  menu principal et navigation (5 ecrans)")


def test_dessin():
    s = Sim()
    s.press("goto:draw")
    layer = s.app.draw_layer

    # NEXT sur le tableau : stylo baisse, il suit le pointeur, NEXT l'arrete
    s.left(300, 300)
    assert s.app.pen_down
    for i in range(1, 30):
        s.move(300 + 10 * i, 300 + 3 * i)
    n1 = ink(layer)
    assert n1 > 500
    s.left(600, 400)
    assert not s.app.pen_down
    s.move(700, 450)
    assert ink(layer) == n1                      # plus de trace
    assert len(layer.strokes) == 1

    # deux couleurs / deux epaisseurs
    s.press("popup:color"); s.press("color:2")
    assert s.app.color_idx == 2
    s.press("popup:thick"); s.press("thick:2")
    s.left(300, 500)
    for i in range(1, 20):
        s.move(300 + 12 * i, 500)
    s.left(540, 500)
    assert len(layer.strokes) == 2
    colors = {tuple(st["color"]) for st in layer.strokes}
    assert len(colors) == 2                      # couleurs differentes
    assert layer.strokes[0]["radius"] != layer.strokes[1]["radius"]
    s.shot("dessin")

    # gomme : retire de l'encre
    before = ink(layer)
    s.press("eraser")
    s.left(500, 500)
    for i in range(1, 6):
        s.move(500 + 5 * i, 500)
    s.left(530, 500)
    assert ink(layer) < before

    # annuler (bouton puis clic droit) et effacer tout
    s.press("undo")
    s.right(640, 400)
    s.press("clear")
    assert layer.is_empty() and ink(layer) == 0
    print("OK  dessin : stylo, 2 couleurs, 2 epaisseurs, gomme, annuler, effacer")


def test_clic_droit_arrete_le_stylo():
    s = Sim()
    s.press("goto:draw")
    s.left(300, 300)
    s.move(400, 320)
    assert s.app.pen_down
    s.right(400, 320)                            # 1er clic droit : stylo leve
    assert not s.app.pen_down and len(s.app.draw_layer.strokes) == 1
    s.right(400, 320)                            # 2e : annule le trait
    assert len(s.app.draw_layer.strokes) == 0
    print("OK  clic droit : stylo leve puis annulation")


def test_perte_du_pointeur():
    s = Sim()
    s.press("goto:draw")
    s.left(300, 300)
    s.move(350, 300)
    n = len(s.app.draw_layer.strokes)
    # le pointeur disparait (None) puis revient loin : nouveau trait, pas de trait parasite
    for _ in range(3):
        s.t += 1
        snap, _ = s.manager.step(None, now=s.t)
        s.app.update(snap)
    s.move(900, 500)
    s.move(910, 505)
    pts = [p for st in s.app.draw_layer.strokes for p in st["points"]]
    assert all(not (400 < x < 850) for x, _ in pts)           # aucun trait entre les deux
    assert len(s.app.draw_layer.strokes) > n
    print("OK  perte du pointeur pendant le dessin")


def test_images_et_zoom():
    s = Sim()
    s.press("goto:images")
    app = s.app
    # Charger une vraie image supplementaire (flower.png ou autre) pour tester Prev/Next + dessin + zoom
    img_path = os.path.join(ROOT, "assets", "images", "flower.png")
    if os.path.isfile(img_path):
        app._load_file_into_mode(img_path, "images")
        app._relayout()
    if len(app.images) == 0:
        # Si aucune image reelle sur disque, verifier l'etat interactif vide
        s.left(640, 400)
        assert app.file_browser is not None
        s.press("fb:close")
        return
    assert app.zoom == 1.0
    # Mode dessin par defaut sur l'image : tracer avec une couleur
    s.press("popup:color"); s.press("color:1")
    app.pen_press(300, 300)
    s.move(450, 360)
    app.pen_release()
    assert ink(app.image_layers[app.img_index]) > 100
    # Rotation 90 deg + passage en mode Move pour zoom/deplacement
    s.press("img:rotate")
    s.press("img:mode")
    assert app.img_tool_mode == "move"
    s.press("zoom:in")
    assert abs(app.zoom - 1.5) < 1e-6
    s.left(900, 300)                             # clic gauche : zoom avant la ou on pointe
    assert app.zoom > 2.0
    s.right(600, 400)                            # clic droit : zoom arriere
    z = app.zoom
    s.press("zoom:out")
    assert app.zoom < z
    s.press("zoom:reset")
    assert app.zoom == 1.0
    print("OK  images : upload reel, dessin couleur, rotation, zoom avant/arriere, vue d'origine")


def test_lecon():
    import tempfile
    s = Sim()
    s.press("goto:lesson")
    app = s.app
    if not app.pages:
        # Clic sur la carte vide ouvre le navigateur de documents
        s.left(640, 400)
        assert app.file_browser is not None
        s.press("fb:close")
    # Charger un vrai document multi-pages (.md)
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tf:
        for idx in range(1, 50):
            tf.write(f"# Section {idx}\nReal content line {idx} for interactive annotation.\n")
        doc_path = tf.name
    try:
        app._load_file_into_mode(doc_path, "lesson")
        app._relayout()
        n = len(app.pages)
        assert n >= 3 and app.page == 0
        for k in range(1, n):
            s.press("page:next")
            assert app.page == k
        s.press("page:next")
        assert app.page == n - 1                 # pas de depassement
        s.press("page:prev")
        p = app.page
        s.left(200, 350)
        for i in range(1, 15):
            s.move(200 + 20 * i, 350 + 2 * i)
        s.left(500, 380)
        assert ink(app.page_layers[app.page]) > 300
        s.press("page:next")
        assert ink(app.page_layers[app.page]) == 0
        s.press("page:prev")
        assert app.page == p and ink(app.page_layers[p]) > 300
        s.right(640, 400)                        # clic droit : page precedente
        assert app.page == p - 1
    finally:
        os.unlink(doc_path)
    print("OK  lecon : chargement document reel, navigation, annotation par page, clic droit = page precedente")


def test_objets():
    s = Sim()
    s.press("goto:objects")
    app = s.app
    sq = app.objects[0]
    x0, y0 = sq["x"], sq["y"]
    s.left(x0 + 10, y0 + 10)                     # NEXT : saisir
    assert app.held == 0
    s.move(500, 450)
    assert abs(sq["x"] - 500) < 1 and abs(sq["y"] - 450) < 1
    s.left(500, 450)                             # NEXT : deposer
    assert app.held is None
    s.shot("objets")
    s.move(900, 200)
    assert abs(sq["x"] - 500) < 1                # il ne suit plus
    s.left(500, 450)
    s.move(700, 300)
    s.right(700, 300)                            # PREVIOUS : reposer
    assert app.held is None and (sq["x"], sq["y"]) == (x0, y0)
    s.left(5, 650)                               # clic dans le vide : rien
    assert app.held is None
    print("OK  objets : saisir / deplacer / deposer / reposer")


def test_reset_et_home():
    s = Sim()
    s.press("goto:draw")
    s.left(300, 300); s.move(400, 400); s.left(400, 400)
    s.press("popup:color"); s.press("color:3")
    s.press("reset")
    assert s.app.screen == "menu"
    assert s.app.draw_layer.is_empty() and s.app.color_idx == 0
    # zones du menu bien reenregistrees
    ids = {z.zone_id for z in s.zones.zones()}
    assert "goto:draw" in ids and "canvas" not in ids
    print("OK  Home et Reset")


def test_palette_se_ferme():
    s = Sim()
    s.press("goto:draw")
    s.press("popup:color")
    assert s.app.popup == "color"
    s.left(640, 500)                             # clic ailleurs : ferme sans dessiner
    assert s.app.popup is None and not s.app.pen_down
    s.press("popup:thick")
    s.right(640, 500)                            # clic droit ferme aussi
    assert s.app.popup is None
    print("OK  palettes : fermeture par clic ailleurs / clic droit")


def test_pointeur_hors_tableau_et_boutons_inactifs():
    s = Sim()
    s.press("goto:lesson")
    s.press("page:prev")                         # desactive a la page 1 : ignore
    assert s.app.page == 0
    snap, ev = s.left(-50, 300)                  # hors tableau : pas de clic (clamp desactive)
    assert ev is None
    print("OK  bouton inactif et pointeur hors tableau")


def test_rendu_toujours_valide():
    s = Sim()
    img = s.app.render()
    assert img.shape == (H, W, 3) and img.dtype == np.uint8
    for name in ("draw", "images", "lesson", "objects", "help"):
        s.press(f"goto:{name}")
        img = s.app.render()
        assert img.shape == (H, W, 3)
        s.press("home") if name != "help" else s.right(600, 400)
    print("OK  rendu 1280x720 pour chaque ecran")


def test_active_click_et_chargement_reel():
    import tempfile
    from p5.content import load_document_pages, load_single_image
    s = Sim()
    s.press("goto:draw")

    # Active-click press/release
    s.app.pen_press(300, 300)
    assert s.app.pen_down
    s.move(400, 350)
    assert ink(s.app.draw_layer) > 100
    s.app.pen_release()
    assert not s.app.pen_down

    # Chargement document texte reel + navigateur in-app
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tf:
        tf.write("# My Real Document\nLine 1 of content\nLine 2 of content\n")
        doc_path = tf.name
    try:
        pages = load_document_pages(doc_path, 1280, 574)
        assert len(pages) == 1 and pages[0].shape == (574, 1280, 3)
        s.press("goto:lesson")
        s.press("doc:load")
        assert s.app.file_browser is not None
        s.app.render()
        s.press("fb:close")
        assert s.app.file_browser is None
        s.app._load_file_into_mode(doc_path, "lesson")
        assert len(s.app.pages) == 1 and s.app.doc_name != "Built-in lesson"
    finally:
        os.unlink(doc_path)

    # Chargement image reelle
    img_path = os.path.join(ROOT, "assets", "images", "flower.png")
    if os.path.isfile(img_path):
        loaded = load_single_image(img_path)
        assert loaded is not None and loaded.ndim == 3
    print("OK  active-click drawing, navigateur de fichiers et chargement document/image")


if __name__ == "__main__":
    test_primitives()
    test_menu_et_navigation()
    test_dessin()
    test_clic_droit_arrete_le_stylo()
    test_perte_du_pointeur()
    test_images_et_zoom()
    test_lecon()
    test_objets()
    test_reset_et_home()
    test_palette_se_ferme()
    test_pointeur_hors_tableau_et_boutons_inactifs()
    test_rendu_toujours_valide()
    test_active_click_et_chargement_reel()
    print("\nTous les tests P5 sont passes.")
