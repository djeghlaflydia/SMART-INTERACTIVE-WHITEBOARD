"""
find_remote_codes.py - Trouve les VRAIS codes envoyes par la telecommande.

Le sujet demande : "Identify the actual key codes produced by the remote" et
"Document the two detected codes and the event-to-click mapping".

Lancer depuis la racine du projet :
    python -m tools.find_remote_codes

Mode d'emploi :
  1. Branchez le dongle de la telecommande, cliquez une fois sur la fenetre
     (elle doit avoir le focus pour recevoir les touches).
  2. Appuyez plusieurs fois sur NEXT, puis plusieurs fois sur PREVIOUS.
  3. Appuyez sur Q (clavier) pour terminer : un tableau est affiche et
     enregistre dans remote_codes.txt -> a copier dans le rapport.

Un code marque "NON RECONNU" doit etre ajoute a p3/remote.py.
"""

import os
import sys
from collections import OrderedDict

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from p3.remote import LEFT_CLICK, RIGHT_CLICK, detecter_action   # noqa: E402
from p5.ui import put_text                                       # noqa: E402

WINDOW = "Remote key codes"
QUIT_KEYS = (ord("q"), ord("Q"), 27)

# Noms lisibles des touches speciales (valeurs de cv2.waitKeyEx selon l'OS)
KNOWN_NAMES = {
    2228224: "Page Down (Windows)", 2162688: "Page Up (Windows)",
    2555904: "Right arrow (Windows)", 2424832: "Left arrow (Windows)",
    2621440: "Down arrow (Windows)", 2490368: "Up arrow (Windows)",
    65366: "Page Down (Linux)", 65365: "Page Up (Linux)",
    65363: "Right arrow (Linux)", 65361: "Left arrow (Linux)",
    65364: "Down arrow (Linux)", 65362: "Up arrow (Linux)",
    63277: "Page Down (macOS)", 63276: "Page Up (macOS)",
}


def describe(code):
    """Nom lisible d'un code de touche."""
    if code in KNOWN_NAMES:
        return KNOWN_NAMES[code]
    if 32 <= code < 127:
        return f"character '{chr(code)}'"
    return "other key"


def action_name(code):
    action = detecter_action(code)
    if action == LEFT_CLICK:
        return "LEFT_CLICK (NEXT)"
    if action == RIGHT_CLICK:
        return "RIGHT_CLICK (PREVIOUS)"
    return "NON RECONNU"


def build_table(counts):
    lines = [f"{'code':>9} | {'times':>5} | {'key':<24} | action in p3/remote.py",
             "-" * 72]
    for code, n in counts.items():
        lines.append(f"{code:>9} | {n:>5} | {describe(code):<24} | {action_name(code)}")
    return "\n".join(lines)


def draw(counts, last):
    img = np.full((420, 760, 3), 35, np.uint8)
    put_text(img, "Press NEXT and PREVIOUS on the remote (click this window first)",
             20, 34, 0.6, (255, 255, 255), 1)
    put_text(img, "Q = finish and print the table", 20, 62, 0.55, (180, 180, 180), 1)
    if last is not None:
        color = (90, 220, 90) if action_name(last) != "NON RECONNU" else (60, 60, 230)
        put_text(img, f"Last key: {last}  ({describe(last)})", 20, 110, 0.75, color, 2)
        put_text(img, f"-> {action_name(last)}", 20, 145, 0.75, color, 2)
    y = 195
    for code, n in list(counts.items())[-8:]:
        put_text(img, f"{code:>9}  x{n:<3} {describe(code)}", 20, y, 0.55, (230, 230, 230), 1)
        y += 26
    return img


def main():
    counts = OrderedDict()
    last = None
    cv2.namedWindow(WINDOW)
    print(__doc__)
    try:
        while True:
            cv2.imshow(WINDOW, draw(counts, last))
            key = cv2.waitKeyEx(50)
            if key == -1:
                continue
            if key in QUIT_KEYS:
                break
            counts[key] = counts.get(key, 0) + 1
            last = key
            print(f"key code {key}  ->  {describe(key)}  ->  {action_name(key)}")
    finally:
        cv2.destroyAllWindows()

    if counts:
        table = build_table(counts)
        print("\n" + table)
        path = os.path.join(ROOT, "remote_codes.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(table + "\n")
        print(f"\nTable saved in {path}")
    else:
        print("No key received (did the window have the focus?).")


if __name__ == "__main__":
    main()
