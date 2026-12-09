"""
test_p1.py — Tests automatiques de P1 (MediaPipeHandDetector + PointerStabilizer).

Lancer :  python3 tests/test_p1.py
"""

from dataclasses import dataclass
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from p1 import (  # noqa: E402
    Detection,
    MediaPipeHandDetector,
    PointerStabilizer,
    PointerTracker,
    load_config,
)

rng = np.random.default_rng(0)
passed = failed = 0


def check(name, cond, info=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  [OK]    {name} {info}")
    else:
        failed += 1
        print(f"  [ECHEC] {name} {info}")


@dataclass
class _FakeLandmark:
    x: float
    y: float
    z: float = 0.0


@dataclass
class _FakeCategory:
    category_name: str
    score: float


class _FakeResult:
    def __init__(self, hand_landmarks=None, handedness=None):
        self.hand_landmarks = hand_landmarks or []
        self.handedness = handedness or []


class _FakeLandmarker:
    def __init__(self, result):
        self._result = result
        self.closed = False

    def detect_for_video(self, mp_image, timestamp_ms):
        return self._result

    def close(self):
        self.closed = True


def _make_fake_landmarks(index_xy=(0.75, 0.25), palm_xy=(0.50, 0.50)):
    lms = [_FakeLandmark(palm_xy[0], palm_xy[1]) for _ in range(21)]
    lms[8] = _FakeLandmark(index_xy[0], index_xy[1])
    return lms


print("\n1) MediaPipeHandDetector — image vide / sans main")
cfg = load_config(os.path.join(ROOT, "config.json"))
det = MediaPipeHandDetector(**cfg["detection"])
blank = np.full((480, 640, 3), 230, dtype=np.uint8)
res_blank = det.detect(blank)
check("aucune détection sur image unie", not res_blank.found, f"reason={res_blank.reason}")

res_empty = det.detect(np.zeros((0, 0, 3), dtype=np.uint8))
check("image vide gérée proprement", not res_empty.found, f"reason={res_empty.reason}")
det.close()

print("\n2) MediaPipeHandDetector — mapping landmarks -> curseur")
fake_lms = _make_fake_landmarks(index_xy=(0.75, 0.25), palm_xy=(0.50, 0.50))
fake_res = _FakeResult(
    hand_landmarks=[fake_lms],
    handedness=[[_FakeCategory("Right", 0.98)]],
)
det2 = MediaPipeHandDetector(**cfg["detection"])
det2._landmarker.close()
det2._landmarker = _FakeLandmarker(fake_res)

frame = np.zeros((480, 640, 3), dtype=np.uint8)
out_tip = det2.detect(frame)
check(
    "index_tip -> coordonnées caméra (480.0, 120.0)",
    out_tip.found and abs(out_tip.x - 480.0) < 1e-3 and abs(out_tip.y - 120.0) < 1e-3,
    f"pos=({out_tip.x:.1f}, {out_tip.y:.1f})",
)
check("handedness et confiance renseignés", out_tip.handedness == "Right" and out_tip.confidence > 0.9)
check("hand_bbox renseigné", out_tip.hand_bbox is not None, f"bbox={out_tip.hand_bbox}")

det2.set_pointer_mode("palm_center")
out_palm = det2.detect(frame)
check(
    "palm_center -> coordonnées caméra (320.0, 240.0)",
    out_palm.found and abs(out_palm.x - 320.0) < 1e-3 and abs(out_palm.y - 240.0) < 1e-3,
    f"pos=({out_palm.x:.1f}, {out_palm.y:.1f})",
)
det2.close()
check("close() libère le landmarker", det2._landmarker is None)

print("\n3) PointerTracker.process_frame — intégration")
tracker = PointerTracker(config=cfg)
state = tracker.process_frame(blank)
check("process_frame sur image unie -> LOST", not state.valid and state.status == "LOST")
tracker.stop()

print("\n4) Stabilisateur EMA")
stab = PointerStabilizer(filter_type="ema", alpha_min=0.25, alpha_max=0.9,
                         speed_scale=25.0, dead_zone=1.5, max_lost_frames=5, max_jump=150.0)
raw_pts = []
smooth_pts = []
for i in range(60):
    rx, ry = 300.0 + rng.normal(0, 2.0), 200.0 + rng.normal(0, 2.0)
    raw_pts.append((rx, ry))
    s = stab.update(Detection(found=True, x=rx, y=ry, source="mediapipe"), i, (640, 480))
    smooth_pts.append((s.x, s.y))
raw_std = float(np.sqrt(np.var([p[0] for p in raw_pts]) + np.var([p[1] for p in raw_pts])))
smooth_std = float(np.sqrt(np.var([p[0] for p in smooth_pts[10:]]) + np.var([p[1] for p in smooth_pts[10:]])))
check("tremblement réduit", smooth_std < raw_std, f"brut={raw_std:.2f} -> lissé={smooth_std:.2f}")

statuses = [stab.update(Detection(found=False), 60 + k, (640, 480)).status for k in range(8)]
check("HOLD puis LOST", statuses[:5] == ["HOLD"] * 5 and statuses[5:] == ["LOST"] * 3, str(statuses))

print("\n5) Stabilisateur Kalman 2D")
k_stab = PointerStabilizer(filter_type="kalman", dead_zone=2.0, max_lost_frames=5,
                           max_jump=150.0, kalman_q=0.05, kalman_r_still=80.0, kalman_r_move=1.8)
k_raw, k_smooth = [], []
for i in range(60):
    rx, ry = 250.0 + rng.normal(0, 2.2), 180.0 + rng.normal(0, 2.2)
    k_raw.append((rx, ry))
    s = k_stab.update(Detection(found=True, x=rx, y=ry, source="mediapipe"), i, (640, 480))
    k_smooth.append((s.x, s.y))
kr = float(np.sqrt(np.var([p[0] for p in k_raw]) + np.var([p[1] for p in k_raw])))
ks = float(np.sqrt(np.var([p[0] for p in k_smooth[10:]]) + np.var([p[1] for p in k_smooth[10:]])))
check("Kalman réduit le tremblement", ks < kr, f"brut={kr:.2f} -> lissé={ks:.2f}")

print(f"\nRésultat : {passed} réussis, {failed} échoués")
sys.exit(1 if failed else 0)
