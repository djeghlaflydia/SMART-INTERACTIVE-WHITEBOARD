"""
detector.py — Hand detection and cursor positioning via MediaPipe HandLandmarker.

Uses the modern MediaPipe Tasks API (HandLandmarker in VIDEO mode) to detect
21 hand landmarks and map the index fingertip (or palm center) directly to
full-resolution camera pixel coordinates.
"""

from dataclasses import dataclass
import os
import time
from typing import List, Optional, Tuple
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_REL_PATH = os.path.join("assets", "models", "hand_landmarker.task")

INDEX_FINGER_TIP = 8
PALM_INDICES = (0, 5, 9, 13, 17)

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ensure_hand_landmarker_model(model_path: Optional[str] = None) -> str:
    """Resolve the HandLandmarker .task model path, downloading it if missing."""
    rel_or_abs = model_path or DEFAULT_MODEL_REL_PATH
    resolved = (
        rel_or_abs
        if os.path.isabs(rel_or_abs)
        else os.path.join(_project_root(), rel_or_abs)
    )
    if os.path.exists(resolved):
        return resolved

    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    try:
        urllib.request.urlretrieve(DEFAULT_MODEL_URL, resolved)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download MediaPipe HandLandmarker model to {resolved}: {exc}"
        ) from exc
    return resolved


@dataclass
class Detection:
    """Raw hand detection result for a single camera frame."""

    found: bool
    x: float = float("nan")
    y: float = float("nan")
    area: int = 0
    bbox: Optional[Tuple[int, int, int, int]] = None
    hand_bbox: Optional[Tuple[int, int, int, int]] = None
    landmarks: Optional[List[Tuple[float, float]]] = None
    handedness: str = ""
    confidence: float = 0.0
    reason: str = ""
    source: str = "mediapipe"


class MediaPipeHandDetector:
    """Detect hand landmarks with MediaPipe and output precise cursor coordinates."""

    POINTER_MODES = ("index_tip", "palm_center")

    def __init__(
        self,
        model_path: Optional[str] = None,
        num_hands: int = 1,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        pointer_point: str = "index_tip",
        **_ignored,
    ):
        if pointer_point not in self.POINTER_MODES:
            raise ValueError(
                f"Unsupported pointer_point={pointer_point!r}. "
                f"Expected one of {self.POINTER_MODES}."
            )

        self.pointer_point = pointer_point
        self.model_path = ensure_hand_landmarker_model(model_path)
        self.last_mask = None
        self.last_landmarks: Optional[List[Tuple[float, float]]] = None
        self._last_ts_ms = 0

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max(1, int(num_hands)),
            min_hand_detection_confidence=float(min_hand_detection_confidence),
            min_hand_presence_confidence=float(min_hand_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def set_pointer_mode(self, mode: str) -> None:
        """Switch cursor anchor between 'index_tip' and 'palm_center'."""
        if mode not in self.POINTER_MODES:
            raise ValueError(f"Unsupported pointer mode: {mode!r}")
        self.pointer_point = mode

    def _extract_pointer(
        self, landmarks: List[Tuple[float, float]]
    ) -> Tuple[float, float]:
        if self.pointer_point == "palm_center":
            xs = [landmarks[i][0] for i in PALM_INDICES]
            ys = [landmarks[i][1] for i in PALM_INDICES]
            return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))
        return landmarks[INDEX_FINGER_TIP]

    @staticmethod
    def _landmarks_to_pixels(
        norm_landmarks, width: int, height: int
    ) -> List[Tuple[float, float]]:
        max_x = max(0, width - 1)
        max_y = max(0, height - 1)
        return [
            (
                float(min(max_x, max(0.0, lm.x * width))),
                float(min(max_y, max(0.0, lm.y * height))),
            )
            for lm in norm_landmarks
        ]

    def detect(self, frame_bgr: np.ndarray) -> Detection:
        """Detect the primary hand in a BGR frame and return its cursor position."""
        if frame_bgr is None or frame_bgr.size == 0:
            self.last_landmarks = None
            return Detection(found=False, reason="empty frame")

        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.monotonic() * 1000)
        self._last_ts_ms = max(self._last_ts_ms + 1, now_ms)
        result = self._landmarker.detect_for_video(mp_image, self._last_ts_ms)

        if not result.hand_landmarks:
            self.last_landmarks = None
            return Detection(found=False, reason="no hand detected")

        pixel_landmarks = self._landmarks_to_pixels(result.hand_landmarks[0], w, h)
        self.last_landmarks = pixel_landmarks

        xs = [p[0] for p in pixel_landmarks]
        ys = [p[1] for p in pixel_landmarks]
        x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        bbox = (x0, y0, x1, y1)
        area = max(0, x1 - x0) * max(0, y1 - y0)

        px, py = self._extract_pointer(pixel_landmarks)

        handedness = ""
        confidence = 0.0
        if result.handedness and result.handedness[0]:
            cat = result.handedness[0][0]
            handedness = getattr(cat, "category_name", "") or ""
            confidence = float(getattr(cat, "score", 0.0) or 0.0)

        return Detection(
            found=True,
            x=px,
            y=py,
            area=area,
            bbox=bbox,
            hand_bbox=bbox,
            landmarks=pixel_landmarks,
            handedness=handedness,
            confidence=confidence,
            source="mediapipe",
        )

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
