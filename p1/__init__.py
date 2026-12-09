"""P1 — Acquisition caméra et détection de la main via MediaPipe."""

from .camera import Camera
from .detector import Detection, HAND_CONNECTIONS, MediaPipeHandDetector
from .stabilizer import PointerStabilizer, PointerState
from .tracker import PointerTracker, load_config, save_config

__all__ = [
    "Camera",
    "Detection",
    "HAND_CONNECTIONS",
    "MediaPipeHandDetector",
    "PointerStabilizer",
    "PointerState",
    "PointerTracker",
    "load_config",
    "save_config",
]
