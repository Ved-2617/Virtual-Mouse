"""
detector/hand_detector.py — Hand Landmark Detection
=====================================================
Compatible with MediaPipe 0.10.30+ (new Tasks API).
mp.solutions was removed in 0.10.30+, so we use
mediapipe.tasks.python.vision.HandLandmarker instead,
with a lightweight compat shim so the rest of the
codebase is unchanged.
"""

from __future__ import annotations

import urllib.request
import os
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
import numpy as np

import config
from utils.helpers import get_logger

_log = get_logger(__name__)

# ── Landmark index constants ──────────────────────────────────
WRIST       = 0
THUMB_CMC   = 1; THUMB_MCP  = 2; THUMB_IP   = 3; THUMB_TIP  = 4
INDEX_MCP   = 5; INDEX_PIP  = 6; INDEX_DIP  = 7; INDEX_TIP  = 8
MIDDLE_MCP  = 9; MIDDLE_PIP = 10;MIDDLE_DIP = 11;MIDDLE_TIP = 12
RING_MCP    = 13;RING_PIP   = 14;RING_DIP   = 15;RING_TIP   = 16
PINKY_MCP   = 17;PINKY_PIP  = 18;PINKY_DIP  = 19;PINKY_TIP  = 20

# Hand skeleton connections (same as old mp.solutions.hands.HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

# ── Model download ────────────────────────────────────────────
_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        _log.info("Downloading hand_landmarker.task model (~9 MB)...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        _log.info("Model downloaded: %s", _MODEL_PATH)


@dataclass
class HandData:
    """Container for one detected hand."""
    landmarks:    list                      = field(default_factory=list)
    pixels:       List[Tuple[int, int]]     = field(default_factory=list)
    bounding_box: Tuple[int,int,int,int]    = (0, 0, 0, 0)
    handedness:   str                       = "Unknown"
    confidence:   float                     = 0.0


class HandDetector:
    """
    MediaPipe HandLandmarker wrapper (Tasks API, 0.10.30+).
    Drop-in replacement for the old mp.solutions.hands interface.
    """

    def __init__(
        self,
        max_hands: int                  = config.MP_MAX_NUM_HANDS,
        min_detection_confidence: float = config.MP_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float  = config.MP_MIN_TRACKING_CONFIDENCE,
        model_complexity: int           = config.MP_MODEL_COMPLEXITY,
    ):
        _ensure_model()

        base_opts = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
        opts = mp_vision.HandLandmarkerOptions(
            base_options            = base_opts,
            running_mode            = mp_vision.RunningMode.VIDEO,
            num_hands               = max_hands,
            min_hand_detection_confidence = min_detection_confidence,
            min_hand_presence_confidence  = min_detection_confidence,
            min_tracking_confidence       = min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)
        self._frame_ts   = 0   # incremental timestamp in ms

        _log.info("HandDetector ready (Tasks API) | max_hands=%d", max_hands)

    # ──────────────────────────────────────────────
    # PUBLIC API
    # ──────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> List[HandData]:
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts += 33   # ~30 fps
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts)

        if not result.hand_landmarks:
            return []

        hands: List[HandData] = []
        for i, lm_list in enumerate(result.hand_landmarks):
            pixels = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]

            xs = [p[0] for p in pixels]; ys = [p[1] for p in pixels]
            pad = 15
            bx = max(0, min(xs)-pad); by = max(0, min(ys)-pad)
            bw = min(w, max(xs)+pad)-bx; bh = min(h, max(ys)+pad)-by

            handedness = "Unknown"; confidence = 0.0
            if i < len(result.handedness):
                clf = result.handedness[i][0]
                handedness = clf.category_name
                confidence = clf.score

            hands.append(HandData(
                landmarks    = lm_list,
                pixels       = pixels,
                bounding_box = (bx, by, bw, bh),
                handedness   = handedness,
                confidence   = confidence,
            ))
        return hands

    def draw(self, frame: np.ndarray, hand: HandData) -> np.ndarray:
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(frame, hand.pixels[start_idx], hand.pixels[end_idx],
                     config.COLOR_LANDMARK_LINE, 2, cv2.LINE_AA)
        for i, px in enumerate(hand.pixels):
            colour = config.COLOR_INDEX_TIP if i == INDEX_TIP else config.COLOR_LANDMARK_DOT
            r = 8 if i in (INDEX_TIP, THUMB_TIP) else 5
            cv2.circle(frame, px, r, colour, cv2.FILLED)
            cv2.circle(frame, px, r, (0,0,0), 1)
        x, y, bw, bh = hand.bounding_box
        cv2.rectangle(frame, (x,y), (x+bw, y+bh), config.COLOR_LANDMARK_LINE, 1)
        cv2.putText(frame, f"{hand.handedness} ({hand.confidence:.0%})",
                    (x, y-8), cv2.FONT_HERSHEY_SIMPLEX,
                    config.FONT_SCALE_SMALL, config.COLOR_GESTURE_TEXT, 1, cv2.LINE_AA)
        return frame

    def close(self):
        self._landmarker.close()
        _log.info("HandDetector closed.")

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
