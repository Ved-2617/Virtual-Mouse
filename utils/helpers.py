"""
utils/helpers.py — Shared Utility Functions
============================================
Geometry helpers, coordinate mapping, logging factory,
and other cross-cutting utilities used by every module.
"""

import logging
import math
import os
import threading
import time
from collections import deque
from typing import List, Optional, Tuple

import numpy as np


# ──────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger pre-configured from config.py settings.
    Creates the log directory if it doesn't exist.
    """
    import config  # lazy import to avoid circular deps

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if config.LOG_TO_CONSOLE:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    if config.LOG_TO_FILE:
        os.makedirs(os.path.dirname(config.LOG_FILE), exist_ok=True)
        fh = logging.FileHandler(config.LOG_FILE)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ──────────────────────────────────────────────────────────────
# GEOMETRY
# ──────────────────────────────────────────────────────────────

def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Euclidean distance between two 2-D points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def normalised_distance(
    lm1, lm2, frame_w: int, frame_h: int
) -> float:
    """
    Distance between two MediaPipe landmark objects, normalised by
    the frame diagonal so it is resolution-independent.
    """
    p1 = (lm1.x * frame_w, lm1.y * frame_h)
    p2 = (lm2.x * frame_w, lm2.y * frame_h)
    raw = euclidean_distance(p1, p2)
    diagonal = math.hypot(frame_w, frame_h)
    return raw / diagonal


def landmark_to_pixel(lm, frame_w: int, frame_h: int) -> Tuple[int, int]:
    """Convert a normalised MediaPipe landmark to pixel coordinates."""
    return int(lm.x * frame_w), int(lm.y * frame_h)


# ──────────────────────────────────────────────────────────────
# COORDINATE MAPPING  (camera → screen)
# ──────────────────────────────────────────────────────────────

def map_to_screen(
    cam_x: float,
    cam_y: float,
    cam_w: int,
    cam_h: int,
    screen_w: int,
    screen_h: int,
    margin_x: int = 80,
    margin_y: int = 60,
) -> Tuple[int, int]:
    """
    Map a camera pixel coordinate to a screen pixel coordinate.

    The camera's active region is cropped by (margin_x, margin_y) on
    all sides so the full screen is reachable without moving fingers
    to extreme frame edges.

    Returns clamped (screen_x, screen_y).
    """
    # Shrink the active input region
    active_w = cam_w - 2 * margin_x
    active_h = cam_h - 2 * margin_y

    # Normalise within active region (clamp to [0, 1])
    nx = np.clip((cam_x - margin_x) / active_w, 0.0, 1.0)
    ny = np.clip((cam_y - margin_y) / active_h, 0.0, 1.0)

    # Flip X because camera is mirrored
    nx = 1.0 - nx

    sx = int(nx * screen_w)
    sy = int(ny * screen_h)

    # Keep a 1px buffer off every edge. pyautogui's fail-safe triggers
    # on the *exact* corner pixels (0,0), (0,h-1), (w-1,0), (w-1,h-1) —
    # our own clamping above can legitimately land exactly there when a
    # hand sits near a frame edge, which would otherwise crash the app
    # with a FailSafeException. This buffer avoids ever producing that
    # exact pixel while still reaching effectively the whole screen.
    sx = min(max(sx, 1), screen_w - 2)
    sy = min(max(sy, 1), screen_h - 2)

    return sx, sy


# ──────────────────────────────────────────────────────────────
# SMOOTHING
# ──────────────────────────────────────────────────────────────

class ExponentialSmoother:
    """
    One-euro-inspired exponential moving average smoother.

    Blends the previous smoothed position with the new raw position
    using `alpha` (0 = fully smooth/laggy, 1 = raw/jittery).
    """

    def __init__(self, alpha: float = 0.18):
        self.alpha = alpha
        self._prev: Optional[Tuple[float, float]] = None

    def smooth(self, x: float, y: float) -> Tuple[float, float]:
        if self._prev is None:
            self._prev = (x, y)
            return x, y
        sx = self._prev[0] + self.alpha * (x - self._prev[0])
        sy = self._prev[1] + self.alpha * (y - self._prev[1])
        self._prev = (sx, sy)
        return sx, sy

    def reset(self):
        self._prev = None


class RollingAverageSmoother:
    """
    Position smoother using a fixed-length rolling average window.
    Good for eliminating short-burst tremor.
    """

    def __init__(self, window: int = 5):
        self.window = window
        self._xs: deque = deque(maxlen=window)
        self._ys: deque = deque(maxlen=window)

    def smooth(self, x: float, y: float) -> Tuple[float, float]:
        self._xs.append(x)
        self._ys.append(y)
        return float(np.mean(self._xs)), float(np.mean(self._ys))

    def reset(self):
        self._xs.clear()
        self._ys.clear()


class OneEuroFilter:
    """
    One-Euro Filter (Casiez, Roussel & Vogel, 2012).

    A far better cursor smoother than a plain rolling/exponential
    blend: it adapts its own cutoff frequency to the *speed* of the
    signal, so slow fingertip drift is smoothed away (low jitter)
    while fast intentional movement is passed through with minimal
    lag (high accuracy). This is the same class of filter used in
    professional gaze- and hand-tracking pointer systems.
    """

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.0,
                 beta: float = 0.0, d_cutoff: float = 1.0):
        self.freq       = max(freq, 1e-3)
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self._x_prev:  Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev:  Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        te  = 1.0 / freq
        tau = 1.0 / (2 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / te)

    @staticmethod
    def _lowpass(x: float, x_prev: float, alpha: float) -> float:
        return alpha * x + (1 - alpha) * x_prev

    def filter(self, x: float, t: Optional[float] = None) -> float:
        now = t if t is not None else time.monotonic()
        if self._t_prev is not None:
            dt = max(now - self._t_prev, 1e-6)
            self.freq = 1.0 / dt
        self._t_prev = now

        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            return x

        dx     = (x - self._x_prev) * self.freq
        a_d    = self._alpha(self.d_cutoff, self.freq)
        dx_hat = self._lowpass(dx, self._dx_prev, a_d)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a      = self._alpha(cutoff, self.freq)
        x_hat  = self._lowpass(x, self._x_prev, a)

        self._x_prev, self._dx_prev = x_hat, dx_hat
        return x_hat

    def reset(self):
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class OneEuroFilter2D:
    """Convenience wrapper: one OneEuroFilter per axis, same call shape
    as ExponentialSmoother/RollingAverageSmoother (`.smooth(x, y)`)."""

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.0,
                 beta: float = 0.0, d_cutoff: float = 1.0):
        self._fx = OneEuroFilter(freq, min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(freq, min_cutoff, beta, d_cutoff)

    def smooth(self, x: float, y: float) -> Tuple[float, float]:
        now = time.monotonic()
        return self._fx.filter(x, now), self._fy.filter(y, now)

    def reset(self):
        self._fx.reset()
        self._fy.reset()


# ──────────────────────────────────────────────────────────────
# CROSS-THREAD FRAME SHARING  (camera loop → dashboard PiP)
# ──────────────────────────────────────────────────────────────

class FrameBus:
    """
    Thread-safe single-slot mailbox for handing the latest annotated
    camera frame from the main capture/render loop (app.py, main
    thread) to a consumer running on another thread — e.g. the
    Tkinter dashboard's Picture-in-Picture live camera panel.

    Only the newest frame is ever retained; slow consumers simply
    skip frames rather than build up a backlog.
    """

    def __init__(self):
        self._lock    = threading.Lock()
        self._frame   = None
        self._version = 0

    def publish(self, frame: np.ndarray) -> None:
        """Called by the producer (camera loop) each frame."""
        with self._lock:
            self._frame   = frame
            self._version += 1

    def latest(self):
        """
        Returns (frame_copy_or_None, version). The frame is copied
        under the lock so the consumer can safely use it after the
        lock is released, even while the producer keeps publishing.
        """
        with self._lock:
            if self._frame is None:
                return None, self._version
            return self._frame.copy(), self._version


# ──────────────────────────────────────────────────────────────
# TIMING
# ──────────────────────────────────────────────────────────────

class Debouncer:
    """
    Fire an action only after it has been continuously requested for
    `required_frames` frames.  Prevents accidental single-frame triggers.
    """

    def __init__(self, required_frames: int = 4):
        self.required_frames = required_frames
        self._count = 0
        self._active = False

    def update(self, condition: bool) -> bool:
        """
        Call each frame with whether the trigger condition is true.
        Returns True the *first* frame the debounce threshold is crossed.
        """
        if condition:
            self._count += 1
            if self._count == self.required_frames:
                self._active = True
                return True
            return False
        else:
            self._count = 0
            self._active = False
            return False

    @property
    def active(self) -> bool:
        return self._active

    def reset(self):
        self._count = 0
        self._active = False


class DoubleClickTimer:
    """Detect a double-click pattern within a configurable time window."""

    def __init__(self, max_gap_ms: float = 400):
        self.max_gap_ms = max_gap_ms
        self._last_click_time: float = 0.0

    def register_click(self) -> bool:
        """
        Call when a single click fires.
        Returns True if this is the second click within the time window.
        """
        now = time.monotonic() * 1000  # ms
        elapsed = now - self._last_click_time
        self._last_click_time = now
        return elapsed <= self.max_gap_ms
