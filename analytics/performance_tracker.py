"""
analytics/performance_tracker.py — Performance & Session Analytics
===================================================================
Tracks FPS, gesture accuracy, and session statistics.
Persists session data to JSON for historical analysis.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional

import config
from utils.helpers import get_logger

_log = get_logger(__name__)


class FPSCounter:
    """Rolling-window FPS calculator."""

    def __init__(self, window_seconds: float = config.ANALYTICS_WINDOW_SECONDS):
        self.window_seconds = window_seconds
        self._timestamps: deque = deque()

    def tick(self) -> float:
        """
        Register one processed frame and return the current FPS.
        Uses a sliding window of timestamps for accuracy.
        """
        now = time.monotonic()
        self._timestamps.append(now)

        # Prune timestamps outside the window
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()

        elapsed = now - self._timestamps[0] if len(self._timestamps) > 1 else self.window_seconds
        return len(self._timestamps) / max(elapsed, 1e-6)

    def reset(self):
        self._timestamps.clear()


class PerformanceTracker:
    """
    Aggregates FPS samples, gesture counts, and accuracy over a session.

    Provides:
      • Real-time FPS
      • Rolling average FPS
      • Per-gesture counts
      • Detection accuracy %
      • Session summary serialisable to JSON
    """

    def __init__(self):
        self._fps_counter      = FPSCounter()
        self._session_start    = datetime.now()
        self._fps_history:     List[float] = []
        self._current_fps:     float       = 0.0
        self._peak_fps:        float       = 0.0
        self._frame_count:     int         = 0
        self._dropped_frames:  int         = 0   # frames where no hand found

        os.makedirs(os.path.dirname(config.STATS_SAVE_PATH), exist_ok=True)
        _log.info("PerformanceTracker started at %s", self._session_start.isoformat())

    # ──────────────────────────────────────────────────────────
    # PER-FRAME UPDATE
    # ──────────────────────────────────────────────────────────

    def tick(self, hand_detected: bool) -> float:
        """
        Call once per processed frame.

        Parameters
        ----------
        hand_detected : Whether a hand was present in this frame.

        Returns
        -------
        Current rolling FPS.
        """
        self._frame_count += 1
        if not hand_detected:
            self._dropped_frames += 1

        fps = self._fps_counter.tick()
        self._current_fps = fps

        if fps > self._peak_fps:
            self._peak_fps = fps

        # Sample every 10 frames to keep history compact
        if self._frame_count % 10 == 0:
            self._fps_history.append(round(fps, 1))
            # Keep last 360 samples (≈1 minute at 30 fps / 10)
            if len(self._fps_history) > 360:
                self._fps_history.pop(0)

        return fps

    # ──────────────────────────────────────────────────────────
    # ACCESSORS
    # ──────────────────────────────────────────────────────────

    @property
    def fps(self) -> float:
        return self._current_fps

    @property
    def peak_fps(self) -> float:
        return self._peak_fps

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def fps_history(self) -> List[float]:
        return list(self._fps_history)

    def average_fps(self) -> float:
        if not self._fps_history:
            return 0.0
        return sum(self._fps_history) / len(self._fps_history)

    def session_duration_seconds(self) -> float:
        return (datetime.now() - self._session_start).total_seconds()

    def hand_presence_rate(self) -> float:
        if self._frame_count == 0:
            return 0.0
        return ((self._frame_count - self._dropped_frames) / self._frame_count) * 100.0

    # ──────────────────────────────────────────────────────────
    # SESSION SUMMARY
    # ──────────────────────────────────────────────────────────

    def summary(
        self,
        gesture_counts: Dict[str, int],
        accuracy: float,
        mouse_stats: Dict[str, int],
    ) -> dict:
        """Build a JSON-serialisable session summary."""
        duration = self.session_duration_seconds()
        return {
            "session_start"        : self._session_start.isoformat(),
            "session_end"          : datetime.now().isoformat(),
            "duration_seconds"     : round(duration, 1),
            "total_frames"         : self._frame_count,
            "average_fps"          : round(self.average_fps(), 1),
            "peak_fps"             : round(self._peak_fps, 1),
            "hand_presence_rate"   : round(self.hand_presence_rate(), 1),
            "gesture_accuracy"     : round(accuracy, 2),
            "gesture_counts"       : gesture_counts,
            "mouse_actions"        : mouse_stats,
            "fps_history_sampled"  : self._fps_history[-30:],   # last 30 samples
        }

    def save(
        self,
        gesture_counts: Dict[str, int],
        accuracy: float,
        mouse_stats: Dict[str, int],
    ) -> None:
        """Append session summary to the JSON file on disk."""
        data = self.summary(gesture_counts, accuracy, mouse_stats)
        path = config.STATS_SAVE_PATH

        # Load existing records
        records: list = []
        if os.path.isfile(path):
            try:
                with open(path, "r") as f:
                    records = json.load(f)
                    if not isinstance(records, list):
                        records = []
            except (json.JSONDecodeError, IOError):
                records = []

        records.append(data)

        # Keep last 50 sessions
        records = records[-50:]

        try:
            with open(path, "w") as f:
                json.dump(records, f, indent=2)
            _log.info("Session stats saved → %s", path)
        except IOError as exc:
            _log.error("Failed to save stats: %s", exc)
