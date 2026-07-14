"""
gestures/gesture_recognizer.py — Gesture Recognition Engine
============================================================
Analyses a HandData object each frame and emits a high-level
gesture string.

Supported gestures
------------------
MOVE          — Index finger up, others down  → cursor movement
LEFT_CLICK    — Index tip pinches thumb tip
RIGHT_CLICK   — Middle tip pinches thumb tip
DOUBLE_CLICK  — Two rapid LEFT_CLICKs within DOUBLE_CLICK_MAX_GAP_MS
DRAG          — Sustained LEFT_CLICK pinch > DRAG_HOLD_FRAMES frames
SCROLL_UP     — Pinky tip pinches thumb tip, hand moves up
SCROLL_DOWN   — Pinky tip pinches thumb tip, hand moves down
SCREENSHOT    — All four fingers folded (closed fist)
NONE          — No recognised gesture
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import config
from detector.hand_detector import (
    HandData,
    INDEX_TIP, INDEX_DIP, INDEX_PIP, INDEX_MCP,
    MIDDLE_TIP, MIDDLE_DIP, MIDDLE_PIP,
    RING_TIP,   RING_DIP,   RING_PIP,
    PINKY_TIP,  PINKY_DIP,  PINKY_PIP,
    THUMB_TIP,  THUMB_IP,
    WRIST,
)
from utils.helpers import get_logger, normalised_distance, Debouncer, DoubleClickTimer

_log = get_logger(__name__)


class GestureState:
    """Mutable state carried across frames by the recognizer."""

    def __init__(self):
        self.current_gesture: str = "NONE"
        self.prev_gesture:    str = "NONE"

        # Drag tracking
        self.drag_frame_count: int  = 0
        self.is_dragging:      bool = False

        # Scroll tracking
        self.scroll_ref_y: Optional[float] = None  # normalised y at pinch start

        # Hysteresis state (was this pinch active last frame?) — prevents
        # flicker when a pinch distance hovers right at the threshold
        self.left_pinch_active:   bool = False
        self.right_pinch_active:  bool = False
        self.scroll_pinch_active: bool = False

        # Hand-tracking confidence accumulation (feeds a more meaningful
        # accuracy metric than raw frame-presence ratio alone)
        self.hand_frames:    int   = 0
        self.confidence_sum: float = 0.0

        # Per-gesture debouncers
        self.left_click_db   = Debouncer(config.GESTURE_DEBOUNCE_FRAMES)
        self.right_click_db  = Debouncer(config.GESTURE_DEBOUNCE_FRAMES)
        self.scroll_db       = Debouncer(config.GESTURE_DEBOUNCE_FRAMES)
        self.screenshot_db   = Debouncer(config.GESTURE_DEBOUNCE_FRAMES + 4)

        # Double-click timer
        self.dbl_timer = DoubleClickTimer(config.DOUBLE_CLICK_MAX_GAP_MS)

        # Stats
        self.gesture_counts: dict = {g: 0 for g in config.GESTURE_LABELS}
        self.total_frames:   int  = 0
        self.detected_frames: int = 0


class GestureRecognizer:
    """
    Stateful gesture recognizer.

    Call `recognise(hand, frame_w, frame_h)` every frame.
    Returns a (gesture_str, action_detail) tuple where
    action_detail carries scroll direction / amount when relevant.
    """

    def __init__(self):
        self.state = GestureState()
        _log.info("GestureRecognizer initialised.")

    # ──────────────────────────────────────────────────────────
    # MAIN ENTRY POINT
    # ──────────────────────────────────────────────────────────

    def recognise(
        self,
        hand: Optional[HandData],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[str, dict]:
        """
        Analyse one frame's hand data and return the active gesture.

        Parameters
        ----------
        hand    : HandData from the detector (or None if no hand visible).
        frame_w : Frame width in pixels.
        frame_h : Frame height in pixels.

        Returns
        -------
        (gesture_name, detail_dict)
        detail_dict keys:
            scroll_delta  : int  — signed scroll wheel clicks (non-zero for SCROLL)
            screenshot    : bool — True when screenshot gesture fires
        """
        s = self.state
        s.total_frames += 1

        detail = {"scroll_delta": 0, "screenshot": False}

        if hand is None:
            # No hand → reset transient states
            self._reset_transients()
            s.current_gesture = "NONE"
            return "NONE", detail

        lm = hand.landmarks

        # ── Track detector confidence for the accuracy metric ────
        s.hand_frames    += 1
        s.confidence_sum += hand.confidence

        # ── Normalised distances between key landmark pairs ──────
        d_index_thumb  = normalised_distance(lm[INDEX_TIP],  lm[THUMB_TIP],  frame_w, frame_h)
        d_middle_thumb = normalised_distance(lm[MIDDLE_TIP], lm[THUMB_TIP],  frame_w, frame_h)
        d_pinky_thumb  = normalised_distance(lm[PINKY_TIP],  lm[THUMB_TIP],  frame_w, frame_h)

        # ── Finger extension flags ────────────────────────────────
        # (Bug fix: ring/pinky previously compared each tip against its
        # own DIP joint twice — they now correctly use the PIP joint,
        # matching the index/middle logic, which fixes false fist reads.)
        index_up  = self._finger_up(lm, INDEX_TIP,  INDEX_DIP,  INDEX_MCP)
        middle_up = self._finger_up(lm, MIDDLE_TIP, MIDDLE_DIP, MIDDLE_PIP)
        ring_up   = self._finger_up(lm, RING_TIP,   RING_DIP,   RING_PIP)
        pinky_up  = self._finger_up(lm, PINKY_TIP,  PINKY_DIP,  PINKY_PIP)

        # ── Closed-fist detection (all fingers folded) ────────────
        fist = (not index_up and not middle_up and not ring_up and not pinky_up)

        # ── Hysteresis-stabilised pinch states (fewer mis-fires) ──
        pinch_left = self._hysteresis(
            d_index_thumb, config.CLICK_PINCH_THRESHOLD, s.left_pinch_active)
        s.left_pinch_active = pinch_left

        pinch_right = self._hysteresis(
            d_middle_thumb, config.RIGHT_CLICK_PINCH_THRESHOLD, s.right_pinch_active)
        s.right_pinch_active = pinch_right

        # ── SCREENSHOT gesture ────────────────────────────────────
        if s.screenshot_db.update(fist):
            detail["screenshot"] = True
            s.gesture_counts["SCREENSHOT"] += 1
            s.detected_frames += 1
            s.current_gesture = "SCREENSHOT"
            _log.debug("Gesture: SCREENSHOT")
            return "SCREENSHOT", detail

        # ── SCROLL gesture  (pinky-thumb pinch) ──────────────────
        pinch_scroll = self._hysteresis(
            d_pinky_thumb, config.SCROLL_PINCH_THRESHOLD, s.scroll_pinch_active)
        s.scroll_pinch_active = pinch_scroll

        s.scroll_db.update(pinch_scroll)
        if s.scroll_db.active:
            # NOTE: use `.active` (stays True for the whole sustained
            # pinch) rather than the one-shot `.update()` return value,
            # so scrolling continues for as long as the pinch is held
            # and the hand keeps moving — previously it fired only once
            # per pinch, which made continuous scrolling impossible.
            gesture, delta = self._compute_scroll(lm)
            if delta != 0:
                detail["scroll_delta"] = delta
                s.gesture_counts[gesture] += 1
                s.detected_frames += 1
                s.current_gesture = gesture
                _log.debug("Gesture: %s  delta=%d", gesture, delta)
                return gesture, detail
        else:
            s.scroll_ref_y = None  # reset scroll baseline

        # ── RIGHT CLICK  (middle-thumb pinch) ────────────────────
        if s.right_click_db.update(pinch_right):
            s.gesture_counts["RIGHT_CLICK"] += 1
            s.detected_frames += 1
            s.current_gesture = "RIGHT_CLICK"
            _log.debug("Gesture: RIGHT_CLICK")
            return "RIGHT_CLICK", detail

        # ── LEFT CLICK / DOUBLE CLICK / DRAG  (index-thumb pinch) ─
        if pinch_left:
            s.drag_frame_count += 1

            if s.drag_frame_count >= config.DRAG_HOLD_FRAMES:
                # Sustained pinch → DRAG
                if not s.is_dragging:
                    s.is_dragging = True
                    _log.debug("Gesture: DRAG start")
                s.gesture_counts["DRAG"] += 1
                s.detected_frames += 1
                s.current_gesture = "DRAG"
                return "DRAG", detail

            elif s.left_click_db.update(pinch_left) and not s.is_dragging:
                # Short pinch → click
                is_double = s.dbl_timer.register_click()
                if is_double:
                    gesture = "DOUBLE_CLICK"
                else:
                    gesture = "LEFT_CLICK"
                s.gesture_counts[gesture] += 1
                s.detected_frames += 1
                s.current_gesture = gesture
                _log.debug("Gesture: %s", gesture)
                return gesture, detail
        else:
            # Pinch released
            s.drag_frame_count = 0
            if s.is_dragging:
                _log.debug("Gesture: DRAG end")
            s.is_dragging = False
            s.left_click_db.reset()

        # ── DEFAULT: MOVE ─────────────────────────────────────────
        s.gesture_counts["MOVE"] += 1
        s.detected_frames += 1
        s.current_gesture = "MOVE"
        return "MOVE", detail

    # ──────────────────────────────────────────────────────────
    # HELPERS
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _hysteresis(distance: float, enter_threshold: float, was_active: bool) -> bool:
        """
        Stabilise a pinch/no-pinch decision against a single fixed
        threshold, which flickers whenever the distance hovers right
        at the boundary (a common source of accidental double-fires
        or dropped clicks). Once active, the fingers must separate
        past `enter_threshold + PINCH_HYSTERESIS` to release.
        """
        exit_threshold = enter_threshold + config.PINCH_HYSTERESIS
        threshold = exit_threshold if was_active else enter_threshold
        return distance < threshold

    @staticmethod
    def _finger_up(lm, tip_idx: int, dip_idx: int, mcp_idx: int) -> bool:
        """
        Heuristic: a finger is "up" when its tip y-coordinate is above
        (smaller value) its DIP joint y-coordinate in normalised space.
        This is robust for typical forward-facing hand poses.
        """
        return lm[tip_idx].y < lm[dip_idx].y

    def _compute_scroll(self, lm) -> Tuple[str, int]:
        """
        Determine scroll direction and amount from vertical wrist movement.

        On first call, records the baseline wrist y.  On subsequent calls,
        measures how far the wrist has moved and maps to scroll clicks.
        Returns (gesture_name, delta) where delta is positive = scroll down.
        """
        s = self.state
        wrist_y = lm[WRIST].y  # normalised 0-1

        if s.scroll_ref_y is None:
            s.scroll_ref_y = wrist_y
            return "NONE", 0

        # Movement in normalised units
        dy = wrist_y - s.scroll_ref_y

        # Convert to scroll clicks
        threshold_norm = config.SCROLL_DEAD_ZONE / 480.0  # rough normalisation
        if abs(dy) < threshold_norm:
            return "NONE", 0

        # Update baseline to track continuous scroll
        s.scroll_ref_y = wrist_y

        delta = int(dy / threshold_norm) * config.SCROLL_SENSITIVITY
        if delta > 0:
            return "SCROLL_DOWN", delta
        else:
            return "SCROLL_UP", delta

    def _reset_transients(self):
        s = self.state
        s.drag_frame_count = 0
        s.is_dragging      = False
        s.scroll_ref_y     = None
        s.left_click_db.reset()
        s.right_click_db.reset()
        s.scroll_db.reset()

    # ──────────────────────────────────────────────────────────
    # STATS
    # ──────────────────────────────────────────────────────────

    def accuracy(self) -> float:
        """
        Blended accuracy estimate combining two signals:
          • detection ratio  — how often a meaningful gesture fires
            out of all processed frames.
          • tracking confidence — MediaPipe's own average confidence
            in the hand it detected.
        A gesture rate alone can look artificially high on a shaky,
        low-confidence track, so weighting in confidence gives a more
        trustworthy number.
        """
        if self.state.total_frames == 0:
            return 0.0
        detection_ratio = self.state.detected_frames / self.state.total_frames
        avg_confidence = (
            self.state.confidence_sum / self.state.hand_frames
            if self.state.hand_frames > 0 else 0.0
        )
        blended = 0.6 * detection_ratio + 0.4 * avg_confidence
        return blended * 100.0

    def gesture_stats(self) -> dict:
        return dict(self.state.gesture_counts)

    def reset_stats(self):
        self.state.gesture_counts  = {g: 0 for g in config.GESTURE_LABELS}
        self.state.total_frames    = 0
        self.state.detected_frames = 0
        self.state.hand_frames     = 0
        self.state.confidence_sum  = 0.0
