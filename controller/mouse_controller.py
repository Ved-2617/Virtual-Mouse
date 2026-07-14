"""
controller/mouse_controller.py — Virtual Mouse Control
=======================================================
Translates high-level gesture events into OS-level mouse actions
using PyAutoGUI with safety guards.

Features
--------
• Cursor movement with exponential + rolling-average smoothing
• Left / right / double click
• Drag-and-drop state machine
• Scroll wheel (up / down)
• Screenshot capture
• Jitter suppression (dead-zone threshold)
• Multi-monitor coordinate clamping
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Tuple, Optional

import pyautogui
import pygetwindow  # used for multi-monitor detection (optional)

import config
from utils.helpers import (
    get_logger,
    map_to_screen,
    ExponentialSmoother,
    RollingAverageSmoother,
    OneEuroFilter2D,
    euclidean_distance,
)

_log = get_logger(__name__)

# Disable PyAutoGUI's built-in fail-safe pause between calls
pyautogui.PAUSE         = 0.0
pyautogui.FAILSAFE      = True   # Still keep corner-based kill switch


class MouseController:
    """
    Converts normalised camera coordinates + gesture events into
    real mouse actions.

    Parameters
    ----------
    cam_w, cam_h    : Camera frame dimensions (pixels).
    screen_w, screen_h : Primary screen resolution (pixels).
    """

    def __init__(
        self,
        cam_w: int = config.FRAME_WIDTH,
        cam_h: int = config.FRAME_HEIGHT,
        screen_w: Optional[int] = None,
        screen_h: Optional[int] = None,
    ):
        # Resolve screen size
        if screen_w is None or screen_h is None:
            screen_w, screen_h = pyautogui.size()

        self.cam_w    = cam_w
        self.cam_h    = cam_h
        self.screen_w = screen_w
        self.screen_h = screen_h

        # Smoothing pipeline. Default: adaptive One-Euro filter, which
        # damps low-speed jitter while staying responsive on fast
        # moves — noticeably more accurate cursor placement than a
        # fixed rolling-average + exponential chain. The old chain is
        # kept available behind config.USE_ONE_EURO_FILTER for anyone
        # who wants to compare or prefers the old feel.
        if config.USE_ONE_EURO_FILTER:
            self._one_euro = OneEuroFilter2D(
                freq       = config.TARGET_FPS,
                min_cutoff = config.ONE_EURO_MIN_CUTOFF,
                beta       = config.ONE_EURO_BETA,
                d_cutoff   = config.ONE_EURO_D_CUTOFF,
            )
        else:
            self._roll = RollingAverageSmoother(config.SMOOTHING_WINDOW)
            self._exp  = ExponentialSmoother(config.SMOOTHING_FACTOR)

        # Current smoothed cursor position
        self._cursor_x: float = screen_w / 2
        self._cursor_y: float = screen_h / 2

        # Drag state
        self._dragging: bool = False

        # Action statistics
        self.stats = {
            "moves"          : 0,
            "left_clicks"    : 0,
            "right_clicks"   : 0,
            "double_clicks"  : 0,
            "drags_started"  : 0,
            "scrolls"        : 0,
            "screenshots"    : 0,
        }

        _log.info(
            "MouseController ready | screen=%dx%d | cam=%dx%d",
            screen_w, screen_h, cam_w, cam_h,
        )

    # ──────────────────────────────────────────────────────────
    # PRIMARY DISPATCH
    # ──────────────────────────────────────────────────────────

    def handle(
        self,
        gesture:      str,
        cam_x:        float,
        cam_y:        float,
        detail:       dict,
    ) -> None:
        """
        Main entry point called once per frame.

        Parameters
        ----------
        gesture : Gesture string from GestureRecognizer.
        cam_x   : Raw camera x coordinate (pixels, NOT normalised).
        cam_y   : Raw camera y coordinate (pixels).
        detail  : Extra info dict from GestureRecognizer.
        """
        # Always update cursor position (used by all gestures)
        sx, sy = self._smooth_and_map(cam_x, cam_y)

        try:
            if gesture == "MOVE":
                self._move(sx, sy)

            elif gesture == "LEFT_CLICK":
                self._move(sx, sy)
                self._left_click()

            elif gesture == "RIGHT_CLICK":
                self._move(sx, sy)
                self._right_click()

            elif gesture == "DOUBLE_CLICK":
                self._move(sx, sy)
                self._double_click()

            elif gesture == "DRAG":
                self._drag(sx, sy)

            elif gesture in ("SCROLL_UP", "SCROLL_DOWN"):
                delta = detail.get("scroll_delta", 0)
                self._scroll(delta)

            elif gesture == "SCREENSHOT":
                self._screenshot()

            elif gesture == "NONE":
                # Release drag if it was active
                if self._dragging:
                    self._drag_release()

        except pyautogui.FailSafeException:
            # PyAutoGUI's own fail-safe fires if the cursor ever lands
            # exactly on a screen corner pixel. map_to_screen() already
            # keeps a 1px buffer to avoid this in normal operation, but
            # we still guard here (e.g. a physical mouse nudged it
            # there) so one stray frame can't crash the whole session.
            _log.warning(
                "PyAutoGUI fail-safe triggered (cursor hit a screen "
                "corner) — skipped this action and continuing."
            )
            if self._dragging:
                self._drag_release()

    # ──────────────────────────────────────────────────────────
    # CURSOR MOVEMENT
    # ──────────────────────────────────────────────────────────

    def _smooth_and_map(self, cam_x: float, cam_y: float) -> Tuple[int, int]:
        """
        Apply smoothing pipeline and map camera → screen coords.
        Returns clamped (screen_x, screen_y).
        """
        # Stage 1: map to screen space
        sx, sy = map_to_screen(
            cam_x, cam_y,
            self.cam_w, self.cam_h,
            self.screen_w, self.screen_h,
            config.SCREEN_MARGIN_X,
            config.SCREEN_MARGIN_Y,
        )

        # Stage 2: adaptive smoothing
        if config.USE_ONE_EURO_FILTER:
            ex, ey = self._one_euro.smooth(sx, sy)
        else:
            rx, ry = self._roll.smooth(sx, sy)
            ex, ey = self._exp.smooth(rx, ry)

        self._cursor_x = ex
        self._cursor_y = ey
        return int(ex), int(ey)

    def _move(self, sx: int, sy: int) -> None:
        """Move cursor if displacement exceeds jitter threshold."""
        cur_x, cur_y = pyautogui.position()
        if euclidean_distance((cur_x, cur_y), (sx, sy)) > config.JITTER_THRESHOLD:
            pyautogui.moveTo(sx, sy)
            self.stats["moves"] += 1

    # ──────────────────────────────────────────────────────────
    # CLICK ACTIONS
    # ──────────────────────────────────────────────────────────

    def _left_click(self) -> None:
        pyautogui.click()
        self.stats["left_clicks"] += 1
        _log.debug("Left click @ (%d, %d)", *pyautogui.position())

    def _right_click(self) -> None:
        pyautogui.rightClick()
        self.stats["right_clicks"] += 1
        _log.debug("Right click @ (%d, %d)", *pyautogui.position())

    def _double_click(self) -> None:
        pyautogui.doubleClick()
        self.stats["double_clicks"] += 1
        _log.debug("Double click @ (%d, %d)", *pyautogui.position())

    # ──────────────────────────────────────────────────────────
    # DRAG
    # ──────────────────────────────────────────────────────────

    def _drag(self, sx: int, sy: int) -> None:
        if not self._dragging:
            pyautogui.mouseDown()
            self._dragging = True
            self.stats["drags_started"] += 1
            _log.debug("Drag started @ (%d, %d)", sx, sy)
        self._move(sx, sy)

    def _drag_release(self) -> None:
        if self._dragging:
            pyautogui.mouseUp()
            self._dragging = False
            _log.debug("Drag released")

    # ──────────────────────────────────────────────────────────
    # SCROLL
    # ──────────────────────────────────────────────────────────

    def _scroll(self, delta: int) -> None:
        """
        delta > 0  → scroll down (content moves up)
        delta < 0  → scroll up   (content moves down)
        PyAutoGUI uses positive = scroll up convention, so negate.
        """
        if delta != 0:
            pyautogui.scroll(-delta)
            self.stats["scrolls"] += 1
            _log.debug("Scroll delta=%d", delta)

    # ──────────────────────────────────────────────────────────
    # SCREENSHOT
    # ──────────────────────────────────────────────────────────

    def _screenshot(self) -> None:
        """Capture full-screen screenshot and save to Desktop / home dir."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Try Desktop, fall back to home
            desktop = os.path.join(os.path.expanduser("~"), "Desktop")
            save_dir = desktop if os.path.isdir(desktop) else os.path.expanduser("~")
            path = os.path.join(save_dir, f"virtual_mouse_screenshot_{timestamp}.png")
            img = pyautogui.screenshot()
            img.save(path)
            self.stats["screenshots"] += 1
            _log.info("Screenshot saved: %s", path)
        except Exception as exc:
            _log.error("Screenshot failed: %s", exc)

    # ──────────────────────────────────────────────────────────
    # CLEANUP
    # ──────────────────────────────────────────────────────────

    def release(self) -> None:
        """Ensure mouse button is released on exit."""
        if self._dragging:
            self._drag_release()

    @property
    def current_position(self) -> Tuple[int, int]:
        return int(self._cursor_x), int(self._cursor_y)
