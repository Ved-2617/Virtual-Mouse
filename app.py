"""
app.py — AI-Powered Virtual Mouse | Main Entry Point
=====================================================
Orchestrates the full pipeline:
  Camera → HandDetector → GestureRecognizer → MouseController
  with real-time OpenCV overlay and optional dashboard launch.

Run:
    python app.py
    python app.py --dashboard     # Launch Tkinter dashboard alongside
    python app.py --no-display    # Headless mode (no OpenCV window)
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

# ── Project modules ──────────────────────────────────────────
import config
from detector.hand_detector import HandDetector, INDEX_TIP
from gestures.gesture_recognizer import GestureRecognizer
from controller.mouse_controller import MouseController
from analytics.performance_tracker import PerformanceTracker
from utils.helpers import get_logger, map_to_screen, FrameBus

_log = get_logger("app")


# ═══════════════════════════════════════════════════════════════
# VIDEO PROCESSOR
# ═══════════════════════════════════════════════════════════════

class VideoProcessor:
    """
    Manages webcam capture lifecycle.
    Provides frames with optional horizontal flip.
    """

    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None

    def open(self, index: int = config.CAMERA_INDEX) -> bool:
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            _log.error("Cannot open camera index %d", index)
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS,          config.TARGET_FPS)
        _log.info("Camera %d opened: %dx%d @ %d FPS",
                  index, config.FRAME_WIDTH, config.FRAME_HEIGHT, config.TARGET_FPS)
        return True

    def read(self):
        """Return (success, frame). Applies flip if configured."""
        ret, frame = self.cap.read()
        if ret and config.FLIP_HORIZONTAL:
            frame = cv2.flip(frame, 1)
        return ret, frame

    def release(self):
        if self.cap:
            self.cap.release()
            _log.info("Camera released.")


# ═══════════════════════════════════════════════════════════════
# OVERLAY RENDERER
# ═══════════════════════════════════════════════════════════════

class OverlayRenderer:
    """
    Draws all HUD elements on the frame:
    FPS counter, gesture label, cursor trail, status bar, the
    always-visible highlighted cursor, and gesture ripple feedback.
    """

    def __init__(self):
        self._trail: deque = deque(maxlen=config.CURSOR_TRAIL_LENGTH)
        self._ripples: list = []

    def render(
        self,
        frame: np.ndarray,
        fps: float,
        gesture: str,
        accuracy: float,
        cam_cursor: tuple,      # (cam_x, cam_y) for trail
        hand_present: bool,
        hud_visible: bool = True,
        near_edge: bool = False,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        now = time.time()

        # ── Tracking safe-zone boundary ──────────────────────
        # Shows exactly the region that maps to your full screen
        # (matches SCREEN_MARGIN_X/Y used in map_to_screen), so you
        # can see the edge before your hand actually leaves frame.
        if config.SHOW_SAFE_ZONE_BOX:
            box_colour = config.SAFE_ZONE_WARN_COLOR if near_edge else config.SAFE_ZONE_COLOR
            thickness  = 2 if near_edge else 1
            cv2.rectangle(
                frame,
                (config.SCREEN_MARGIN_X, config.SCREEN_MARGIN_Y),
                (w - config.SCREEN_MARGIN_X, h - config.SCREEN_MARGIN_Y),
                box_colour, thickness, cv2.LINE_AA,
            )

        # ── Cursor trail ─────────────────────────────────────
        if config.SHOW_CURSOR_TRAIL and cam_cursor:
            self._trail.append(cam_cursor)
            for i in range(1, len(self._trail)):
                alpha = i / len(self._trail)
                r = int(config.COLOR_TRAIL[0] * alpha)
                g = int(config.COLOR_TRAIL[1] * alpha)
                b = int(config.COLOR_TRAIL[2] * alpha)
                thickness = max(1, int(3 * alpha))
                cv2.line(frame,
                         self._trail[i - 1], self._trail[i],
                         (r, g, b), thickness, cv2.LINE_AA)

        if hud_visible:
            # ── Top-left panel ───────────────────────────────
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (280, 100), (20, 20, 20), cv2.FILLED)
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

            if config.SHOW_FPS:
                fps_colour = config.COLOR_FPS_TEXT if fps >= 20 else config.COLOR_WARNING_TEXT
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE_LARGE,
                            fps_colour, config.FONT_THICKNESS, cv2.LINE_AA)

            if config.SHOW_GESTURE_LABEL:
                label = config.GESTURE_LABELS.get(gesture, gesture)
                colour = config.COLOR_ACTIVE_GESTURE if gesture not in ("NONE", "MOVE") else config.COLOR_GESTURE_TEXT
                cv2.putText(frame, label, (10, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE_SMALL,
                            colour, 1, cv2.LINE_AA)

            cv2.putText(frame, f"Accuracy: {accuracy:.1f}%", (10, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE_SMALL,
                        config.COLOR_GESTURE_TEXT, 1, cv2.LINE_AA)

            hint = "Q/ESC: Quit  |  H: Hide HUD  |  R: Reset Stats  |  S: Screenshot"
        else:
            hint = "H: Show HUD  |  Q/ESC: Quit"

        if near_edge:
            hint = "⚠ Move hand toward center — tracking unreliable near the edge"

        # ── Status dot (kept even with HUD hidden — tiny footprint) ──
        dot_colour = (0, 220, 80) if hand_present else (0, 80, 220)
        if near_edge:
            dot_colour = config.SAFE_ZONE_WARN_COLOR
        cv2.circle(frame, (w - 20, 20), 9, dot_colour, cv2.FILLED)
        cv2.circle(frame, (w - 20, 20), 9, (255, 255, 255), 1)

        # ── Bottom hint bar ──────────────────────────────────
        cv2.putText(frame, hint, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (160, 160, 160) if not near_edge else config.SAFE_ZONE_WARN_COLOR, 1, cv2.LINE_AA)

        # ── Highlighted cursor — always drawn for clear sight,   ──
        # ── extra prominent once the HUD panel is hidden, and     ──
        # ── switches to a warning colour near the tracking edge.  ──
        if config.SHOW_CURSOR_HIGHLIGHT and cam_cursor and hand_present:
            self._draw_cursor_highlight(frame, cam_cursor, now, hud_visible, near_edge)

        # ── Gesture ripple feedback (click/scroll/screenshot) ──
        if config.SHOW_CLICK_RIPPLE:
            self._draw_ripples(frame, now)

        return frame

    # ──────────────────────────────────────────────────────────
    # CURSOR HIGHLIGHT
    # ──────────────────────────────────────────────────────────

    def _draw_cursor_highlight(self, frame, pos, now, hud_visible: bool, near_edge: bool = False):
        base   = config.CURSOR_HIGHLIGHT_RADIUS + (0 if hud_visible else 4)
        if near_edge:
            colour = config.SAFE_ZONE_WARN_COLOR
        else:
            colour = (config.CURSOR_HIGHLIGHT_COLOR if hud_visible
                      else config.CURSOR_HIGHLIGHT_COLOR_HUD_HIDDEN)

        pulse   = math.sin(now * config.CURSOR_PULSE_SPEED) * 0.5 + 0.5  # 0..1
        outer_r = int(base + 5 * pulse)

        # Soft outer glow ring (alpha-blended)
        glow = frame.copy()
        cv2.circle(glow, pos, outer_r + 7, colour, 3, cv2.LINE_AA)
        cv2.addWeighted(glow, 0.35, frame, 0.65, 0, frame)

        # Crisp inner ring + centre dot
        cv2.circle(frame, pos, outer_r, colour, 2, cv2.LINE_AA)
        cv2.circle(frame, pos, 3, colour, cv2.FILLED)

        # Crosshair ticks for precise aim
        tick, gap = outer_r + 9, outer_r + 2
        cv2.line(frame, (pos[0] - tick, pos[1]), (pos[0] - gap, pos[1]), colour, 1, cv2.LINE_AA)
        cv2.line(frame, (pos[0] + gap, pos[1]), (pos[0] + tick, pos[1]), colour, 1, cv2.LINE_AA)
        cv2.line(frame, (pos[0], pos[1] - tick), (pos[0], pos[1] - gap), colour, 1, cv2.LINE_AA)
        cv2.line(frame, (pos[0], pos[1] + gap), (pos[0], pos[1] + tick), colour, 1, cv2.LINE_AA)

    # ──────────────────────────────────────────────────────────
    # GESTURE RIPPLE FEEDBACK
    # ──────────────────────────────────────────────────────────

    def trigger_ripple(self, pos: tuple, gesture: str):
        """Queue an expanding-ring flash at `pos` for the given gesture."""
        colour = config.RIPPLE_COLORS.get(gesture, config.CURSOR_HIGHLIGHT_COLOR)
        self._ripples.append({"pos": pos, "start": time.time(), "colour": colour})

    def _draw_ripples(self, frame, now):
        alive = []
        for r in self._ripples:
            elapsed = now - r["start"]
            if elapsed > config.RIPPLE_DURATION_SEC:
                continue
            progress = elapsed / config.RIPPLE_DURATION_SEC
            radius   = int(6 + progress * config.RIPPLE_MAX_RADIUS)
            alpha    = max(0.0, 1.0 - progress)

            overlay = frame.copy()
            cv2.circle(overlay, r["pos"], radius, r["colour"], 2, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            alive.append(r)
        self._ripples = alive


# ═══════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════

class VirtualMouseApp:
    """
    Top-level application controller.
    Wires together all subsystems and runs the main loop.
    """

    def __init__(self, show_display: bool = True, launch_dashboard: bool = False):
        self.show_display    = show_display
        self.launch_dashboard = launch_dashboard
        self.running         = False
        self.hud_visible     = not config.HUD_HIDDEN_BY_DEFAULT

        # Subsystems
        self.video      = VideoProcessor()
        self.detector   = HandDetector()
        self.recognizer = GestureRecognizer()
        self.mouse      = MouseController()
        self.tracker    = PerformanceTracker()
        self.overlay    = OverlayRenderer()

        # Cross-thread mailbox so the Tkinter dashboard can show a
        # live Picture-in-Picture view of the camera + hand tracking.
        self.frame_bus  = FrameBus() if config.PIP_ENABLED else None

        _log.info("VirtualMouseApp initialised.")

    # ──────────────────────────────────────────────────────────
    # LIFECYCLE
    # ──────────────────────────────────────────────────────────

    def start(self):
        if not self.video.open():
            _log.critical("Camera unavailable. Exiting.")
            sys.exit(1)

        if self.launch_dashboard:
            self._start_dashboard()

        self.running = True
        _log.info("Starting main loop. Press Q or ESC to quit.")

        # Register graceful shutdown on Ctrl-C
        signal.signal(signal.SIGINT, self._signal_handler)

        try:
            self._loop()
        finally:
            self._shutdown()

    def _signal_handler(self, sig, frame):
        _log.info("Interrupt received.")
        self.running = False

    # ──────────────────────────────────────────────────────────
    # MAIN LOOP
    # ──────────────────────────────────────────────────────────

    def _loop(self):
        while self.running:
            ret, frame = self.video.read()
            if not ret:
                _log.warning("Frame read failed, skipping.")
                continue

            h, w = frame.shape[:2]

            # ── Detect hand ──────────────────────────────────
            hands = self.detector.process(frame)
            hand  = hands[0] if hands else None

            # ── Draw landmarks ───────────────────────────────
            if hand and config.SHOW_LANDMARKS:
                self.detector.draw(frame, hand)

            # ── Recognise gesture ────────────────────────────
            gesture, detail = self.recognizer.recognise(hand, w, h)

            # ── Reliability guard: is this hand's position       ──
            # ── trustworthy enough to drive the cursor right now? ──
            # A hand whose bounding box is touching the frame edge,
            # or whose per-frame confidence has dipped, is exactly
            # the state MediaPipe is in right before tracking is
            # lost — landmarks get noisy there. Rather than feed that
            # noise straight to the cursor (which is what was making
            # the pointer inaccurate as your hand slipped out of
            # frame), we freeze the cursor at its last good position
            # until the hand is back in a reliable zone.
            near_edge = False
            hand_reliable = True
            if hand:
                bx, by, bw, bh = hand.bounding_box
                g = config.EDGE_GUARD_PX
                near_edge = (
                    bx <= g or by <= g
                    or (bx + bw) >= (w - g)
                    or (by + bh) >= (h - g)
                )
                hand_reliable = (not near_edge) and (hand.confidence >= config.MIN_CURSOR_CONFIDENCE)

            # ── Drive mouse ──────────────────────────────────
            cam_cursor = None
            if hand:
                ix, iy = hand.pixels[INDEX_TIP]
                cam_cursor = (ix, iy)
                if hand_reliable:
                    self.mouse.handle(gesture, ix, iy, detail)
                # else: skip this frame entirely — cursor holds its
                # last position rather than jumping on noisy data.

            # ── Analytics tick ───────────────────────────────
            fps = self.tracker.tick(hand is not None)
            accuracy = self.recognizer.accuracy()

            # ── Visual feedback: flash a ripple the instant a  ──
            # ── click / scroll / screenshot gesture fires      ──
            if cam_cursor and gesture in config.RIPPLE_COLORS:
                self.overlay.trigger_ripple(cam_cursor, gesture)

            # ── Render overlay (needed for on-screen window     ──
            # ── AND/OR for the dashboard's live PiP camera feed) ──
            need_pip = (
                self.launch_dashboard
                and config.PIP_ENABLED
                and self.frame_bus is not None
            )
            if self.show_display or need_pip:
                frame = self.overlay.render(
                    frame, fps, gesture, accuracy, cam_cursor,
                    hand is not None, hud_visible=self.hud_visible,
                    near_edge=near_edge,
                )

            if need_pip:
                self.frame_bus.publish(frame)

            if self.show_display:
                cv2.imshow("AI Virtual Mouse", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):   # Q or ESC
                    _log.info("Quit key pressed.")
                    self.running = False
                elif key == ord("r"):
                    self.recognizer.reset_stats()
                    _log.info("Stats reset.")
                elif key == ord("s"):
                    self.mouse._screenshot()
                elif key == ord("h"):
                    self.hud_visible = not self.hud_visible
                    _log.info("HUD %s.", "shown" if self.hud_visible else "hidden — cursor highlight active for clear sight")

    # ──────────────────────────────────────────────────────────
    # SHUTDOWN
    # ──────────────────────────────────────────────────────────

    def _shutdown(self):
        _log.info("Shutting down…")
        self.mouse.release()
        self.video.release()
        self.detector.close()
        cv2.destroyAllWindows()

        # Save session analytics
        self.tracker.save(
            self.recognizer.gesture_stats(),
            self.recognizer.accuracy(),
            self.mouse.stats,
        )
        _log.info("Session saved. Goodbye.")

    # ──────────────────────────────────────────────────────────
    # OPTIONAL DASHBOARD
    # ──────────────────────────────────────────────────────────

    def _start_dashboard(self):
        """Launch Tkinter dashboard in a separate thread."""
        import threading
        from frontend.dashboard import Dashboard
        dash = Dashboard(self.tracker, self.recognizer, frame_bus=self.frame_bus)
        t = threading.Thread(target=dash.run, daemon=True)
        t.start()
        _log.info("Dashboard thread started (live camera PiP %s).",
                   "enabled" if (config.PIP_ENABLED and self.frame_bus) else "disabled")


# ═══════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="AI-Powered Virtual Mouse")
    parser.add_argument("--dashboard",   action="store_true",
                        help="Launch real-time analytics dashboard")
    parser.add_argument("--no-display",  action="store_true",
                        help="Run without OpenCV preview window (headless)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app  = VirtualMouseApp(
        show_display     = not args.no_display,
        launch_dashboard = args.dashboard,
    )
    app.start()
