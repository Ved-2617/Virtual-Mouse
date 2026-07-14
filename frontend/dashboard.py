"""
frontend/dashboard.py — Real-Time Analytics Dashboard (Tkinter)
===============================================================
Dark-themed GUI showing:
  • Live FPS graph (canvas-drawn sparkline)
  • Gesture frequency bar chart
  • Session statistics panel
  • Accuracy meter

Launch standalone:
    python -m frontend.dashboard

Or via app.py:
    python app.py --dashboard
"""

from __future__ import annotations

import sys
import os
import threading
import time
import tkinter as tk
from tkinter import ttk, font as tkfont
from typing import TYPE_CHECKING, Optional

# Optional: allow running standalone with mock objects
try:
    import config
    from analytics.performance_tracker import PerformanceTracker
    from gestures.gesture_recognizer import GestureRecognizer
    from utils.helpers import FrameBus
except ImportError:
    # Adjust path for standalone execution
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import config
    from analytics.performance_tracker import PerformanceTracker
    from gestures.gesture_recognizer import GestureRecognizer
    from utils.helpers import FrameBus

# Picture-in-Picture live camera panel needs OpenCV (already a core
# project dependency) + Pillow (already required for pyautogui
# screenshots). Both degrade gracefully if somehow missing.
try:
    import cv2
    _CV2_OK = True
except ImportError:
    _CV2_OK = False

try:
    from PIL import Image, ImageTk
    _PIL_OK = True
except ImportError:
    _PIL_OK = False

# ──────────────────────────────────────────────────────────────
# COLOUR PALETTE  (dark theme)
# ──────────────────────────────────────────────────────────────
BG_DARK     = "#0D0F14"
BG_PANEL    = "#161A22"
BG_CARD     = "#1E2330"
ACCENT_CYAN = "#00E5C8"
ACCENT_BLUE = "#4A90E2"
ACCENT_PINK = "#FF5C8A"
ACCENT_YLW  = "#FFD166"
TEXT_PRI    = "#E8ECF4"
TEXT_SEC    = "#8A94A8"
TEXT_DIM    = "#4A5164"
BORDER      = "#252B3B"

GESTURE_COLORS = {
    "MOVE"         : ACCENT_CYAN,
    "LEFT_CLICK"   : ACCENT_BLUE,
    "RIGHT_CLICK"  : "#A78BFA",
    "DOUBLE_CLICK" : ACCENT_PINK,
    "DRAG"         : "#FB923C",
    "SCROLL_UP"    : ACCENT_YLW,
    "SCROLL_DOWN"  : "#F59E0B",
    "SCREENSHOT"   : "#34D399",
    "NONE"         : TEXT_DIM,
}

REFRESH_MS = 500   # Dashboard refresh interval


# ══════════════════════════════════════════════════════════════
# SPARKLINE CANVAS WIDGET
# ══════════════════════════════════════════════════════════════

class SparklineCanvas(tk.Canvas):
    """
    Lightweight canvas-based line chart for FPS history.
    """

    def __init__(self, master, width=420, height=80, **kw):
        super().__init__(master, width=width, height=height,
                         bg=BG_CARD, highlightthickness=0, **kw)
        self._w = width
        self._h = height

    def update_data(self, values: list, target_fps: float = 30.0):
        self.delete("all")
        if len(values) < 2:
            return

        n   = len(values)
        pad = 8
        w   = self._w - 2 * pad
        h   = self._h - 2 * pad
        mn  = 0
        mx  = max(target_fps * 1.1, max(values))

        def sx(i):  return pad + int(i / (n - 1) * w)
        def sy(v):  return pad + int((1 - (v - mn) / (mx - mn + 1e-9)) * h)

        # Target FPS reference line
        ref_y = sy(target_fps)
        self.create_line(pad, ref_y, pad + w, ref_y,
                         fill=TEXT_DIM, dash=(4, 4), width=1)
        self.create_text(pad + w + 2, ref_y, text=f"{int(target_fps)}", fill=TEXT_DIM,
                         font=("Consolas", 7), anchor="w")

        # Gradient fill (simulate with layered lines)
        pts = [(sx(i), sy(v)) for i, v in enumerate(values)]
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            r, g, b = 0, int(229 * alpha), int(200 * alpha)
            col = f"#{r:02x}{g:02x}{b:02x}"
            # Fill down to baseline
            self.create_line(pts[i-1][0], pts[i-1][1],
                             pts[i][0],   pts[i][1],
                             fill=ACCENT_CYAN, width=2, smooth=True)

        # Current value dot
        lx, ly = pts[-1]
        self.create_oval(lx-4, ly-4, lx+4, ly+4, fill=ACCENT_CYAN, outline="")
        self.create_text(lx, ly - 10, text=f"{values[-1]:.0f}",
                         fill=ACCENT_CYAN, font=("Consolas", 8))


# ══════════════════════════════════════════════════════════════
# GESTURE BAR CHART
# ══════════════════════════════════════════════════════════════

class GestureBarChart(tk.Canvas):
    """Horizontal bar chart for per-gesture counts."""

    BAR_H   = 18
    BAR_PAD = 6
    LABEL_W = 100

    def __init__(self, master, **kw):
        gestures = [g for g in config.GESTURE_LABELS if g != "NONE"]
        h = (self.BAR_H + self.BAR_PAD) * len(gestures) + self.BAR_PAD
        super().__init__(master, height=h, bg=BG_CARD, highlightthickness=0, **kw)
        self._gestures = gestures
        self.bind("<Configure>", lambda e: self._draw({}))

    def update_data(self, counts: dict):
        self._draw(counts)

    def _draw(self, counts: dict):
        self.delete("all")
        w       = self.winfo_width() or 400
        max_val = max((counts.get(g, 0) for g in self._gestures), default=1)
        if max_val == 0:
            max_val = 1
        bar_w   = w - self.LABEL_W - 50

        for i, gesture in enumerate(self._gestures):
            y    = self.BAR_PAD + i * (self.BAR_H + self.BAR_PAD)
            val  = counts.get(gesture, 0)
            fill = GESTURE_COLORS.get(gesture, ACCENT_CYAN)
            norm = val / max_val
            bw   = max(4, int(bar_w * norm))

            # Label
            label = gesture.replace("_", " ")
            self.create_text(self.LABEL_W - 4, y + self.BAR_H // 2,
                             text=label, fill=TEXT_SEC,
                             font=("Consolas", 8), anchor="e")
            # Background track
            self.create_rectangle(self.LABEL_W, y,
                                  self.LABEL_W + bar_w, y + self.BAR_H,
                                  fill=BG_DARK, outline="")
            # Filled bar
            self.create_rectangle(self.LABEL_W, y,
                                  self.LABEL_W + bw, y + self.BAR_H,
                                  fill=fill, outline="")
            # Count label
            self.create_text(self.LABEL_W + bw + 5, y + self.BAR_H // 2,
                             text=str(val), fill=TEXT_PRI,
                             font=("Consolas", 8), anchor="w")


# ══════════════════════════════════════════════════════════════
# STAT CARD
# ══════════════════════════════════════════════════════════════

def make_stat_card(parent, title: str, initial: str = "—") -> tk.StringVar:
    """Create a single stat card. Returns the StringVar for the value label."""
    card = tk.Frame(parent, bg=BG_CARD, padx=14, pady=10)
    card.pack(side="left", expand=True, fill="both", padx=6)

    tk.Label(card, text=title, bg=BG_CARD, fg=TEXT_SEC,
             font=("Consolas", 9)).pack(anchor="w")
    var = tk.StringVar(value=initial)
    tk.Label(card, textvariable=var, bg=BG_CARD, fg=ACCENT_CYAN,
             font=("Consolas", 20, "bold")).pack(anchor="w")
    return var


# ══════════════════════════════════════════════════════════════
# MAIN DASHBOARD
# ══════════════════════════════════════════════════════════════

class Dashboard:
    """
    Dark-themed real-time analytics dashboard.

    Parameters
    ----------
    tracker    : PerformanceTracker instance shared with the app.
    recognizer : GestureRecognizer instance shared with the app.
    """

    def __init__(
        self,
        tracker:    PerformanceTracker,
        recognizer: GestureRecognizer,
        frame_bus:  Optional["FrameBus"] = None,
    ):
        self.tracker    = tracker
        self.recognizer = recognizer
        self.frame_bus  = frame_bus
        self.root: tk.Tk | None = None

        # PiP state
        self._pip_photo = None          # keep a reference or Tk garbage-collects it
        self._pip_last_version = -1
        self._pip_label: tk.Label | None = None

    # ──────────────────────────────────────────────────────────
    # BUILD UI
    # ──────────────────────────────────────────────────────────

    def _build(self):
        self.root = tk.Tk()
        self.root.title("Virtual Mouse — Analytics Dashboard")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(True, True)
        self.root.geometry("900x900")

        # ── Header ───────────────────────────────────────────
        hdr = tk.Frame(self.root, bg=BG_DARK, pady=16)
        hdr.pack(fill="x", padx=20)
        tk.Label(hdr, text="AI VIRTUAL MOUSE", bg=BG_DARK, fg=ACCENT_CYAN,
                 font=("Consolas", 18, "bold")).pack(side="left")
        tk.Label(hdr, text="Real-Time Analytics", bg=BG_DARK, fg=TEXT_SEC,
                 font=("Consolas", 10)).pack(side="left", padx=12)
        self._status_dot = tk.Label(hdr, text="●", bg=BG_DARK, fg=ACCENT_CYAN,
                                    font=("Consolas", 14))
        self._status_dot.pack(side="right")

        sep = tk.Frame(self.root, bg=BORDER, height=1)
        sep.pack(fill="x", padx=20)

        # ── Live camera Picture-in-Picture panel ──────────────
        pip_panel = tk.LabelFrame(self.root, text="  LIVE CAMERA — HAND TRACKING (PiP)  ",
                                   bg=BG_PANEL, fg=TEXT_SEC,
                                   font=("Consolas", 9), bd=0,
                                   pady=8, padx=10)
        pip_panel.pack(fill="x", padx=20, pady=(14, 0))
        self._pip_label = tk.Label(
            pip_panel, bg=BG_DARK, fg=TEXT_DIM,
            text="Waiting for camera feed…",
            font=("Consolas", 9),
            width=config.PIP_WIDTH // 7, height=10,
        )
        self._pip_label.pack(pady=4)

        # ── Stat cards ───────────────────────────────────────
        cards_frame = tk.Frame(self.root, bg=BG_DARK, pady=14)
        cards_frame.pack(fill="x", padx=14)
        self._fps_var      = make_stat_card(cards_frame, "LIVE FPS")
        self._avg_fps_var  = make_stat_card(cards_frame, "AVG FPS")
        self._accuracy_var = make_stat_card(cards_frame, "ACCURACY")
        self._frames_var   = make_stat_card(cards_frame, "FRAMES")
        self._duration_var = make_stat_card(cards_frame, "DURATION")

        # ── FPS graph ─────────────────────────────────────────
        graph_panel = tk.LabelFrame(self.root, text="  FPS HISTORY  ",
                                    bg=BG_PANEL, fg=TEXT_SEC,
                                    font=("Consolas", 9), bd=0,
                                    pady=8, padx=10)
        graph_panel.pack(fill="x", padx=20, pady=(0, 10))
        self._sparkline = SparklineCanvas(graph_panel, height=80)
        self._sparkline.pack(fill="x", expand=True)

        # ── Gesture bar chart ─────────────────────────────────
        gesture_panel = tk.LabelFrame(self.root, text="  GESTURE COUNTS  ",
                                      bg=BG_PANEL, fg=TEXT_SEC,
                                      font=("Consolas", 9), bd=0,
                                      pady=8, padx=10)
        gesture_panel.pack(fill="both", expand=True, padx=20, pady=(0, 14))
        self._bar_chart = GestureBarChart(gesture_panel)
        self._bar_chart.pack(fill="both", expand=True)

        # ── Footer ───────────────────────────────────────────
        ftr = tk.Frame(self.root, bg=BG_DARK, pady=6)
        ftr.pack(fill="x")
        tk.Label(ftr, text="AI-Powered Virtual Mouse  •  Python / OpenCV / MediaPipe",
                 bg=BG_DARK, fg=TEXT_DIM, font=("Consolas", 8)).pack()

    # ──────────────────────────────────────────────────────────
    # REFRESH LOOP
    # ──────────────────────────────────────────────────────────

    def _refresh(self):
        try:
            fps      = self.tracker.fps
            avg_fps  = self.tracker.average_fps()
            accuracy = self.recognizer.accuracy()
            frames   = self.tracker.frame_count
            duration = self.tracker.session_duration_seconds()
            history  = self.tracker.fps_history
            counts   = self.recognizer.gesture_stats()

            self._fps_var.set(f"{fps:.1f}")
            self._avg_fps_var.set(f"{avg_fps:.1f}")
            self._accuracy_var.set(f"{accuracy:.1f}%")
            self._frames_var.set(str(frames))
            self._duration_var.set(f"{int(duration // 60)}m {int(duration % 60)}s")

            if history:
                self._sparkline.update_data(history[-60:], config.TARGET_FPS)

            self._bar_chart.update_data(counts)

            # Pulse the status dot
            current_colour = self._status_dot.cget("fg")
            self._status_dot.configure(
                fg=ACCENT_CYAN if current_colour == TEXT_DIM else TEXT_DIM
            )

        except Exception:
            pass  # Never crash the dashboard refresh
        finally:
            if self.root:
                self.root.after(REFRESH_MS, self._refresh)

    # ──────────────────────────────────────────────────────────
    # PUBLIC RUN
    # ──────────────────────────────────────────────────────────

    def run(self):
        """Build and run the Tkinter event loop (blocking)."""
        self._build()
        self.root.after(REFRESH_MS, self._refresh)
        if self.frame_bus is not None:
            self.root.after(config.PIP_REFRESH_MS, self._pip_loop)
        self.root.mainloop()

    # ──────────────────────────────────────────────────────────
    # PICTURE-IN-PICTURE  (live camera + hand-tracking preview)
    # ──────────────────────────────────────────────────────────

    def _pip_loop(self):
        """Runs on its own faster cadence than the stats refresh so
        the camera preview feels live rather than choppy."""
        self._refresh_pip()
        if self.root:
            self.root.after(config.PIP_REFRESH_MS, self._pip_loop)

    def _refresh_pip(self):
        if not (_CV2_OK and _PIL_OK and self.frame_bus is not None and self._pip_label):
            return
        try:
            frame, version = self.frame_bus.latest()
            if frame is None or version == self._pip_last_version:
                return
            self._pip_last_version = version

            h, w = frame.shape[:2]
            target_w = config.PIP_WIDTH
            target_h = max(1, int(target_w * h / w))
            small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            self._pip_photo = photo   # keep a reference alive
            self._pip_label.configure(image=photo, text="", width=target_w, height=target_h)
        except Exception:
            pass  # Never let a PiP hiccup crash the dashboard


# ──────────────────────────────────────────────────────────────
# STANDALONE LAUNCH
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Run dashboard with live-updating mock data for testing UI
    tracker    = PerformanceTracker()
    recognizer = GestureRecognizer()

    import random
    def _fake_ticks():
        while True:
            tracker.tick(True)
            time.sleep(0.033)

    threading.Thread(target=_fake_ticks, daemon=True).start()

    dash = Dashboard(tracker, recognizer)
    dash.run()
