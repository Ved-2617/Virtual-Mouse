"""
config.py — Central Configuration Management
=============================================
AI-Powered Virtual Mouse | Computer Vision Project
All tunable parameters, thresholds, and constants in one place.
"""

import os
from dataclasses import dataclass, field
from typing import Tuple


# ──────────────────────────────────────────
#  CAMERA & DISPLAY
# ──────────────────────────────────────────
CAMERA_INDEX          = 0          # Webcam index (0 = default)
FRAME_WIDTH           = 640        # Capture width in pixels
FRAME_HEIGHT          = 480        # Capture height in pixels
FLIP_HORIZONTAL       = True       # Mirror image (natural feel)
TARGET_FPS            = 30         # Desired capture FPS

# ──────────────────────────────────────────
#  MEDIAPIPE HAND DETECTION
# ──────────────────────────────────────────
MP_MAX_NUM_HANDS          = 1      # Track one hand for performance
MP_MIN_DETECTION_CONFIDENCE = 0.75
MP_MIN_TRACKING_CONFIDENCE  = 0.70
MP_MODEL_COMPLEXITY         = 1    # 0=lite, 1=full

# ──────────────────────────────────────────
#  SCREEN MAPPING
# ──────────────────────────────────────────
# Active region of camera frame mapped to full screen
# Shrink inward so edge gestures are still reachable
SCREEN_MARGIN_X = 80   # pixels to clip on left/right
SCREEN_MARGIN_Y = 60   # pixels to clip on top/bottom

# ──────────────────────────────────────────
#  CURSOR SMOOTHING
# ──────────────────────────────────────────
SMOOTHING_FACTOR    = 0.18   # Lower = smoother, higher = more responsive (0.0–1.0)
SMOOTHING_WINDOW    = 5      # Rolling average window size
JITTER_THRESHOLD    = 4      # Pixel distance below which movement is ignored

# ──────────────────────────────────────────
#  GESTURE THRESHOLDS  (all distances in 0-1 normalised space)
# ──────────────────────────────────────────
# A "pinch" is detected when two landmarks are closer than this value
CLICK_PINCH_THRESHOLD        = 0.045   # Index tip ↔ thumb tip
RIGHT_CLICK_PINCH_THRESHOLD  = 0.045   # Middle tip ↔ thumb tip
DOUBLE_CLICK_THRESHOLD       = 0.040   # Rapid double pinch
DRAG_HOLD_THRESHOLD          = 0.042   # Sustained index-thumb pinch
SCROLL_PINCH_THRESHOLD       = 0.050   # Pinky tip ↔ thumb tip
SCREENSHOT_THRESHOLD         = 0.040   # All-fingers-folded fist

# Minimum frames a gesture must persist before it fires (debounce)
GESTURE_DEBOUNCE_FRAMES  = 4
DOUBLE_CLICK_MAX_GAP_MS  = 400   # Max ms between two clicks to register dbl-click

# ──────────────────────────────────────────
#  SCROLL
# ──────────────────────────────────────────
SCROLL_SENSITIVITY   = 3     # Scroll wheel clicks per gesture step
SCROLL_DEAD_ZONE     = 25    # Pixels of vertical movement before scroll fires

# ──────────────────────────────────────────
#  DRAG & DROP
# ──────────────────────────────────────────
DRAG_HOLD_FRAMES     = 6     # Frames of sustained pinch → drag starts

# ──────────────────────────────────────────
#  PERFORMANCE ANALYTICS
# ──────────────────────────────────────────
ANALYTICS_WINDOW_SECONDS  = 5    # FPS rolling average window
STATS_SAVE_PATH           = os.path.join(os.path.dirname(__file__), "data", "session_stats.json")

# ──────────────────────────────────────────
#  LOGGING
# ──────────────────────────────────────────
LOG_LEVEL    = "INFO"   # DEBUG | INFO | WARNING | ERROR
LOG_FILE     = os.path.join(os.path.dirname(__file__), "logs", "virtual_mouse.log")
LOG_TO_FILE  = True
LOG_TO_CONSOLE = True

# ──────────────────────────────────────────
#  DISPLAY / OVERLAY
# ──────────────────────────────────────────
SHOW_LANDMARKS       = True    # Draw 21-point skeleton
SHOW_FPS             = True    # Overlay FPS counter
SHOW_GESTURE_LABEL   = True    # Show active gesture name
SHOW_CURSOR_TRAIL    = True    # Draw cursor history trail
CURSOR_TRAIL_LENGTH  = 8       # Number of trail points

# BGR colour palette for overlay
COLOR_LANDMARK_DOT   = (0, 255, 180)
COLOR_LANDMARK_LINE  = (0, 180, 255)
COLOR_INDEX_TIP      = (255, 80, 0)
COLOR_GESTURE_TEXT   = (255, 255, 255)
COLOR_FPS_TEXT       = (100, 255, 100)
COLOR_WARNING_TEXT   = (0, 80, 255)
COLOR_TRAIL          = (255, 165, 0)
COLOR_ACTIVE_GESTURE = (0, 255, 100)

FONT_SCALE_LARGE  = 0.8
FONT_SCALE_SMALL  = 0.55
FONT_THICKNESS    = 2

# ──────────────────────────────────────────
#  GESTURE NAMES  (human-readable labels)
# ──────────────────────────────────────────
GESTURE_LABELS = {
    "MOVE"          : "🖱 Move Cursor",
    "LEFT_CLICK"    : "🖱 Left Click",
    "RIGHT_CLICK"   : "🖱 Right Click",
    "DOUBLE_CLICK"  : "🖱 Double Click",
    "DRAG"          : "✋ Drag",
    "SCROLL_UP"     : "⬆ Scroll Up",
    "SCROLL_DOWN"   : "⬇ Scroll Down",
    "SCREENSHOT"    : "📸 Screenshot",
    "NONE"          : "—",
}

# ──────────────────────────────────────────
#  CURSOR HIGHLIGHT  (clear-sight fingertip cursor)
# ──────────────────────────────────────────
# A pulsing glow + crosshair drawn at the tracked fingertip so the
# cursor stays clearly visible even when the on-screen HUD panel is
# hidden (press "H" in the camera window to toggle the HUD).
SHOW_CURSOR_HIGHLIGHT             = True
CURSOR_HIGHLIGHT_RADIUS           = 14      # base ring radius (px)
CURSOR_HIGHLIGHT_COLOR            = (0, 255, 255)   # cyan  (BGR) — HUD visible
CURSOR_HIGHLIGHT_COLOR_HUD_HIDDEN = (0, 215, 255)   # warmer amber-cyan — HUD hidden, extra pop
CURSOR_PULSE_SPEED                = 4.0     # pulse speed, radians/sec
HUD_HIDDEN_BY_DEFAULT             = False   # start with the HUD panel visible

# ──────────────────────────────────────────
#  CLICK / GESTURE RIPPLE FEEDBACK
# ──────────────────────────────────────────
# A short expanding ring flashes at the cursor whenever a click,
# scroll, or screenshot gesture actually fires, so actions get
# immediate, unambiguous visual confirmation.
SHOW_CLICK_RIPPLE   = True
RIPPLE_DURATION_SEC = 0.35
RIPPLE_MAX_RADIUS   = 38
RIPPLE_COLORS = {
    "LEFT_CLICK"   : (80, 220, 255),
    "RIGHT_CLICK"  : (255, 140, 80),
    "DOUBLE_CLICK" : (180, 100, 255),
    "SCROLL_UP"    : (100, 220, 255),
    "SCROLL_DOWN"  : (60, 180, 255),
    "SCREENSHOT"   : (140, 230, 120),
}

# ──────────────────────────────────────────
#  GESTURE HYSTERESIS  (fewer mis-fires → higher effective accuracy)
# ──────────────────────────────────────────
# Once a pinch is registered, fingers must separate past
# (enter_threshold + PINCH_HYSTERESIS) to release it — this stops
# clicks/scrolls flickering on/off when a pinch distance hovers
# right at the threshold.
PINCH_HYSTERESIS = 0.010

# ──────────────────────────────────────────
#  CURSOR SMOOTHING — ONE-EURO FILTER
# ──────────────────────────────────────────
# Adaptive filter: smooths slow drift (less jitter) while staying
# responsive to fast intentional moves (less lag) — meaningfully
# more accurate pointer placement than a fixed rolling average.
USE_ONE_EURO_FILTER = True
ONE_EURO_MIN_CUTOFF = 0.8   # lower = smoother when moving slowly
ONE_EURO_BETA        = 0.4  # higher = snappier when moving quickly
ONE_EURO_D_CUTOFF    = 1.0

# ──────────────────────────────────────────
#  PICTURE-IN-PICTURE  (live camera preview in the dashboard)
# ──────────────────────────────────────────
PIP_ENABLED    = True
PIP_WIDTH      = 320    # preview width in pixels (height auto-scaled)
PIP_REFRESH_MS = 66     # ~15 FPS refresh — smooth enough, light on CPU

# ──────────────────────────────────────────
#  TRACKING SAFE-ZONE  (fixes "hand slips out of frame → cursor goes
#  inaccurate" — shows you the boundary and stops feeding the cursor
#  unreliable coordinates right before/while the hand leaves frame)
# ──────────────────────────────────────────
# If the hand's bounding box gets within this many pixels of any
# camera-frame edge, its landmarks are treated as unreliable (this is
# exactly the zone where MediaPipe starts clipping fingers and the
# landmark positions get noisy) — the cursor freezes at its last good
# position instead of jumping around.
EDGE_GUARD_PX          = 26
# Below this confidence, also freeze the cursor rather than trust the
# position (stricter than MP_MIN_TRACKING_CONFIDENCE, which just
# decides whether MediaPipe reports a hand at all).
MIN_CURSOR_CONFIDENCE  = 0.80
# Draw the active tracking boundary (== the region SCREEN_MARGIN_X/Y
# crops to) on screen, so you can see where "safe" ends before your
# hand actually leaves frame.
SHOW_SAFE_ZONE_BOX     = True
SAFE_ZONE_COLOR        = (0, 200, 255)   # cyan-ish — hand comfortably inside
SAFE_ZONE_WARN_COLOR   = (0, 60, 255)    # red — hand at/near the edge
