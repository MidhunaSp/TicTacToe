"""
hand_detector.py
Hand tracking using the MediaPipe Tasks API (HandLandmarker) with the
hand_landmarker.task model bundle, run in VIDEO mode for smooth
per-frame tracking.

This is the newer Tasks API (as opposed to the older mp.solutions.hands
API) — it needs a model file (hand_landmarker.task) sitting next to
this script. If it's missing, we download it automatically the first
time the app runs.
"""

import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

THUMB_TIP = 4
INDEX_TIP = 8
INDEX_MCP = 5
WRIST = 0

# Standard 21-point hand landmark connections. Hardcoded here rather
# than pulled from mp.solutions.hands, since that older "solutions"
# API has been removed/changed across recent mediapipe versions and
# we only need this connection list, not the whole legacy module.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]


def ensure_model():
    """Download the hand_landmarker.task model bundle if it isn't
    already present next to this script."""
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        return
    print(f"Downloading hand landmark model to {MODEL_PATH} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model download complete.")
    except Exception as e:
        raise RuntimeError(
            f"Could not download hand_landmarker.task automatically ({e}).\n"
            f"Please download it manually from:\n{MODEL_URL}\n"
            f"and place it at: {MODEL_PATH}"
        )


class Hand:
    """Snapshot of a single tracked hand for one frame."""

    def __init__(self, landmarks, frame_w, frame_h):
        self.landmarks = landmarks  # list of (x, y, z) normalized
        self.frame_w = frame_w
        self.frame_h = frame_h

    def px(self, idx):
        x, y, _ = self.landmarks[idx]
        return int(x * self.frame_w), int(y * self.frame_h)

    def norm(self, idx):
        x, y, _ = self.landmarks[idx]
        return x, y

    def hand_size(self):
        wx, wy = self.norm(WRIST)
        mx, my = self.norm(INDEX_MCP)
        return math.hypot(mx - wx, my - wy) + 1e-6

    def pinch_distance(self):
        tx, ty = self.norm(THUMB_TIP)
        ix, iy = self.norm(INDEX_TIP)
        raw = math.hypot(tx - ix, ty - iy)
        return raw / self.hand_size() * 0.3

    def index_tip_px(self):
        return self.px(INDEX_TIP)


class HandDetector:
    def __init__(self, num_hands=1, detection_confidence=0.6, tracking_confidence=0.5):
        ensure_model()

        base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_time = time.time()

    def process(self, frame_bgr):
        """Run detection on a BGR frame. Returns a list of Hand objects."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - self._start_time) * 1000)

        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        h, w = frame_bgr.shape[:2]
        hands = []
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                pts = [(lm.x, lm.y, lm.z) for lm in hand_landmarks]
                hands.append(Hand(pts, w, h))
        return hands

    def draw_landmarks(self, frame_bgr, hands):
        """Simple manual landmark drawing (Tasks API doesn't ship the
        same drawing_utils convenience as the legacy solutions API)."""
        for hand in hands:
            pts_px = [hand.px(i) for i in range(len(hand.landmarks))]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame_bgr, pts_px[a], pts_px[b], (0, 200, 0), 2)
            for p in pts_px:
                cv2.circle(frame_bgr, p, 4, (0, 255, 255), cv2.FILLED)

    def close(self):
        self.landmarker.close()


class FPSCounter:
    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self.fps = 0.0
        self._last = time.time()

    def tick(self):
        now = time.time()
        dt = now - self._last
        self._last = now
        if dt > 0:
            instant = 1.0 / dt
            self.fps = self.smoothing * self.fps + (1 - self.smoothing) * instant
        return self.fps
