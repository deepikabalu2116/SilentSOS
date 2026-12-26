"""Shared code: hand detection and feature extraction."""
import math
import time
import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).parent
TASK_FILE = ROOT / "hand_landmarker.task"
TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task")
DATA_FILE = ROOT / "data.csv"
MODEL_FILE = ROOT / "model.joblib"
LABELS = ["open_palm", "thumb_tucked", "fist_over_thumb", "other",
          "thumbs_up", "peace_sign", "ok_sign"]

def create_detector():
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    if not TASK_FILE.exists():
        print("Downloading hand model (first run only)...")
        part = TASK_FILE.with_suffix(".part")
        urllib.request.urlretrieve(TASK_URL, part)
        part.replace(TASK_FILE)

    options = vision.HandLandmarkerOptions(
        # Loading from bytes avoids Windows path problems
        base_options=python.BaseOptions(model_asset_buffer=TASK_FILE.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    last_ms = [0]

    def detect(frame):
        """Return (features, pixel_points), or (None, None) if no hand."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode needs strictly increasing timestamps
        last_ms[0] = max(last_ms[0] + 1, int(time.monotonic() * 1000))
        result = detector.detect_for_video(image, last_ms[0])
        if not result.hand_landmarks:
            return None, None
        h, w = frame.shape[:2]
        points = [(lm.x * w, lm.y * h) for lm in result.hand_landmarks[0]]
        side = result.handedness[0][0].category_name
        return to_features(points, side), [(int(x), int(y)) for x, y in points]

    return detect


def to_features(points, side):
    """42 numbers that ignore hand position, size and left/right."""
    wx, wy = points[0]  # point 0 is the wrist
    rel = [(x - wx, y - wy) for x, y in points]
    scale = max(math.hypot(x, y) for x, y in rel) or 1.0
    flip = -1 if side == "Left" else 1
    return [v for x, y in rel for v in (flip * x / scale, y / scale)]


def draw_points(frame, points):
    for p in points:
        cv2.circle(frame, p, 4, (0, 255, 0), -1)


def put_text(frame, text, row, color=(255, 255, 255)):
    cv2.putText(frame, text, (10, 30 + 32 * row),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def open_camera():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Camera not found. Close other camera apps and check "
                         "Windows Settings > Privacy & security > Camera.")
    return cam
