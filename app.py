"""Live detection. Press q to quit."""
import csv
import time

import cv2
import joblib

from common import (MODEL_FILE, ROOT, create_detector, draw_points,
                    open_camera, put_text)
from sequence import SequenceDetector
from features import improve

if not MODEL_FILE.exists():
    raise SystemExit("No model yet. Run train.py first.")

model = joblib.load(MODEL_FILE)
detect = create_detector()
cam = open_camera()
sequence = SequenceDetector()
alert_until = 0.0

while True:
    ok, frame = cam.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    features, points = detect(frame)
    label, confidence = None, 0.0
    if features:
        draw_points(frame, points)
        probs = model.predict_proba([improve(features)])[0]
        confidence = probs.max()
        label = model.classes_[probs.argmax()] if confidence >= 0.6 else "other"

    now = time.monotonic()
    if sequence.update(label, now):
        alert_until = now + 5
        with open(ROOT / "alerts.csv", "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "SOS"])
        try:
            import winsound  # Windows only
            winsound.PlaySound("SystemExclamation",
                               winsound.SND_ALIAS | winsound.SND_ASYNC)
        except ImportError:
            print("\a")

    put_text(frame, f"Pose: {label or 'no hand'} {confidence:.0%}", 0)
    put_text(frame, f"Sequence step: {sequence.step}/3", 1)
    if now < alert_until:
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1),
                      (0, 0, 255), 12)
        put_text(frame, "SOS SIGNAL DETECTED", 3, (0, 0, 255))
    cv2.imshow("SilentSOS", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
