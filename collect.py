"""Record training data. Keys: 1-4 start/stop recording a class, q quits."""
import csv
import time

import cv2

from common import (DATA_FILE, LABELS, create_detector, draw_points,
                    open_camera, put_text)

session = time.strftime("%Y%m%d_%H%M%S")  # one ID per run of this script
detect = create_detector()
cam = open_camera()
counts = {name: 0 for name in LABELS}
recording = None
new_file = not DATA_FILE.exists()

with open(DATA_FILE, "a", newline="") as f:
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["session", "label"] + [f"f{i}" for i in range(42)])
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        features, points = detect(frame)
        if points:
            draw_points(frame, points)
            if recording:
                writer.writerow([session, recording] + features)
                counts[recording] += 1
        for i, name in enumerate(LABELS):
            put_text(frame, f"{i + 1}: {name} ({counts[name]})", i)
        put_text(frame, f"Recording: {recording or 'OFF'}", len(LABELS), (0, 255, 255))
        cv2.imshow("Collect data", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key <= ord(str(len(LABELS))):
            chosen = LABELS[key - ord("1")]
            recording = None if recording == chosen else chosen

cam.release()
cv2.destroyAllWindows()
print("Saved this session:", counts)
