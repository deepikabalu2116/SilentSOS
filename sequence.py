"""Fire only when the three poses appear in order within a time limit."""
STEPS = ["open_palm", "thumb_tucked", "fist_over_thumb"]


class SequenceDetector:
    def __init__(self, hold_frames=5, window=4.0):
        self.hold_frames = hold_frames  # frames a pose must stay stable
        self.window = window            # seconds allowed after the open palm
        self.last = None
        self.count = 0
        self.reset()

    def reset(self):
        self.step = 0
        self.start = 0.0

    def update(self, label, now):
        """Feed one frame's label. Returns True when the signal completes."""
        self.count = self.count + 1 if label == self.last else 1
        self.last = label
        if self.step and now - self.start > self.window:
            self.reset()
        if label is None or self.count < self.hold_frames:
            return False
        if label == STEPS[0]:
            self.step, self.start = 1, now
        elif self.step and label == STEPS[self.step]:
            self.step += 1
            if self.step == len(STEPS):
                self.reset()
                return True
        return False
