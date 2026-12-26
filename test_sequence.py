"""Run: python test_sequence.py"""
from sequence import STEPS, SequenceDetector


def run(labels, gap=0.05):
    d = SequenceDetector()
    frames = [x for label in labels for x in [label] * 6]
    return any([d.update(x, i * gap) for i, x in enumerate(frames)])


assert run(STEPS)                  # correct order
assert not run(STEPS[::-1])        # wrong order
assert not run(STEPS[1:])          # no open palm
assert not run(STEPS, gap=0.5)     # too slow
print("All sequence tests passed")
