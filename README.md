# SilentSOS: Hand Gesture Distress Detection

A webcam prototype that detects the "Signal for Help" gesture, introduced by
the Canadian Women's Foundation, and raises an on-screen and sound alert.
It also recognises thumbs up, peace and OK signs.

## The SOS signal
Open palm → thumb tucked into palm → fingers folded over thumb,
completed within 4 seconds.

## How it works
1. MediaPipe finds 21 landmarks on the hand.
2. Features are normalised for position, size and rotation, with
   thumb-to-finger distances added.
3. A Random Forest classifies seven pose classes.
4. An alert fires only when the three SOS poses occur in order.

## Tech stack
Python 3.11, OpenCV, MediaPipe, scikit-learn, pandas

## Setup (Windows)
```powershell
py -3.11 -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
```

## Run
```powershell
.\venv\Scripts\python collect.py   # run twice to record two sessions
.\venv\Scripts\python train.py
.\venv\Scripts\python app.py
```
The first run downloads the hand model, so it needs internet.
In `collect.py`, keys 1-7 start and stop recording each pose. Press q to quit.
Record all seven poses in both sessions.

## Files
| File | Purpose |
|---|---|
| common.py | Hand detection and shared settings |
| features.py | Feature engineering |
| collect.py | Data recording |
| train.py | Training and evaluation |
| sequence.py | Gesture order logic |
| test_sequence.py | Tests for the order logic |
| app.py | Live detection |

## Results
Live self-test on one laptop webcam:
- SOS sequence detected: 10/10 attempts
- Thumbs up, peace and OK signs recognised: 10/10 attempts each
- False alerts in 3 minutes of other gestures: 0

In an earlier four-class version, feature engineering raised frame accuracy
from 78% to 99%. The same session guided the fix, so it was not fully unseen.

## Limitations
Prototype only, not a safety system. It uses self-recorded data, has limited
testing across people and lighting, and sends no message to anyone.