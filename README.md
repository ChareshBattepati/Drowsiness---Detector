# Drowsiness Detector (Beginner‑Friendly)

This tiny project helps you learn computer vision step‑by‑step by building a webcam drowsiness detector.
It uses **MediaPipe Face Mesh** (for eye landmarks) and **OpenCV** (for video).

---

## 0) What you’ll need
- A laptop/desktop with a webcam.
- Internet access to install Python packages once.
- ~20 minutes.

---

## 1) Install Python (3.10 or 3.11 recommended)

### Windows
1. Go to python.org → Downloads → **Windows** → get Python 3.11.x (64‑bit).
2. Run the installer and **check “Add Python to PATH.”**
3. Finish install.

### macOS (Intel or Apple Silicon/M‑series)
1. Go to python.org → Downloads → **macOS** → get Python 3.11.x **universal2** installer.
2. Run the installer.
3. If macOS asks later, grant **Camera** permission to your Terminal/VS Code.

### Linux (Ubuntu/Debian example)
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
```

---

## 2) Download this starter
After you unzip: you’ll have
```
drowsiness_detector_starter/
  ├─ drowsy_detector.py
  ├─ requirements.txt
  ├─ sound/
  │   └─ alarm.wav
  └─ README.md  (this file)
```

---

## 3) Create a virtual environment

### Windows (PowerShell or Command Prompt)
```bat
cd PATH\TO\drowsiness_detector_starter
python -m venv venv
.env\Scriptsctivate
```

### macOS/Linux (Terminal)
```bash
cd /path/to/drowsiness_detector_starter
python3 -m venv venv
source venv/bin/activate
```

If you see `(venv)` before your prompt, you’re inside the environment.

---

## 4) Install dependencies
With the **venv active**, run:
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If installation ever fails, run it again, or try:
```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

---

## 5) Test your webcam
Run:
```bash
python - << "PY"
import cv2
cap = cv2.VideoCapture(0)
ok, frame = cap.read()
print("Frame OK:", ok, "Shape:", getattr(frame, "shape", None))
cap.release()
PY
```
- If you get `Frame OK: True`, your camera works.
- If False, close other apps that may be using the camera, and on macOS grant Terminal camera access (System Settings → Privacy & Security → Camera).

---

## 6) Run the detector
Still in the project folder with the **venv active**:
```bash
python drowsy_detector.py
```
- The app **calibrates** for a few seconds first while you look at the camera **with eyes open**.
- Then it computes an **EAR** (Eye Aspect Ratio). If it thinks your eyes are closed for too long, it **beeps** and shows **DROWSY**.
- Press **Q** to quit. Press **C** to re‑calibrate.

**Optional arguments:**
```bash
python drowsy_detector.py --help
```
- `--calib-frames N`  (default 50): how many frames to learn your “eyes open” baseline.
- `--threshold X`     (override auto threshold; e.g., 0.26)
- `--consec-frames N` (default 25): how many consecutive closed‑eye frames before alert.
- `--no-sound`        (don’t play the beep).
- `--camera 0`        (choose a different webcam index).

---

## 7) How it works (short version)
- **MediaPipe Face Mesh** gives 468 face landmarks in each video frame.
- We pick a handful around each eye and calculate **EAR**:
  
EAR = (vertical_dist1 + vertical_dist2) / (2 * horizontal_dist)

- When your eyelids close, vertical distances shrink → **EAR drops**.
- If EAR stays below a threshold for `consec-frames`, we raise an alert.

---

## 8) Troubleshooting
- **ImportError: cv2 / mediapipe** → re‑run `pip install -r requirements.txt`.
- **No camera** → close Zoom/Teams, or try `--camera 1` or `--camera 2`.
- **High CPU** → reduce camera resolution in `drowsy_detector.py` (search for `set(cv2.CAP_PROP_FRAME_WIDTH, 640)`).
- **False alarms** → increase `--consec-frames` (e.g., 35–45) or re‑calibrate with **C**.
- **Not sensitive enough** → decrease `--consec-frames` or provide `--threshold` a bit higher than auto (e.g., baseline × 0.8).

---

## 9) Next steps (optional learning)
- Add **on‑screen countdown** before calibration starts.
- Log EAR over time to a CSV and draw a chart.
- Add **yawn detection** using a “mouth aspect ratio.”
- Wrap this into a simple **desktop app** (Streamlit) later.

Have fun! You just built a real‑time ML/vision tool 🥳
