#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Beginner-friendly Drowsiness Detector with MediaPipe + OpenCV.

Controls:
  Q  -> quit
  C  -> recalibrate (learn baseline EAR again)

CLI options:
  --calib-frames N   number of frames for baseline (default 50)
  --threshold X      override auto threshold (float)
  --consec-frames N  consecutive closed-eye frames to trigger (default 25)
  --no-sound         disable beep
  --camera N         webcam index (default 0)
"""

import argparse
import time
from collections import deque
import numpy as np
import cv2

try:
    import mediapipe as mp
except Exception as e:
    raise SystemExit("Failed to import mediapipe. Did you run: pip install -r requirements.txt ?\n" + str(e))

# ------- Eye landmark indices for MediaPipe Face Mesh --------
# We use small sets around each eye suitable for an EAR-like metric.
# Left eye (on the image, it's right side of your face):
LEFT = dict(
    corner_left=33, corner_right=133,
    upper1=159, lower1=145,
    upper2=158, lower2=153
)
# Right eye:
RIGHT = dict(
    corner_left=362, corner_right=263,
    upper1=386, lower1=374,
    upper2=385, lower2=380
)

def euclid(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))

def eye_aspect_ratio(landmarks_px, eye_idx):
    # EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    p1 = landmarks_px[eye_idx["corner_left"]]
    p4 = landmarks_px[eye_idx["corner_right"]]
    p2 = landmarks_px[eye_idx["upper1"]]
    p6 = landmarks_px[eye_idx["lower1"]]
    p3 = landmarks_px[eye_idx["upper2"]]
    p5 = landmarks_px[eye_idx["lower2"]]

    horiz = euclid(p1, p4)
    vert1 = euclid(p2, p6)
    vert2 = euclid(p3, p5)
    if horiz <= 1e-6:
        return 0.0
    return (vert1 + vert2) / (2.0 * horiz)

def draw_status(frame, text, ear, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (10, 10), (w - 10, 90), (0, 0, 0), thickness=-1)
    cv2.putText(frame, f"Status: {text}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"EAR: {ear:.3f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)

def play_beep(enable=True):
    if not enable:
        return
    try:
        import simpleaudio as sa
        import os
        wav_path = os.path.join(os.path.dirname(__file__), "sound", "alarm.wav")
        sa.WaveObject.from_wave_file(wav_path).play()
    except Exception:
        # As a last resort, try Windows' winsound
        try:
            import winsound
            winsound.Beep(800, 1000)
        except Exception:
            pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-frames", type=int, default=50, help="frames used to learn open-eye baseline")
    ap.add_argument("--threshold", type=float, default=None, help="fixed EAR threshold (skip auto)")
    ap.add_argument("--consec-frames", type=int, default=25, help="closed-eye frames before alert")
    ap.add_argument("--no-sound", action="store_true", help="disable beep")
    ap.add_argument("--camera", type=int, default=0, help="camera index (0 is default webcam)")
    args = ap.parse_args()

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(args.camera)
    # Set a reasonable resolution for speed/clarity
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    if not cap.isOpened():
        raise SystemExit("Could not open camera. Try a different --camera index, or close other apps using the webcam.")

    baseline_samples = []
    calibrated = False
    threshold = args.threshold
    closed_counter = 0

    # Simple smoothing for EAR
    ear_history = deque(maxlen=5)

    print("Press 'C' to recalibrate at any time. Press 'Q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        h, w = frame.shape[:2]
        ear = None

        if res.multi_face_landmarks:
            face = res.multi_face_landmarks[0]
            # Convert normalized landmarks to pixel coords array
            lm = [(int(p.x * w), int(p.y * h)) for p in face.landmark]

            left_ear = eye_aspect_ratio(lm, LEFT)
            right_ear = eye_aspect_ratio(lm, RIGHT)
            ear = (left_ear + right_ear) / 2.0
            ear_history.append(ear)
            ear_smoothed = float(np.mean(ear_history))

            # Auto-calibration: collect open-eye EAR for N frames
            if threshold is None or not calibrated:
                if len(baseline_samples) < args.calib_frames:
                    baseline_samples.append(ear_smoothed)
                    draw_status(frame, f"Calibrating... {len(baseline_samples)}/{args.calib_frames}", ear_smoothed, (0, 165, 255))
                else:
                    baseline = float(np.median(baseline_samples))
                    # threshold = baseline * 0.75  # typical
                    threshold = baseline * 0.78  # slightly more conservative
                    calibrated = True

            status_color = (0, 255, 0)
            label = "Awake"

            if calibrated:
                if ear_smoothed < threshold:
                    closed_counter += 1
                else:
                    closed_counter = 0

                if closed_counter >= args.consec_frames:
                    label = "DROWSY"
                    status_color = (0, 0, 255)
                    play_beep(enable=(not args.no_sound))
                else:
                    label = "Awake"
                    status_color = (0, 255, 0)

            draw_status(frame, label if calibrated else "Calibrating", ear_smoothed if ear is not None else 0.0, status_color)

            # Draw simple markers on eye corners for visualization
            for idx in [LEFT["corner_left"], LEFT["corner_right"], RIGHT["corner_left"], RIGHT["corner_right"]]:
                cv2.circle(frame, lm[idx], 2, (255, 255, 255), -1)

        else:
            # No face detected
            ear_history.clear()
            if threshold is None:
                draw_status(frame, "No face - calibrate", 0.0, (0, 165, 255))
            else:
                draw_status(frame, "No face", 0.0, (0, 165, 255))

        cv2.putText(frame, "Q: Quit  |  C: Recalibrate", (10, frame.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("Drowsiness Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            break
        if key in (ord('c'), ord('C')):
            baseline_samples = []
            calibrated = False
            threshold = args.threshold  # if user provided one, keep it; else re-auto
            closed_counter = 0
            ear_history.clear()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
