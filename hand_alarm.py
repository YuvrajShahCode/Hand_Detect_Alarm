"""
Hand & Finger Detection Alarm (MediaPipe Tasks API version)
-------------------------------------------------------------
Detects your hand via webcam using the modern MediaPipe HandLandmarker.
If a hand is raised (visible) or a certain number of fingers are shown,
it plays an alarm sound.

Install dependencies first:
    pip install opencv-python mediapipe numpy simpleaudio

Download the model file (once) into the same folder as this script:
    curl -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Run:
    python hand_alarm.py

Press 'q' to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
import simpleaudio as sa
import threading
import time
import os

from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
TRIGGER_MODE = "any_hand"      # "any_hand" -> alarm on ANY hand detected
                                 # "finger_count" -> alarm only when FINGER_COUNT fingers are up
FINGER_COUNT = 5                 # used only if TRIGGER_MODE == "finger_count"
ALARM_COOLDOWN = 2.0              # seconds between repeated alarms
CONFIDENCE_FRAMES = 5             # consecutive frames required before triggering
MODEL_PATH = "hand_landmarker.task"

# ---------------------------------------------------------
# ALARM SOUND (generated tone, no external file needed)
# ---------------------------------------------------------
def generate_beep(frequency=1000, duration=0.6, volume=0.5, sample_rate=44100):
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(frequency * t * 2 * np.pi)
    audio = (tone * volume * 32767).astype(np.int16)
    return audio, sample_rate

_beep_audio, _sample_rate = generate_beep()

def play_alarm():
    def _play():
        play_obj = sa.play_buffer(_beep_audio, 1, 2, _sample_rate)
        play_obj.wait_done()
    threading.Thread(target=_play, daemon=True).start()

# ---------------------------------------------------------
# HAND LANDMARKER SETUP (new Tasks API)
# ---------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file '{MODEL_PATH}' not found. Download it first with:\n"
        f"curl -o hand_landmarker.task "
        f"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )

base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)
landmarker = vision.HandLandmarker.create_from_options(options)

# Landmark indices for fingertip and pip joints (thumb handled separately)
FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]
THUMB_TIP, THUMB_IP = 4, 3

# Connections for drawing (same topology as the old solutions.HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def count_fingers(landmarks, handedness_label):
    fingers_up = 0

    if handedness_label == "Right":
        if landmarks[THUMB_TIP].x < landmarks[THUMB_IP].x:
            fingers_up += 1
    else:
        if landmarks[THUMB_TIP].x > landmarks[THUMB_IP].x:
            fingers_up += 1

    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if landmarks[tip].y < landmarks[pip].y:
            fingers_up += 1

    return fingers_up


def draw_landmarks(frame, landmarks):
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


# ---------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    last_alarm_time = 0
    trigger_streak = 0
    start_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        hand_detected = False
        total_fingers = 0

        if result.hand_landmarks:
            hand_detected = True
            for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                label = handedness[0].category_name  # "Left" or "Right"
                draw_landmarks(frame, hand_landmarks)
                total_fingers += count_fingers(hand_landmarks, label)

        if TRIGGER_MODE == "any_hand":
            condition_met = hand_detected
        else:
            condition_met = (total_fingers == FINGER_COUNT)

        trigger_streak = trigger_streak + 1 if condition_met else 0

        now = time.time()
        if trigger_streak >= CONFIDENCE_FRAMES and (now - last_alarm_time) > ALARM_COOLDOWN:
            play_alarm()
            last_alarm_time = now
            cv2.putText(frame, "ALARM!", (30, 100), cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (0, 0, 255), 4)

        status_text = f"Fingers: {total_fingers}" if hand_detected else "No hand detected"
        cv2.putText(frame, status_text, (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)

        cv2.imshow("Hand Detection Alarm", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()