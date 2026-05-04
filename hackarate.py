import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
import os
import pickle

# ─── MediaPipe Setup ───────────────────────────────────────────────────────────
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# ─── Load ML Model (if trained) ───────────────────────────────────────────────
ML_MODEL  = None
ML_LABELS = None

if os.path.exists("hackarate_model.pkl") and os.path.exists("hackarate_labels.pkl"):
    with open("hackarate_model.pkl", "rb") as f:
        ML_MODEL = pickle.load(f)
    with open("hackarate_labels.pkl", "rb") as f:
        ML_LABELS = pickle.load(f)
    print("  ✅ Trained ML model loaded — using YOUR moves")
else:
    print("  ⚠️  No trained model found — using rule-based detection")
    print("     Run hackarate_collect.py + hackarate_train.py to train your own\n")

# ─── Angle Calculator ──────────────────────────────────────────────────────────
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def get_coords(landmarks, idx, w, h):
    lm = landmarks[idx]
    return [lm.x * w, lm.y * h]

# ─── ML Classifier ─────────────────────────────────────────────────────────────
def classify_move_ml(landmarks):
    row = []
    for lm in landmarks:
        row.extend([lm.x, lm.y, lm.z, lm.visibility])

    proba     = ML_MODEL.predict_proba([row])[0]
    best_idx  = np.argmax(proba)
    confidence = proba[best_idx]
    move      = ML_LABELS.classes_[best_idx]

    if confidence < 0.5:
        return ("Uncertain... 🤔", f"{confidence*100:.0f}% confidence")

    return (move.replace("_", " ") + " 🥋", f"{confidence*100:.0f}% confidence")

# ─── Rule-Based Classifier (fallback) ─────────────────────────────────────────
def classify_move_rules(landmarks, w, h):
    L = mp_pose.PoseLandmark

    l_shoulder = get_coords(landmarks, L.LEFT_SHOULDER, w, h)
    r_shoulder = get_coords(landmarks, L.RIGHT_SHOULDER, w, h)
    l_elbow    = get_coords(landmarks, L.LEFT_ELBOW, w, h)
    r_elbow    = get_coords(landmarks, L.RIGHT_ELBOW, w, h)
    l_wrist    = get_coords(landmarks, L.LEFT_WRIST, w, h)
    r_wrist    = get_coords(landmarks, L.RIGHT_WRIST, w, h)
    l_hip      = get_coords(landmarks, L.LEFT_HIP, w, h)
    r_hip      = get_coords(landmarks, L.RIGHT_HIP, w, h)
    l_knee     = get_coords(landmarks, L.LEFT_KNEE, w, h)
    r_knee     = get_coords(landmarks, L.RIGHT_KNEE, w, h)
    l_ankle    = get_coords(landmarks, L.LEFT_ANKLE, w, h)
    r_ankle    = get_coords(landmarks, L.RIGHT_ANKLE, w, h)

    l_knee_angle  = calculate_angle(l_hip, l_knee, l_ankle)
    r_knee_angle  = calculate_angle(r_hip, r_knee, r_ankle)
    l_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
    r_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

    l_wrist_y    = landmarks[L.LEFT_WRIST].y
    r_wrist_y    = landmarks[L.RIGHT_WRIST].y
    l_shoulder_y = landmarks[L.LEFT_SHOULDER].y
    r_shoulder_y = landmarks[L.RIGHT_SHOULDER].y
    l_knee_y     = landmarks[L.LEFT_KNEE].y
    r_knee_y     = landmarks[L.RIGHT_KNEE].y
    l_hip_y      = landmarks[L.LEFT_HIP].y
    r_hip_y      = landmarks[L.RIGHT_HIP].y
    l_ankle_x    = landmarks[L.LEFT_ANKLE].x
    r_ankle_x    = landmarks[L.RIGHT_ANKLE].x
    l_hip_x      = landmarks[L.LEFT_HIP].x
    r_hip_x      = landmarks[L.RIGHT_HIP].x
    l_wrist_x    = landmarks[L.LEFT_WRIST].x
    r_wrist_x    = landmarks[L.RIGHT_WRIST].x

    if l_knee_y < l_hip_y - 0.15 and l_knee_angle < 120:
        return ("Mae Geri (Front Kick) 🦵", "LEFT LEG")
    if r_knee_y < r_hip_y - 0.15 and r_knee_angle < 120:
        return ("Mae Geri (Front Kick) 🦵", "RIGHT LEG")
    if abs(l_ankle_x - l_hip_x) > 0.3 and l_knee_angle > 130:
        return ("Yoko Geri (Side Kick) 🦵", "LEFT LEG")
    if abs(r_ankle_x - r_hip_x) > 0.3 and r_knee_angle > 130:
        return ("Yoko Geri (Side Kick) 🦵", "RIGHT LEG")
    if r_elbow_angle > 155 and r_wrist_y < r_shoulder_y + 0.1:
        return ("Gyaku Zuki (Reverse Punch) 👊", "RIGHT ARM")
    if l_elbow_angle > 155 and l_wrist_y < l_shoulder_y + 0.1:
        return ("Gyaku Zuki (Reverse Punch) 👊", "LEFT ARM")

    head_y = landmarks[L.NOSE].y
    if l_wrist_y < head_y - 0.05 and l_elbow_angle > 100:
        return ("Age Uke (Upper Block) 🛡️", "LEFT ARM")
    if r_wrist_y < head_y - 0.05 and r_elbow_angle > 100:
        return ("Age Uke (Upper Block) 🛡️", "RIGHT ARM")
    if l_wrist_y > l_hip_y + 0.15 and l_elbow_angle < 160:
        return ("Gedan Barai (Low Block) 🛡️", "LEFT ARM")
    if r_wrist_y > r_hip_y + 0.15 and r_elbow_angle < 160:
        return ("Gedan Barai (Low Block) 🛡️", "RIGHT ARM")

    mid_x = (landmarks[L.LEFT_SHOULDER].x + landmarks[L.RIGHT_SHOULDER].x) / 2
    if abs(r_wrist_x - mid_x) < 0.12 and abs(r_wrist_y - r_shoulder_y) < 0.12:
        return ("Shuto Uke (Knife-Hand Block) 🤚", "RIGHT ARM")
    if abs(l_wrist_x - mid_x) < 0.12 and abs(l_wrist_y - l_shoulder_y) < 0.12:
        return ("Shuto Uke (Knife-Hand Block) 🤚", "LEFT ARM")

    foot_distance = abs(l_ankle_x - r_ankle_x)
    if foot_distance > 0.35 and (l_knee_angle < 145 or r_knee_angle < 145):
        return ("Zenkutsu Dachi (Front Stance) 🥋", "STANCE")

    return ("Yoi (Ready) ⬜", "")

# ─── Unified Classifier — auto-picks ML or rules ──────────────────────────────
def classify_move(landmarks, w, h):
    if ML_MODEL is not None:
        return classify_move_ml(landmarks)
    return classify_move_rules(landmarks, w, h)

# ─── Smoothing Buffer ──────────────────────────────────────────────────────────
BUFFER_SIZE = 8
move_buffer = deque(maxlen=BUFFER_SIZE)

def smooth_move(move):
    move_buffer.append(move)
    return max(set(move_buffer), key=move_buffer.count)

# ─── Hackarate Color Palette ───────────────────────────────────────────────────
HACKARATE_RED   = (30,  30,  220)
HACKARATE_DARK  = (20,  20,  20)
HACKARATE_WHITE = (240, 240, 240)
HACKARATE_GRAY  = (150, 150, 150)

MOVE_COLORS = {
    "Mae Geri":    (0,   200, 255),
    "Yoko Geri":   (0,   165, 255),
    "Gyaku Zuki":  (30,  30,  220),
    "Age Uke":     (0,   200, 255),
    "Gedan Barai": (0,   220, 120),
    "Shuto Uke":   (180, 0,   255),
    "Zenkutsu":    (0,   140, 255),
    "Yoi":         (160, 160, 160),
    "Uncertain":   (80,  80,  80),
}

def get_move_color(move_name):
    for key, color in MOVE_COLORS.items():
        if key in move_name:
            return color
    return HACKARATE_WHITE

# ─── Hackarate HUD ─────────────────────────────────────────────────────────────
def draw_hackarate_hud(frame, move_name, detail, fps, move_count):
    h, w  = frame.shape[:2]
    color = get_move_color(move_name)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), HACKARATE_DARK, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.rectangle(frame, (0, 0), (6, 100), HACKARATE_RED, -1)
    cv2.putText(frame, "HACK",  (18, 42), cv2.FONT_HERSHEY_DUPLEX, 1.3, HACKARATE_WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, "ARATE", (18, 78), cv2.FONT_HERSHEY_DUPLEX, 1.0, HACKARATE_RED,   2, cv2.LINE_AA)
    cv2.line(frame, (165, 10), (165, 90), (60, 60, 60), 1)

    # Mode badge — ML or RULES
    mode_label = "ML MODEL" if ML_MODEL else "RULE-BASED"
    mode_color = (0, 220, 120) if ML_MODEL else (0, 140, 255)
    cv2.putText(frame, mode_label, (w - 160, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_color, 1, cv2.LINE_AA)

    cv2.putText(frame, move_name, (180, 48),
                cv2.FONT_HERSHEY_DUPLEX, 1.05, color, 2, cv2.LINE_AA)
    if detail:
        cv2.putText(frame, detail, (182, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, HACKARATE_GRAY, 1, cv2.LINE_AA)

    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 40), (w, h), HACKARATE_DARK, -1)
    cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.0f}",              (14, h - 13),          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100),  1, cv2.LINE_AA)
    cv2.putText(frame, f"MOVES DETECTED: {move_count}", (w // 2 - 100, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.6, HACKARATE_GRAY, 1, cv2.LINE_AA)
    cv2.putText(frame, "Q = QUIT",                      (w - 110, h - 13),    cv2.FONT_HERSHEY_SIMPLEX, 0.6, HACKARATE_GRAY,  1, cv2.LINE_AA)

    if "Yoi" not in move_name and "No person" not in move_name and "Uncertain" not in move_name:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 3)

    return frame

# ─── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("""
  ██╗  ██╗ █████╗  ██████╗██╗  ██╗ █████╗ ██████╗  █████╗ ████████╗███████╗
  ██║  ██║██╔══██╗██╔════╝██║ ██╔╝██╔══██╗██╔══██╗██╔══██╗╚══██╔══╝██╔════╝
  ███████║███████║██║     █████╔╝ ███████║██████╔╝███████║   ██║   █████╗
  ██╔══██║██╔══██║██║     ██╔═██╗ ██╔══██║██╔══██╗██╔══██║   ██║   ██╔══╝
  ██║  ██║██║  ██║╚██████╗██║  ██╗██║  ██║██║  ██║██║  ██║   ██║   ███████╗
  ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝   ╚══════╝
    """)
    print("  🥋 Karate Move Detection System — Starting camera...\n")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time  = time.time()
    move_count = 0
    last_move  = ""

    with mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        model_complexity=1
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True

            now       = time.time()
            fps       = 1 / (now - prev_time + 1e-6)
            prev_time = now

            if results.pose_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
                )
                raw_move, detail = classify_move(results.pose_landmarks.landmark, w, h)
                move = smooth_move(raw_move)

                if move != last_move and "Yoi" not in move and "Uncertain" not in move:
                    move_count += 1
                    print(f"  [{move_count:03d}] {move}")
                last_move = move
            else:
                move   = "No person detected 👤"
                detail = ""

            frame = draw_hackarate_hud(frame, move, detail, fps, move_count)
            cv2.imshow("HACKARATE — Karate Move Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n  🥋 Session ended. Total moves detected: {move_count}")

if __name__ == "__main__":
    main()