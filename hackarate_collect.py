import cv2
import mediapipe as mp
import csv
import os
import time
import numpy as np

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

SAMPLES_PER_MOVE = 200
CSV_FILE = "hackarate_data.csv"

# ─── Landmark names ────────────────────────────────────────────────────────────
LANDMARK_NAMES = [
    "Nose", "L.Eye(in)", "L.Eye", "L.Eye(out)", "R.Eye(in)", "R.Eye", "R.Eye(out)",
    "L.Ear", "R.Ear", "Mouth.L", "Mouth.R",
    "L.Shoulder", "R.Shoulder", "L.Elbow", "R.Elbow",
    "L.Wrist", "R.Wrist", "L.Pinky", "R.Pinky", "L.Index", "R.Index",
    "L.Thumb", "R.Thumb", "L.Hip", "R.Hip",
    "L.Knee", "R.Knee", "L.Ankle", "R.Ankle",
    "L.Heel", "R.Heel", "L.Foot", "R.Foot"
]

KEY_LANDMARKS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

LANDMARK_COLORS = [
    (0, 255, 255), (255, 200, 0), (255, 200, 0), (255, 200, 0),
    (0, 200, 255), (0, 200, 255), (0, 200, 255), (200, 100, 255),
    (200, 100, 255), (180, 180, 180), (180, 180, 180),
    (0, 255, 100), (0, 100, 255), (0, 255, 100), (0, 100, 255),
    (0, 255, 100), (0, 100, 255), (0, 200, 80), (0, 80, 200),
    (0, 200, 80), (0, 80, 200), (0, 200, 80), (0, 80, 200),
    (255, 100, 0), (255, 50, 100), (255, 180, 0), (255, 100, 50),
    (255, 220, 0), (255, 150, 50), (200, 200, 0), (200, 150, 0),
    (180, 255, 0), (180, 200, 0),
]

# ─── Helpers ───────────────────────────────────────────────────────────────────
def get_landmarks_flat(landmarks):
    row = []
    for lm in landmarks:
        row.extend([lm.x, lm.y, lm.z, lm.visibility])
    return row

def init_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ['label']
            for i in range(33):
                header += [f'x{i}', f'y{i}', f'z{i}', f'v{i}']
            writer.writerow(header)

def normalize_move_name(name):
    """Turn any user input into a clean label like My_Custom_Kick"""
    return name.strip().replace(" ", "_").replace("-", "_")

def get_existing_moves():
    if not os.path.exists(CSV_FILE):
        return []
    import pandas as pd
    try:
        df = pd.read_csv(CSV_FILE)
        return sorted(df['label'].unique().tolist())
    except Exception:
        return []

# ─── Drawing ───────────────────────────────────────────────────────────────────
def draw_landmarks_with_coords(frame, landmarks):
    h, w = frame.shape[:2]
    for idx, lm in enumerate(landmarks):
        cx = int(lm.x * w)
        cy = int(lm.y * h)
        color    = LANDMARK_COLORS[idx] if idx < len(LANDMARK_COLORS) else (255, 255, 255)
        dot_size = 8 if idx in KEY_LANDMARKS else 4
        cv2.circle(frame, (cx, cy), dot_size, color, -1)
        cv2.circle(frame, (cx, cy), dot_size + 2, (0, 0, 0), 1)

        if idx in KEY_LANDMARKS:
            name  = LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else f"#{idx}"
            coord = f"({lm.x:.2f},{lm.y:.2f})"
            lx = cx + 10
            ly = cy - 6
            if lx + 120 > w: lx = cx - 125
            if ly < 20:      ly = cy + 20
            (tw, _), _ = cv2.getTextSize(coord, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(frame, (lx - 2, ly - 13), (lx + max(tw, 70) + 4, ly + 4), (10, 10, 10), -1)
            cv2.putText(frame, name,  (lx, ly - 2),  cv2.FONT_HERSHEY_SIMPLEX, 0.42, color,         1, cv2.LINE_AA)
            cv2.putText(frame, coord, (lx, ly + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220),1, cv2.LINE_AA)
    return frame

def draw_coord_panel(frame, landmarks):
    h, w    = frame.shape[:2]
    panel_w = 210
    panel   = np.zeros((h, panel_w, 3), dtype=np.uint8)
    panel[:] = (15, 15, 15)
    cv2.putText(panel, "LANDMARKS", (10, 22), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.line(panel, (0, 28), (panel_w, 28), (50, 50, 50), 1)
    y = 48
    for idx in KEY_LANDMARKS:
        lm    = landmarks[idx]
        name  = LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else f"#{idx}"
        color = LANDMARK_COLORS[idx] if idx < len(LANDMARK_COLORS) else (255, 255, 255)
        cv2.putText(panel, name,           (8,  y),      cv2.FONT_HERSHEY_SIMPLEX, 0.42, color,         1, cv2.LINE_AA)
        cv2.putText(panel, f"x:{lm.x:.3f}",(8,  y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (200, 200, 200),1, cv2.LINE_AA)
        cv2.putText(panel, f"y:{lm.y:.3f}",(75, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (200, 200, 200),1, cv2.LINE_AA)
        cv2.putText(panel, f"z:{lm.z:.3f}",(8,  y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (150, 150, 150),1, cv2.LINE_AA)
        cv2.line(panel, (0, y + 30), (panel_w, y + 30), (35, 35, 35), 1)
        y += 44
        if y > h - 20: break
    return np.hstack([frame, panel])

# ─── Core collector ────────────────────────────────────────────────────────────
def collect_move(move_label, source):
    """Collect SAMPLES_PER_MOVE frames for one move from camera (int) or video (str)."""
    is_camera = isinstance(source, int)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"  ❌ Could not open: {source}")
        return False

    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print(f"\n  ⏳ GET READY FOR: {move_label}  —  starting in 3 seconds...")
        time.sleep(3)

    print(f"  ▶  Recording [{move_label}] — {SAMPLES_PER_MOVE} frames needed\n")
    count   = 0
    success = False

    with mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6) as pose:
        while True:
            ret, frame = cap.read()

            if not ret:
                if not is_camera and count < SAMPLES_PER_MOVE:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            if count >= SAMPLES_PER_MOVE:
                success = True
                break

            frame = cv2.flip(frame, 1) if is_camera else frame
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True

            if results.pose_landmarks:
                mp_draw.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
                )
                frame = draw_landmarks_with_coords(frame, results.pose_landmarks.landmark)
                row   = [move_label] + get_landmarks_flat(results.pose_landmarks.landmark)
                with open(CSV_FILE, 'a', newline='') as f:
                    csv.writer(f).writerow(row)
                count += 1

            # ── HUD ────────────────────────────────────────────────────────────
            fw = frame.shape[1]
            cv2.rectangle(frame, (0, 0), (fw, 65), (15, 15, 15), -1)
            cv2.rectangle(frame, (0, 0), (5, 65), (30, 30, 220), -1)
            cv2.putText(frame, "HACK",  (14, 28), cv2.FONT_HERSHEY_DUPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(frame, "ARATE", (14, 55), cv2.FONT_HERSHEY_DUPLEX, 0.7, (30, 30, 220),   2, cv2.LINE_AA)
            src_tag = "CAMERA" if is_camera else "VIDEO"
            cv2.putText(frame, src_tag,                          (130, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1, cv2.LINE_AA)
            cv2.putText(frame, move_label.replace("_", " "),     (130, 50), cv2.FONT_HERSHEY_DUPLEX,  0.65, (0, 200, 255),   1, cv2.LINE_AA)
            cv2.rectangle(frame, (0, 65), (fw, 72), (40, 40, 40), -1)
            cv2.rectangle(frame, (0, 65), (int((count / SAMPLES_PER_MOVE) * fw), 72), (30, 30, 220), -1)
            cv2.putText(frame, f"{count}/{SAMPLES_PER_MOVE}", (fw - 115, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

            if results.pose_landmarks:
                frame = draw_coord_panel(frame, results.pose_landmarks.landmark)

            cv2.imshow("HACKARATE — Data Collector", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return False

    cap.release()
    cv2.destroyAllWindows()

    if success or count >= SAMPLES_PER_MOVE:
        print(f"  ✅ [{move_label}] — {count} frames saved to {CSV_FILE}")
        return True
    else:
        print(f"  ⚠️  Only got {count}/{SAMPLES_PER_MOVE} frames for [{move_label}]")
        return count > 0

# ─── Session loop ──────────────────────────────────────────────────────────────
def run_session():
    """One full training round: pick method → name move → collect → ask if done."""
    init_csv()

    while True:
        print("\n  ╔══════════════════════════════════════════╗")
        print("  ║       HACKARATE — ADD TRAINING DATA      ║")
        print("  ╠══════════════════════════════════════════╣")

        # Show already trained moves
        existing = get_existing_moves()
        if existing:
            print("  ║  Moves already in dataset:               ║")
            for m in existing:
                count_label = m.replace("_", " ")
                print(f"  ║    • {count_label:<38}║")
            print("  ╠══════════════════════════════════════════╣")

        print("  ║  Choose training method:                 ║")
        print("  ║    [1]  📷  Webcam (perform live)         ║")
        print("  ║    [2]  🎬  Video file                    ║")
        print("  ╚══════════════════════════════════════════╝\n")

        method = input("  Enter 1 or 2: ").strip()
        if method not in ("1", "2"):
            print("  ❌ Invalid. Enter 1 or 2.")
            continue

        # ── Get move name ──────────────────────────────────────────────────────
        print("\n  Type the name of the move you want to train.")
        print("  Examples: Mae_Geri  |  My_Custom_Kick  |  Mawashi_Geri\n")
        raw_name   = input("  Move name: ")
        move_label = normalize_move_name(raw_name)

        if not move_label:
            print("  ❌ Move name cannot be empty.")
            continue

        print(f"\n  ✅ Move label set to: [{move_label}]")

        # ── Get source ─────────────────────────────────────────────────────────
        if method == "1":
            source = 0
        else:
            video_path = input(f"\n  Paste full path to video for [{move_label}]:\n  > ").strip().strip('"')
            if not os.path.exists(video_path):
                print(f"  ❌ File not found: {video_path}")
                continue
            source = video_path

        # ── Collect ────────────────────────────────────────────────────────────
        collect_move(move_label, source)

        # ── Ask if done ────────────────────────────────────────────────────────
        print("\n  ┌─────────────────────────────────────────┐")
        print("  │  Are you done adding moves?              │")
        print("  │    [Y]  Yes — go to training             │")
        print("  │    [N]  No  — add another move           │")
        print("  └─────────────────────────────────────────┘")
        done = input("\n  Y or N: ").strip().upper()

        if done == "Y":
            break
        elif done == "N":
            print("\n  ➕ Let's add another move...\n")
            continue
        else:
            print("  ❌ Invalid input — treating as N, continuing.\n")
            continue

# ─── Entry point ───────────────────────────────────────────────────────────────
def main():
    print("""
  ██╗  ██╗ █████╗  ██████╗██╗  ██╗ █████╗ ██████╗  █████╗ ████████╗███████╗
  ██║  ██║██╔══██╗██╔════╝██║ ██╔╝██╔══██╗██╔══██╗██╔══██╗╚══██╔══╝██╔════╝
  ███████║███████║██║     █████╔╝ ███████║██████╔╝███████║   ██║   █████╗
  ██╔══██║██╔══██║██║     ██╔═██╗ ██╔══██║██╔══██╗██╔══██║   ██║   ██╔══╝
  ██║  ██║██║  ██║╚██████╗██║  ██╗██║  ██║██║  ██║██║  ██║   ██║   ███████╗
  ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝   ╚══════╝
    """)
    print("  🥋 HACKARATE — Interactive Training Data Collector\n")

    run_session()

    print("\n  ════════════════════════════════════════════")
    print("  🥋 Training data collection complete!")
    print(f"     Data saved to: {CSV_FILE}")
    print("     Next step → python hackarate_train.py")
    print("  ════════════════════════════════════════════\n")

if __name__ == "__main__":
    main()

### The exact flow when you run it
#1. Shows existing moves already in dataset (if any)
#2. Choose method:  [1] Camera   [2] Video
#3. Type move name: Mae_Geri  (or anything you want)
#4. If video: paste the file path
#5. Recording starts — body points + coordinates shown live
#6. After collection finishes:
      #"Are you done? Y / N"
      #→ N  loops back to step 1
     # → Y  exits and tells you to run hackarate_train.py