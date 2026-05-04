"""
HACKARATE — Assessment Server v3
─────────────────────────────────
Changes:
  • NO skeleton/tracking lines drawn on the video stream
  • Full-body gate: ALL 13 key landmarks must be visible (>0.55)
    for 4 consecutive frames before countdown begins
  • Countdown drawn BIG on frame (3 → 2 → 1) with colour coding
  • Accuracy: compare every captured frame against EVERY training
    vector (best-match per frame), then top-80% mean — far more
    precise than mean-only cosine
  • Results auto-saved to  results_user_saved.json  after each run
  • /api/result now returns full history + comparison vs last attempt
  • /api/history?move=X  to query past sessions

Endpoints:
  GET  /video_feed
  GET  /api/status
  POST /api/start?move=Mae_Geri
  GET  /api/result
  GET  /api/history?move=Mae_Geri
  POST /api/reset
"""

from flask import Flask, Response, jsonify, request
from flask_cors import CORS
import cv2
import mediapipe as mp
import numpy as np
import pickle, os, time, threading, json
import pandas as pd
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

# ── MediaPipe (no drawing utils needed) ───────────────────────────────────────
mp_pose = mp.solutions.pose

# ── Landmarks that must ALL be visible before we start ────────────────────────
# nose(0), shoulders(11,12), elbows(13,14), wrists(15,16),
# hips(23,24), knees(25,26), ankles(27,28)
REQUIRED_LM        = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
VIS_THRESHOLD      = 0.52   # per-landmark minimum visibility
BODY_STREAK_NEEDED = 4      # consecutive frames before countdown fires

# ── Load model + CSV ──────────────────────────────────────────────────────────
ML_MODEL  = None
ML_LABELS = None
MOVE_DATA = {}   # move_key → np.array shape (N, 132)

if os.path.exists("hackarate_model.pkl") and os.path.exists("hackarate_labels.pkl"):
    with open("hackarate_model.pkl","rb") as f: ML_MODEL  = pickle.load(f)
    with open("hackarate_labels.pkl","rb") as f: ML_LABELS = pickle.load(f)
    print("✅ ML model loaded")

if os.path.exists("hackarate_data.csv"):
    df = pd.read_csv("hackarate_data.csv")
    for lbl in df['label'].unique():
        MOVE_DATA[lbl] = df[df['label']==lbl].drop('label',axis=1).values.astype(np.float32)
    print(f"✅ Training data: {list(MOVE_DATA.keys())}")

# ── History file ──────────────────────────────────────────────────────────────
HISTORY_FILE = "results_user_saved.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return {}

def save_to_history(move, accuracy, breakdown, grade_val):
    h = load_history()
    if move not in h:
        h[move] = []
    h[move].append({
        "timestamp": datetime.now().isoformat(),
        "accuracy":  accuracy,
        "breakdown": breakdown,
        "grade":     grade_val,
    })
    with open(HISTORY_FILE,"w") as f:
        json.dump(h, f, indent=2)

# ── Accuracy engine ───────────────────────────────────────────────────────────
def compute_accuracy(target_move, captured_vectors):
    """
    For every captured frame, find its best-matching reference vector
    (max cosine similarity across ALL training samples).
    Take the top 80% of those best scores → mean → × 100.
    Much more robust than comparing to the mean reference.
    """
    if target_move not in MOVE_DATA or not captured_vectors:
        return 0.0, {}

    ref  = MOVE_DATA[target_move]                         # (R, 132)
    cap  = np.array(captured_vectors, dtype=np.float32)   # (C, 132)

    # Full-body score
    sim       = cosine_similarity(cap, ref)               # (C, R)
    best      = sim.max(axis=1)                           # best ref per frame
    k         = max(1, int(len(best) * 0.8))
    top_scores= np.sort(best)[::-1][:k]
    overall   = float(np.clip(np.mean(top_scores) * 100, 0, 100))

    # Body-part breakdown  (landmark indices × 4 because x,y,z,vis interleaved)
    PARTS = {
        "Arms":  list(range(11*4, 17*4)),   # shoulders → wrists
        "Legs":  list(range(23*4, 29*4)),   # hips → ankles
        "Torso": list(range(11*4, 25*4)),   # shoulders → hips
    }
    breakdown = {}
    for part, idx in PARTS.items():
        c_p  = cap[:, idx];  r_p = ref[:, idx]
        sm_p = cosine_similarity(c_p, r_p)
        b_p  = sm_p.max(axis=1)
        kp   = max(1, int(len(b_p)*0.8))
        breakdown[part] = float(np.clip(np.mean(np.sort(b_p)[::-1][:kp])*100, 0, 100))

    return round(overall,1), {k: round(v,1) for k,v in breakdown.items()}

# ── Shared state ──────────────────────────────────────────────────────────────
lock  = threading.Lock()
state = {
    "phase":           "idle",   # idle|preview|countdown|capturing|done
    "countdown":       0,
    "target_move":     None,
    "frames_needed":   80,
    "frames_captured": 0,
    "captured_vectors":[],
    "accuracy":        None,
    "breakdown":       {},
    "message":         "Select a move to begin.",
    "frame":           None,
    "body_visible":    False,
    "body_streak":     0,
}

# ── Full-body check ────────────────────────────────────────────────────────────
def all_body_visible(pose_landmarks):
    if pose_landmarks is None:
        return False
    lm = pose_landmarks.landmark
    for idx in REQUIRED_LM:
        if lm[idx].visibility < VIS_THRESHOLD:
            return False
    return True

# ── Countdown thread ──────────────────────────────────────────────────────────
def countdown_thread():
    with lock:
        state["message"] = "Stand back — show your WHOLE body in frame"

    # Wait until full body is detected for BODY_STREAK_NEEDED frames
    while True:
        with lock:
            ready = (state["body_streak"] >= BODY_STREAK_NEEDED)
            phase = state["phase"]
        if ready or phase == "idle":
            break
        time.sleep(0.08)

    with lock:
        if state["phase"] == "idle":
            return
        state["message"] = "✓ Body detected! Get ready..."

    time.sleep(0.5)   # brief pause so user sees the "detected" message

    # Countdown 3 → 2 → 1
    for i in [3, 2, 1]:
        with lock:
            if state["phase"] == "idle":
                return
            state["phase"]     = "countdown"
            state["countdown"] = i
            state["message"]   = str(i)
        time.sleep(1.0)

    with lock:
        if state["phase"] == "idle":
            return
        state["phase"]            = "capturing"
        state["countdown"]        = 0
        state["message"]          = "GO! Show your move!"
        state["frames_captured"]  = 0
        state["captured_vectors"] = []

# ── Landmark → vector ─────────────────────────────────────────────────────────
def lm_to_vec(pose_landmarks):
    row = []
    for lm in pose_landmarks.landmark:
        row.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(row, dtype=np.float32)

# ── HUD drawing (NO skeleton) ─────────────────────────────────────────────────
def draw_hud(frame, w, h):
    with lock:
        phase    = state["phase"]
        msg      = state["message"]
        cntdown  = state["countdown"]
        captured = state["frames_captured"]
        needed   = state["frames_needed"]
        accuracy = state["accuracy"]
        bvis     = state["body_visible"]

    font_d = cv2.FONT_HERSHEY_DUPLEX
    font_s = cv2.FONT_HERSHEY_SIMPLEX

    # ── PREVIEW: border + centred instruction ─────────────────────────────────
    if phase == "preview":
        bcolor = (0,210,70) if bvis else (40,40,220)
        cv2.rectangle(frame, (4,4), (w-4,h-4), bcolor, 4)

        # White silhouette hint guides  (just corner brackets)
        blen = 40
        for x0,y0,dx,dy in [(w//2-70,h//5,1,1),(w//2+70,h//5,-1,1),
                             (w//2-70,h-h//5,1,-1),(w//2+70,h-h//5,-1,-1)]:
            cv2.line(frame,(x0,y0),(x0+dx*blen,y0),bcolor,2)
            cv2.line(frame,(x0,y0),(x0,y0+dy*blen),bcolor,2)

        # Message
        label   = msg if bvis else "Show FULL body in frame"
        (tw,th),_= cv2.getTextSize(label, font_s, 0.7, 2)
        cx = (w-tw)//2;  cy = h//2+10
        ov = frame.copy()
        cv2.rectangle(ov,(cx-12,cy-th-8),(cx+tw+12,cy+10),(4,6,20),-1)
        cv2.addWeighted(ov,0.72,frame,0.28,0,frame)
        cv2.putText(frame,label,(cx,cy),font_s,0.7,bcolor,2,cv2.LINE_AA)

    # ── COUNTDOWN: giant number with glow ─────────────────────────────────────
    elif phase == "countdown" and cntdown > 0:
        cols  = {3:(0,180,255), 2:(30,80,255), 1:(0,230,130)}
        col   = cols.get(cntdown,(0,180,255))
        fsize = 9;  fthick = 14
        txt   = str(cntdown)
        (tw,th2),_ = cv2.getTextSize(txt, font_d, fsize, fthick)
        cx = (w-tw)//2;  cy = (h+th2)//2

        # Semi-transparent dark backdrop
        ov = frame.copy()
        pad = 40
        cv2.rectangle(ov,(cx-pad,cy-th2-pad),(cx+tw+pad,cy+pad),(4,6,20),-1)
        cv2.addWeighted(ov,0.55,frame,0.45,0,frame)

        # "GET READY" subtitle
        sub = "GET READY — استعد"
        (sw,_),_ = cv2.getTextSize(sub,font_s,0.85,2)
        cv2.putText(frame,sub,((w-sw)//2, cy-th2-18),font_s,0.85,(180,180,200),2,cv2.LINE_AA)

        # Shadow + main number
        cv2.putText(frame,txt,(cx+6,cy+6),font_d,fsize,(0,0,0),fthick+4,cv2.LINE_AA)
        cv2.putText(frame,txt,(cx,cy),    font_d,fsize,col,    fthick,   cv2.LINE_AA)

    # ── CAPTURING: progress bar ────────────────────────────────────────────────
    elif phase == "capturing":
        prog = int((captured/max(needed,1))*w)
        cv2.rectangle(frame,(0,h-16),(w,h),(20,20,30),-1)
        cv2.rectangle(frame,(0,h-16),(prog,h),(30,90,220),-1)
        pct = f"{int(captured/max(needed,1)*100)}%"
        (pw,_),_ = cv2.getTextSize(pct,font_s,0.5,1)
        cv2.putText(frame,pct,((w-pw)//2,h-3),font_s,0.5,(180,210,255),1,cv2.LINE_AA)

    # ── DONE: accuracy result box ──────────────────────────────────────────────
    elif phase == "done" and accuracy is not None:
        col = (0,210,80) if accuracy>=75 else (0,160,255) if accuracy>=50 else (30,30,200)
        bw  = min(320, w-40);  bh = 105
        bx  = (w-bw)//2;       by = (h-bh)//2

        ov = frame.copy()
        cv2.rectangle(ov,(bx,by),(bx+bw,by+bh),(6,8,20),-1)
        cv2.addWeighted(ov,0.88,frame,0.12,0,frame)
        cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),col,3)

        # "ACCURACY" label
        lbl = "ACCURACY"
        (lw,_),_ = cv2.getTextSize(lbl,font_d,0.7,1)
        cv2.putText(frame,lbl,(bx+(bw-lw)//2, by+28),font_d,0.7,(160,180,210),1,cv2.LINE_AA)

        # Auto-scale the percentage text to fit inside box
        acc_txt = f"{accuracy}%"
        for fs in [3.2, 2.6, 2.1, 1.7, 1.3, 1.0]:
            (aw,ah),_ = cv2.getTextSize(acc_txt,font_d,fs,5)
            if aw <= bw-24: break
        ax = bx+(bw-aw)//2
        cv2.putText(frame,acc_txt,(ax+3,by+bh-10+3),font_d,fs,(0,0,0),    7,cv2.LINE_AA)
        cv2.putText(frame,acc_txt,(ax,  by+bh-10),   font_d,fs,col,       5,cv2.LINE_AA)

    return frame

# ── Video loop ─────────────────────────────────────────────────────────────────
def video_loop():
    cap = None
    while True:
        with lock:
            run = state["phase"] != "idle"

        if not run:
            if cap:
                cap.release(); cap = None
                with lock:
                    state["frame"]=None; state["body_visible"]=False; state["body_streak"]=0
            time.sleep(0.18)
            continue

        if cap is None:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        with mp_pose.Pose(min_detection_confidence=0.55,
                          min_tracking_confidence=0.55,
                          model_complexity=1) as pose:
            while True:
                with lock:
                    cur_phase = state["phase"]
                if cur_phase == "idle":
                    break

                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05); continue

                frame = cv2.flip(frame, 1)
                h, w  = frame.shape[:2]
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res   = pose.process(rgb)
                rgb.flags.writeable = True

                with lock:
                    cur_phase = state["phase"]
                    cur_move  = state["target_move"]
                    needed    = state["frames_needed"]

                # ── Body visibility tracking ───────────────────────────────
                full = all_body_visible(res.pose_landmarks)
                with lock:
                    state["body_visible"] = full
                    state["body_streak"]  = (state["body_streak"]+1) if full else 0

                # ── Capture frames (NO drawing of skeleton) ────────────────
                if res.pose_landmarks and cur_phase == "capturing":
                    vec = lm_to_vec(res.pose_landmarks)
                    with lock:
                        state["captured_vectors"].append(vec)
                        state["frames_captured"] += 1
                        state["message"] = f"Recording... {state['frames_captured']}/{needed}"

                        if state["frames_captured"] >= needed:
                            acc, bd = compute_accuracy(cur_move, state["captured_vectors"])
                            g = grade(acc)
                            state["accuracy"]  = acc
                            state["breakdown"] = bd
                            state["phase"]     = "done"
                            state["message"]   = "Done!"
                            _m,_a,_b,_g = cur_move, acc, dict(bd), g
                            threading.Thread(target=save_to_history,
                                             args=(_m,_a,_b,_g), daemon=True).start()

                # ── Draw HUD only (no skeleton) ────────────────────────────
                frame = draw_hud(frame, w, h)

                _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                with lock:
                    state["frame"] = buf.tobytes()

# ── MJPEG stream ──────────────────────────────────────────────────────────────
def gen_frames():
    while True:
        with lock:
            fb = state["frame"]
        if fb:
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + fb + b'\r\n'
        time.sleep(0.033)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def api_status():
    with lock:
        return jsonify({
            "phase":           state["phase"],
            "countdown":       state["countdown"],
            "target_move":     state["target_move"],
            "frames_captured": state["frames_captured"],
            "frames_needed":   state["frames_needed"],
            "message":         state["message"],
            "accuracy":        state["accuracy"],
            "breakdown":       state["breakdown"],
            "body_visible":    state["body_visible"],
            "body_streak":     state["body_streak"],
            "available_moves": list(MOVE_DATA.keys()),
        })

@app.route('/api/start', methods=['POST'])
def api_start():
    move = request.args.get('move') or (request.get_json(silent=True) or {}).get('move')
    if not move:
        return jsonify({"error":"move required"}), 400
    if move not in MOVE_DATA:
        return jsonify({"error":f"'{move}' not in training data",
                        "available":list(MOVE_DATA.keys())}), 400
    with lock:
        state.update({
            "phase":"preview", "target_move":move,
            "accuracy":None, "breakdown":{},
            "captured_vectors":[], "frames_captured":0,
            "body_visible":False, "body_streak":0,
            "message":"Stand back — show your WHOLE body in frame",
        })
    threading.Thread(target=countdown_thread, daemon=True).start()
    return jsonify({"status":"started","move":move})

@app.route('/api/result')
def api_result():
    with lock:
        if state["phase"] != "done":
            return jsonify({"ready":False,"phase":state["phase"]})
        acc  = state["accuracy"]
        move = state["target_move"]
        bd   = dict(state["breakdown"])

    g    = grade(acc)
    hist = load_history().get(move, [])

    comparison = None
    if len(hist) >= 2:
        prev = hist[-2]
        comparison = {
            "prev_accuracy": prev["accuracy"],
            "delta":         round(acc - prev["accuracy"], 1),
            "prev_grade":    prev["grade"],
            "prev_date":     prev["timestamp"][:10],
        }

    return jsonify({
        "ready":True, "move":move, "accuracy":acc,
        "breakdown":bd, "grade":g, "message":feedback(acc),
        "history":  hist[-5:],
        "comparison": comparison,
    })

@app.route('/api/history')
def api_history():
    move = request.args.get('move')
    h = load_history()
    return jsonify({"move":move,"sessions":h.get(move,[])} if move else h)

@app.route('/api/reset', methods=['POST'])
def api_reset():
    with lock:
        state.update({
            "phase":"idle","target_move":None,
            "accuracy":None,"breakdown":{},
            "captured_vectors":[],"frames_captured":0,
            "message":"Select a move to begin.",
            "body_visible":False,"body_streak":0,
        })
    return jsonify({"status":"reset"})

def grade(acc):
    if acc is None: return "—"
    if acc >= 90: return "S"
    if acc >= 75: return "A"
    if acc >= 60: return "B"
    if acc >= 45: return "C"
    return "D"

def feedback(acc):
    if acc is None: return ""
    if acc >= 90: return "Flawless! Outstanding technique!"
    if acc >= 75: return "Great job! Minor adjustments needed."
    if acc >= 60: return "Good effort. Keep practising your form."
    if acc >= 45: return "Needs work. Focus on stance and position."
    return "Keep practising! Watch the reference and try again."

if __name__ == "__main__":
    print("\n  🥋 HACKARATE Assessment Server v3\n")
    print("  http://localhost:5000/video_feed")
    print("  http://localhost:5000/api/status")
    print("  POST /api/start?move=Mae_Geri")
    print("  GET  /api/result")
    print("  GET  /api/history?move=Mae_Geri")
    print("  POST /api/reset")
    print("  Saves → results_user_saved.json\n")
    threading.Thread(target=video_loop, daemon=True).start()
    app.run(host='0.0.0.0', port=5000, threaded=True)
