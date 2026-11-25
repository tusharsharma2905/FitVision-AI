import json
import time
from datetime import datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import uvicorn
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from utils import get_webcam, draw_skeleton
from exercises import create_exercise, EXERCISE_CLASSES
from ml.predictor import ExercisePredictor
from database.db import get_or_create_user, log_workout_session, get_analytics_summary, get_ai_coaching_insights

MODEL_PATH = "pose_landmarker_lite.task"

# Global state for the web streaming worker
class GlobalWorkoutState:
    def __init__(self):
        self.camera_idx = 0
        self.cap = None
        self.exercise = create_exercise("squats")
        self.ml_predictor = ExercisePredictor()
        self.landmarker = None
        self.is_running = False
        self.last_ts_ms = 0
        self.session_start = datetime.now()
        self.session_scores = []
        self.auto_ai_mode = False
        self.current_feedback = None

    def init_engine(self):
        if self.landmarker is None:
            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
            self.landmarker = vision.PoseLandmarker.create_from_options(options)

        if self.cap is None or not self.cap.isOpened():
            self.cap, active_idx = get_webcam(preferred_indices=(self.camera_idx, 0, 1), target_width=540)
            self.camera_idx = active_idx
            self.is_running = True
            self.session_start = datetime.now()

state = GlobalWorkoutState()


def generate_mjpeg_stream():
    """Generator yielding high-speed MJPEG video frames directly to the browser."""
    state.init_engine()

    while state.is_running:
        if state.cap is None:
            time.sleep(0.02)
            continue

        ret, frame = state.cap.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        now_ms = int(time.time() * 1000)
        if now_ms <= state.last_ts_ms:
            now_ms = state.last_ts_ms + 1
        state.last_ts_ms = now_ms

        try:
            res = state.landmarker.detect_for_video(mp_image, now_ms)
        except Exception:
            res = None

        if res and res.pose_landmarks and len(res.pose_landmarks) > 0:
            lms = res.pose_landmarks[0]
            fb = state.exercise.process(lms, w, h)
            state.current_feedback = fb
            draw_skeleton(frame, lms, w, h, color=fb.skeleton_color)

            if fb.last_rep_score:
                state.session_scores.append(fb.last_rep_score)

        # High-efficiency JPEG compression
        _, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        frame_bytes = jpeg.tobytes()

        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


async def video_feed(request):
    return StreamingResponse(
        generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


async def api_stats(request):
    fb = state.current_feedback
    if fb:
        return JSONResponse({
            "exercise": fb.exercise_name,
            "reps": fb.counter,
            "stage": fb.stage.upper(),
            "live_score": fb.live_form_score,
            "last_score": fb.last_rep_score if fb.last_rep_score else "--",
            "metrics": [{"label": m[0], "val": m[1]} for m in fb.form_metrics],
            "angles": [{"label": a[0], "val": a[1]} for a in fb.angle_metrics],
            "tip": fb.feedback_message,
        })
    return JSONResponse({
        "exercise": state.exercise.name,
        "reps": state.exercise.counter,
        "stage": state.exercise.stage.upper(),
        "live_score": 100,
        "last_score": "--",
        "metrics": [],
        "angles": [],
        "tip": "Step into camera frame to start tracking",
    })


async def api_switch(request):
    ex_name = request.path_params["name"]
    state.exercise = create_exercise(ex_name)
    return JSONResponse({"status": "ok", "active_exercise": state.exercise.name})


async def api_reset(request):
    state.exercise.reset()
    state.session_scores.clear()
    return JSONResponse({"status": "ok", "reps": 0})


async def api_save_session(request):
    if state.exercise.counter > 0:
        avg_sc = round(sum(state.session_scores) / len(state.session_scores), 1) if state.session_scores else 100.0
        user_id = get_or_create_user("Athlete")
        log_workout_session(
            user_id,
            state.session_start,
            datetime.now(),
            [{
                "name": state.exercise.name,
                "reps": state.exercise.counter,
                "avg_form_score": avg_sc,
                "best_form_score": max(state.session_scores) if state.session_scores else 100.0,
                "primary_defect": "None",
            }],
        )
        return JSONResponse({"status": "saved", "reps": state.exercise.counter, "avg_score": avg_sc})
    return JSONResponse({"status": "skipped", "reason": "No reps completed"})


HTML_DASHBOARD = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>FitVision AI - Ultra Fast Web Coach</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body { background: #121214; color: #f0f0f2; display: flex; flex-direction: column; min-height: 100vh; }
        header { background: #18181b; padding: 16px 24px; border-bottom: 1px solid #27272a; display: flex; justify-content: space-between; align-items: center; }
        h1 { font-size: 1.4rem; color: #00e6cc; }
        .tabs { display: flex; gap: 8px; margin-top: 12px; }
        .tab-btn { background: #27272a; border: 1px solid #3f3f46; color: #d4d4d8; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 0.9rem; }
        .tab-btn.active { background: #00e6cc; color: #09090b; border-color: #00e6cc; }
        .main-content { display: grid; grid-template-columns: 1fr 380px; gap: 24px; padding: 24px; flex: 1; max-width: 1400px; margin: 0 auto; width: 100%; }
        .video-box { background: #09090b; border: 1px solid #27272a; border-radius: 12px; overflow: hidden; display: flex; align-items: center; justify-content: center; min-height: 480px; position: relative; }
        .video-box img { width: 100%; height: auto; display: block; object-fit: contain; }
        .stats-panel { background: #18181b; border: 1px solid #27272a; border-radius: 12px; padding: 20px; display: flex; flex-direction: column; gap: 16px; }
        .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
        .kpi-card { background: #27272a; padding: 14px; border-radius: 8px; border: 1px solid #3f3f46; text-align: center; }
        .kpi-title { font-size: 0.75rem; color: #a1a1aa; text-transform: uppercase; font-weight: 600; margin-bottom: 4px; }
        .kpi-val { font-size: 1.8rem; font-weight: 800; color: #00e6cc; }
        .metrics-card { background: #202024; padding: 14px; border-radius: 8px; border: 1px solid #333338; }
        .metric-row { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid #2a2a30; font-size: 0.9rem; }
        .metric-row:last-child { border-bottom: none; }
        .tip-box { background: rgba(0, 230, 204, 0.08); border-left: 4px solid #00e6cc; padding: 12px; border-radius: 4px; font-size: 0.88rem; color: #d4d4d8; }
        .btn-row { display: flex; gap: 10px; margin-top: auto; }
        .action-btn { flex: 1; padding: 10px; border-radius: 6px; border: none; font-weight: 700; cursor: pointer; }
        .btn-reset { background: #3f3f46; color: #fff; }
        .btn-save { background: #00e6cc; color: #09090b; }
    </style>
</head>
<body>
    <header>
        <div>
            <h1>🏋️ FitVision AI Web Coach</h1>
            <div class="tabs">
                <button class="tab-btn active" onclick="switchEx('squat', this)">Squats</button>
                <button class="tab-btn" onclick="switchEx('pushup', this)">Push-ups</button>
                <button class="tab-btn" onclick="switchEx('lunge', this)">Lunges</button>
                <button class="tab-btn" onclick="switchEx('bicep_curl', this)">Curls</button>
                <button class="tab-btn" onclick="switchEx('shoulder_press', this)">Press</button>
            </div>
        </div>
        <div style="font-size: 0.85rem; color: #a1a1aa;">Stream: <span style="color:#00e6cc; font-weight:bold;">MJPEG 60FPS</span></div>
    </header>
    <div class="main-content">
        <div class="video-box">
            <img src="/video_feed" alt="Live Camera Feed">
        </div>
        <div class="stats-panel">
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-title">Repetitions</div>
                    <div class="kpi-val" id="reps">0</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Movement Stage</div>
                    <div class="kpi-val" id="stage" style="color:#fff;">UP</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Form Score</div>
                    <div class="kpi-val" id="score">100%</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Last Rep</div>
                    <div class="kpi-val" id="last_score" style="color:#e4e4e7;">--</div>
                </div>
            </div>
            <div class="metrics-card">
                <div style="font-size:0.8rem; font-weight:bold; color:#a1a1aa; margin-bottom:8px;">BIOMECHANICAL EVALUATION</div>
                <div id="metrics-list">
                    <div class="metric-row"><span>Ready</span><span style="color:#00e6cc;">Tracking Active</span></div>
                </div>
            </div>
            <div class="tip-box" id="tip">Step into camera frame to start tracking</div>
            <div class="btn-row">
                <button class="action-btn btn-reset" onclick="resetReps()">Reset Reps</button>
                <button class="action-btn btn-save" onclick="saveSession()">Save Workout</button>
            </div>
        </div>
    </div>
    <script>
        function switchEx(name, btn) {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            fetch('/api/switch/' + name);
        }
        function resetReps() { fetch('/api/reset'); }
        function saveSession() {
            fetch('/api/save_session').then(r => r.json()).then(d => {
                alert(d.status === 'saved' ? 'Workout session successfully saved to SQLite!' : 'No reps recorded yet.');
            });
        }
        setInterval(async () => {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();
                document.getElementById('reps').innerText = data.reps;
                document.getElementById('stage').innerText = data.stage;
                document.getElementById('score').innerText = data.live_score + '%';
                document.getElementById('last_score').innerText = data.last_score !== '--' ? data.last_score + '%' : '--';
                document.getElementById('tip').innerText = '💡 ' + data.tip;
                if (data.metrics && data.metrics.length > 0) {
                    let html = '';
                    data.metrics.forEach(m => {
                        html += `<div class="metric-row"><span>${m.label}</span><span style="color:#00e6cc; font-weight:bold;">${m.val}</span></div>`;
                    });
                    document.getElementById('metrics-list').innerHTML = html;
                }
            } catch(e) {}
        }, 200);
    </script>
</body>
</html>
"""

async def home(request):
    return HTMLResponse(HTML_DASHBOARD)

routes = [
    Route("/", home),
    Route("/video_feed", video_feed),
    Route("/api/stats", api_stats),
    Route("/api/switch/{name}", api_switch),
    Route("/api/reset", api_reset),
    Route("/api/save_session", api_save_session),
]

app = Starlette(routes=routes)

if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("      FITVISION AI - ULTRA-FAST WEB COACH (60 FPS MJPEG)")
    print("=" * 65)
    print(" Running at: http://localhost:8000")
    print("=" * 65 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
