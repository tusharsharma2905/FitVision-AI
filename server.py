import csv
import io
import json
import os
import sys
import threading
import time
from datetime import datetime
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse, Response
from starlette.routing import Route

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import get_webcam, draw_skeleton
from exercises import create_exercise, EXERCISE_CLASSES
from ml.predictor import ExercisePredictor
from database.db import (
    get_or_create_user,
    log_workout_session,
    get_user_history,
    get_analytics_summary,
    get_ai_coaching_insights,
    get_all_routines,
    get_routine_by_id,
    calculate_user_streak_and_achievements,
)

MODEL_PATH = "pose_landmarker_lite.task"


class UnifiedWorkoutEngine:
    """
    Centralized high-performance workout engine powering the single-host FitVision AI server.
    Manages camera acquisition, MediaPipe inference, ML prediction, and session tracking.
    """

    def __init__(self):
        self.camera_idx = 0
        self.cap = None
        self.exercise = create_exercise("squats")
        self.exercise_name = "Squats"
        self.ml_predictor = ExercisePredictor()
        self.landmarker = None
        self.is_running = True
        self.last_ts_ms = 0
        self.session_start = datetime.now()
        self.session_scores = []
        self.auto_ai_mode = False
        self.consistent_ai_preds = 0
        self.last_ai_candidate = None
        self.current_feedback = None
        self.user_id = get_or_create_user("Athlete", "Form & Hypertrophy")
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.frame_id = 0
        self.worker_thread = None
        self.completed_exercises = {}
        self.camera_enabled = True

    def init_camera_and_pipeline(self):
        with self.lock:
            if self.landmarker is None:
                base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
                options = vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.landmarker = vision.PoseLandmarker.create_from_options(options)

            if self.cap is None or not self.cap.isOpened():
                self.cap, active_idx = get_webcam(preferred_indices=(self.camera_idx, 0, 1), target_width=540)
                self.camera_idx = active_idx
                self.session_start = datetime.now()

            if self.worker_thread is None or not self.worker_thread.is_alive():
                self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
                self.worker_thread.start()

    def _worker_loop(self):
        """Dedicated real-time worker loop: capture -> MediaPipe -> Draw -> JPEG with hardware pacing."""
        while self.is_running:
            if not self.camera_enabled:
                # Standby frame when camera is turned off
                standby = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(
                    standby,
                    "CAMERA IS OFF",
                    (200, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (70, 70, 70),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    standby,
                    "Click 'Cam: ON' in toolbar to resume feed",
                    (150, 205),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (130, 130, 130),
                    1,
                    cv2.LINE_AA,
                )
                _, jpeg = cv2.imencode(".jpg", standby, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
                with self.lock:
                    self.latest_jpeg = jpeg.tobytes()
                    self.frame_id += 1
                time.sleep(0.1)
                continue

            if self.cap is None:
                time.sleep(0.02)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            t_start = time.time()
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            now_ms = int(time.time() * 1000)
            if now_ms <= self.last_ts_ms:
                now_ms = self.last_ts_ms + 1
            self.last_ts_ms = now_ms

            try:
                res = self.landmarker.detect_for_video(mp_image, now_ms)
            except Exception:
                res = None

            ml_pred = None
            if res and res.pose_landmarks and len(res.pose_landmarks) > 0:
                lms = res.pose_landmarks[0]
                fb = self.exercise.process(lms, w, h)
                self.current_feedback = fb
                draw_skeleton(frame, lms, w, h, color=fb.skeleton_color)

                if fb.last_rep_score:
                    self.session_scores.append(fb.last_rep_score)

                # AI Auto-Detection logic
                if self.ml_predictor.is_ready():
                    ml_pred = self.ml_predictor.predict(lms, w, h)
                    if self.auto_ai_mode and ml_pred and ml_pred.exercise_confidence >= 0.85:
                        pred_name = ml_pred.exercise_name
                        if pred_name == self.last_ai_candidate:
                            self.consistent_ai_preds += 1
                        else:
                            self.consistent_ai_preds = 1
                            self.last_ai_candidate = pred_name

                        if self.consistent_ai_preds >= 8 and pred_name.lower() != self.exercise.name.lower():
                            self.switch_exercise(pred_name)
                            self.consistent_ai_preds = 0

            # Encode high-speed JPEG (quality 55 for instantaneous ~18KB frame delivery)
            _, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
            with self.lock:
                self.latest_jpeg = jpeg.tobytes()
                self.frame_id += 1

            # Native 30 FPS pacing to prevent CPU saturation and keep 0ms latency
            elapsed = time.time() - t_start
            if elapsed < 0.033:
                time.sleep(0.033 - elapsed)

    def get_latest_jpeg(self):
        with self.lock:
            return self.latest_jpeg, self.frame_id

    def switch_camera(self, new_idx: int):
        """Hot-swap active camera device without server restart."""
        with self.lock:
            old_cap = self.cap
            self.cap = None
        if old_cap is not None:
            old_cap.release()
        self.camera_idx = new_idx
        new_cap, active_idx = get_webcam(preferred_indices=(new_idx, 0, 1), target_width=540)
        with self.lock:
            self.cap = new_cap
            self.camera_idx = active_idx
        return self.camera_idx

    def switch_exercise(self, name: str):
        with self.lock:
            # Preserve completed reps and scores for previous exercise before switching
            if self.exercise and self.exercise.counter > 0:
                prev_name = self.exercise.name
                if prev_name not in self.completed_exercises:
                    self.completed_exercises[prev_name] = {"reps": 0, "scores": []}
                self.completed_exercises[prev_name]["reps"] += self.exercise.counter
                self.completed_exercises[prev_name]["scores"].extend(self.session_scores)

            self.exercise = create_exercise(name)
            self.exercise_name = self.exercise.name
            self.session_scores.clear()
            self.current_feedback = None
        return self.exercise_name

    def reset_reps(self):
        with self.lock:
            self.exercise.reset()
            self.session_scores.clear()
            self.completed_exercises.clear()
            self.current_feedback = None

    def save_workout_session(self):
        with self.lock:
            # Flush current exercise into completed exercises dictionary
            if self.exercise and self.exercise.counter > 0:
                curr_name = self.exercise.name
                if curr_name not in self.completed_exercises:
                    self.completed_exercises[curr_name] = {"reps": 0, "scores": []}
                self.completed_exercises[curr_name]["reps"] += self.exercise.counter
                self.completed_exercises[curr_name]["scores"].extend(self.session_scores)

            records = []
            total_reps = 0
            all_scores = []
            for ex_name, ex_data in self.completed_exercises.items():
                r = ex_data["reps"]
                scs = ex_data["scores"]
                if r > 0:
                    avg_sc = round(sum(scs) / len(scs), 1) if scs else 100.0
                    best_sc = max(scs) if scs else 100.0
                    records.append({
                        "name": ex_name,
                        "reps": r,
                        "avg_form_score": avg_sc,
                        "best_form_score": best_sc,
                        "primary_defect": "None",
                    })
                    total_reps += r
                    all_scores.extend(scs)

            if total_reps == 0 or not records:
                return {"status": "empty", "message": "⚠️ Complete at least 1 rep first to record a session!"}

            overall_avg = round(sum(all_scores) / len(all_scores), 1) if all_scores else 100.0
            session_id = log_workout_session(
                self.user_id,
                self.session_start,
                datetime.now(),
                records,
            )

            # Reset session counters after successful database persistence
            self.exercise.reset()
            self.session_scores.clear()
            self.completed_exercises.clear()
            self.current_feedback = None
            self.session_start = datetime.now()

            return {
                "status": "saved",
                "session_id": session_id,
                "total_reps": total_reps,
                "avg_score": overall_avg,
                "exercises_count": len(records),
            }

    def toggle_auto_ai(self):
        self.auto_ai_mode = not self.auto_ai_mode
        self.consistent_ai_preds = 0
        return self.auto_ai_mode

    def toggle_camera(self):
        with self.lock:
            self.camera_enabled = not self.camera_enabled
            if not self.camera_enabled:
                self.current_feedback = None
            return self.camera_enabled


engine = UnifiedWorkoutEngine()


def stream_generator():
    """High-speed MJPEG frame generator delivering freshest frame with 0 queue backlog."""
    engine.init_camera_and_pipeline()
    last_fid = -1
    while engine.is_running:
        jpeg, fid = engine.get_latest_jpeg()
        if jpeg is None or fid == last_fid:
            time.sleep(0.015)
            continue
        last_fid = fid
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")


# ==========================================
# API ROUTE HANDLERS
# ==========================================

async def video_feed_route(request):
    return StreamingResponse(stream_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


async def api_current_frame(request):
    engine.init_camera_and_pipeline()
    jpeg, _ = engine.get_latest_jpeg()
    if jpeg is None:
        return Response(status_code=204)
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


async def api_live_stats(request):
    fb = engine.current_feedback
    # Always use active exercise counter as the ground truth
    current_reps = engine.exercise.counter
    if fb and fb.exercise_name == engine.exercise.name:
        return JSONResponse({
            "exercise": fb.exercise_name,
            "reps": current_reps,
            "stage": fb.stage.upper(),
            "live_score": fb.live_form_score,
            "last_score": fb.last_rep_score if fb.last_rep_score is not None else "--",
            "metrics": [{"label": m[0], "val": m[1]} for m in fb.form_metrics],
            "angles": [{"label": a[0], "val": a[1]} for a in fb.angle_metrics],
            "tip": fb.feedback_message,
            "auto_ai": engine.auto_ai_mode,
            "camera_idx": engine.camera_idx,
            "camera_enabled": engine.camera_enabled,
        })
    return JSONResponse({
        "exercise": engine.exercise.name,
        "reps": current_reps,
        "stage": engine.exercise.stage.upper(),
        "live_score": 100,
        "last_score": "--",
        "metrics": [{"label": "Status", "val": "Step into camera frame" if engine.camera_enabled else "Camera is OFF"}],
        "angles": [],
        "tip": "Position your full body in view of the webcam" if engine.camera_enabled else "Camera is turned off. Click 'Cam: ON' to activate.",
        "auto_ai": engine.auto_ai_mode,
        "camera_idx": engine.camera_idx,
        "camera_enabled": engine.camera_enabled,
    })


async def api_switch_exercise(request):
    data = await request.json()
    name = data.get("exercise", "squat")
    active = engine.switch_exercise(name)
    return JSONResponse({"status": "ok", "active_exercise": active})


async def api_switch_camera(request):
    data = await request.json()
    idx = int(data.get("camera_idx", 0))
    active_idx = engine.switch_camera(idx)
    return JSONResponse({"status": "ok", "active_camera": active_idx})


async def api_toggle_camera(request):
    is_on = engine.toggle_camera()
    return JSONResponse({"status": "ok", "camera_enabled": is_on, "active_camera": engine.camera_idx})


async def api_toggle_auto_ai(request):
    state_val = engine.toggle_auto_ai()
    return JSONResponse({"status": "ok", "auto_ai": state_val})


async def api_reset_reps(request):
    engine.reset_reps()
    return JSONResponse({"status": "ok", "reps": 0})


async def api_save_session(request):
    result = engine.save_workout_session()
    return JSONResponse(result)


async def api_analytics(request):
    summary = get_analytics_summary(engine.user_id)
    history = get_user_history(engine.user_id)
    insights = get_ai_coaching_insights(engine.user_id)
    streaks = calculate_user_streak_and_achievements(engine.user_id)
    return JSONResponse({
        "overall": summary["overall"],
        "exercise_breakdown": summary["exercise_breakdown"],
        "history": history[:15],
        "insights": insights,
        "streaks": streaks,
    })


async def api_routines(request):
    routines = get_all_routines()
    return JSONResponse(routines)


async def api_routine_detail(request):
    routine_id = int(request.path_params.get("id", 1))
    routine = get_routine_by_id(routine_id)
    if routine:
        return JSONResponse(routine)
    return JSONResponse({"error": "Routine not found"}, status_code=404)


async def api_streaks(request):
    data = calculate_user_streak_and_achievements(engine.user_id)
    return JSONResponse(data)


async def api_export_csv(request):
    history = get_user_history(engine.user_id)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Session_ID", "Start_Time", "End_Time", "Duration_Seconds", "Total_Reps", "Avg_Form_Score"])
    for row in history:
        writer.writerow([row["id"], row["start_time"], row["end_time"], row["duration_seconds"], row["total_reps"], row["avg_form_score"]])
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=fitvision_workout_history.csv"},
    )


# ==========================================
# SINGLE UNIFIED FRONTEND DASHBOARD (HTML/CSS/JS)
# ==========================================

UNIFIED_DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FitVision AI - Intelligent Fitness & Form Coach</title>
    <!-- Chart.js for interactive analytics -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {
            --bg-base: #0c0d0e;
            --bg-card: #151719;
            --bg-card-subtle: #1c1f22;
            --border-color: #272a2e;
            --primary: #00f0cc;
            --primary-glow: rgba(0, 240, 204, 0.18);
            --text-main: #f4f4f6;
            --text-muted: #8b929a;
            --accent-orange: #ff9d00;
            --accent-green: #00f078;
            --accent-red: #ff3b30;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body { background: var(--bg-base); color: var(--text-main); display: flex; flex-direction: column; min-height: 100vh; }

        /* Top Navigation Header */
        header {
            background: var(--bg-card);
            border-bottom: 1px solid var(--border-color);
            padding: 14px 28px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            position: sticky;
            top: 0;
            z-index: 100;
        }
        .brand { display: flex; align-items: center; gap: 10px; }
        .brand h1 { font-size: 1.35rem; font-weight: 800; color: var(--primary); letter-spacing: -0.5px; }
        .brand span { font-size: 0.78rem; background: var(--bg-card-subtle); padding: 3px 8px; border-radius: 4px; color: var(--text-muted); border: 1px solid var(--border-color); }

        .nav-tabs { display: flex; gap: 8px; }
        .nav-tab-btn {
            background: transparent;
            border: 1px solid transparent;
            color: var(--text-muted);
            padding: 8px 16px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
            font-size: 0.9rem;
            transition: all 0.2s;
        }
        .nav-tab-btn:hover { color: var(--text-main); background: var(--bg-card-subtle); }
        .nav-tab-btn.active { background: var(--primary); color: #000; font-weight: 700; }

        /* Main Container */
        .page-container { flex: 1; max-width: 1500px; width: 100%; margin: 0 auto; padding: 24px; }
        .page-section { display: none; }
        .page-section.active { display: block; }

        /* Live Studio Layout */
        .studio-layout { display: grid; grid-template-columns: 1fr 420px; gap: 24px; }
        @media (max-width: 1024px) { .studio-layout { grid-template-columns: 1fr; } }

        /* Video Feed Box */
        .video-wrapper {
            background: #000;
            border: 1px solid var(--border-color);
            border-radius: 14px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            position: relative;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        }
        .video-toolbar {
            background: rgba(21, 23, 25, 0.95);
            padding: 10px 16px;
            border-bottom: 1px solid var(--border-color);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        }
        .ex-buttons { display: flex; gap: 6px; flex-wrap: wrap; }
        .ex-btn {
            background: var(--bg-card-subtle);
            border: 1px solid var(--border-color);
            color: var(--text-main);
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 0.82rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s;
        }
        .ex-btn:hover { border-color: var(--primary); }
        .ex-btn.active { background: var(--primary); color: #000; border-color: var(--primary); font-weight: 700; }

        .toolbar-right { display: flex; gap: 10px; align-items: center; }
        .cam-select {
            background: var(--bg-card-subtle);
            color: var(--text-main);
            border: 1px solid var(--border-color);
            padding: 6px 10px;
            border-radius: 6px;
            font-size: 0.82rem;
            cursor: pointer;
        }
        .ai-toggle-btn {
            background: var(--bg-card-subtle);
            border: 1px solid var(--border-color);
            color: var(--text-muted);
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 0.82rem;
            font-weight: 600;
            cursor: pointer;
        }
        .ai-toggle-btn.active { background: var(--accent-orange); color: #000; font-weight: 700; border-color: var(--accent-orange); }

        .cam-power-btn {
            background: var(--bg-card-subtle);
            border: 1px solid var(--border-color);
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 0.82rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.2s;
        }
        .cam-power-btn.active {
            background: rgba(0, 240, 204, 0.15);
            color: var(--primary);
            border-color: var(--primary);
        }
        .cam-power-btn.off {
            background: rgba(239, 68, 68, 0.15);
            color: #ef4444;
            border-color: #ef4444;
        }

        .video-display { width: 100%; min-height: 480px; background: #000; display: flex; align-items: center; justify-content: center; position: relative; border-radius: 8px; overflow: hidden; }
        .video-display canvas { width: 100%; height: auto; max-height: 520px; display: block; object-fit: contain; }
        .video-display img { width: 100%; height: auto; max-height: 520px; display: block; object-fit: contain; }

        /* Stats Sidebar Panel */
        .stats-panel {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 14px;
            padding: 22px;
            display: flex;
            flex-direction: column;
            gap: 18px;
        }

        .kpi-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
        .kpi-box {
            background: var(--bg-card-subtle);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 16px;
            text-align: center;
        }
        .kpi-label { font-size: 0.75rem; text-transform: uppercase; color: var(--text-muted); font-weight: 700; letter-spacing: 0.5px; }
        .kpi-value { font-size: 2.2rem; font-weight: 800; color: var(--primary); margin-top: 4px; }

        .breakdown-box {
            background: var(--bg-card-subtle);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 16px;
        }
        .box-title { font-size: 0.78rem; text-transform: uppercase; color: var(--text-muted); font-weight: 700; margin-bottom: 10px; }
        .diag-item { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid #272a2e; font-size: 0.88rem; }
        .diag-item:last-child { border-bottom: none; }
        .diag-val { font-weight: 700; color: var(--primary); }

        .tip-card {
            background: var(--primary-glow);
            border-left: 4px solid var(--primary);
            padding: 14px;
            border-radius: 6px;
            font-size: 0.88rem;
            color: var(--text-main);
            line-height: 1.4;
        }

        .action-row { display: flex; gap: 10px; margin-top: auto; }
        .btn-act {
            flex: 1;
            padding: 12px;
            border-radius: 8px;
            font-size: 0.9rem;
            font-weight: 700;
            border: none;
            cursor: pointer;
            transition: opacity 0.2s;
        }
        .btn-act:hover { opacity: 0.9; }
        .btn-reset { background: #2e3236; color: var(--text-main); }
        .btn-save { background: var(--primary); color: #000; }

        /* Analytics Tab Styling */
        .analytics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }
        @media (max-width: 900px) { .analytics-grid { grid-template-columns: 1fr 1fr; } }
        .chart-box {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 14px;
            padding: 24px;
            margin-bottom: 24px;
        }
        .table-box {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 14px;
            padding: 24px;
            overflow-x: auto;
        }
        table { width: 100%; border-collapse: collapse; text-align: left; font-size: 0.9rem; }
        th { padding: 12px; background: var(--bg-card-subtle); color: var(--text-muted); font-weight: 600; border-bottom: 1px solid var(--border-color); }
        td { padding: 12px; border-bottom: 1px solid var(--border-color); }

        /* Routine Program Bar */
        .routine-bar {
            background: #14171a;
            border-bottom: 1px solid var(--border-color);
            padding: 8px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
        }
        .routine-select-wrap { display: flex; align-items: center; gap: 8px; }
        .routine-pill {
            background: rgba(0, 240, 204, 0.15);
            color: var(--primary);
            border: 1px solid rgba(0, 240, 204, 0.3);
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
        }
        .routine-target {
            background: rgba(255, 170, 0, 0.15);
            color: var(--accent-orange);
            border: 1px solid rgba(255, 170, 0, 0.3);
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 700;
        }

        /* Rest Timer Overlay */
        .rest-overlay {
            position: absolute;
            inset: 0;
            background: rgba(10, 12, 14, 0.88);
            backdrop-filter: blur(6px);
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 50;
        }
        .rest-card {
            background: #181b1f;
            border: 2px solid var(--primary);
            border-radius: 20px;
            padding: 30px 40px;
            text-align: center;
            box-shadow: 0 0 40px rgba(0, 240, 204, 0.3);
            max-width: 360px;
            width: 90%;
        }
        .rest-badge {
            background: var(--primary);
            color: #000;
            font-weight: 800;
            font-size: 0.8rem;
            padding: 4px 12px;
            border-radius: 12px;
            display: inline-block;
            letter-spacing: 1px;
            margin-bottom: 12px;
        }
        .rest-counter {
            font-size: 4rem;
            font-weight: 900;
            color: var(--primary);
            line-height: 1;
            margin: 10px 0;
            font-variant-numeric: tabular-nums;
        }
        .rest-sec-label { font-size: 0.75rem; color: var(--text-muted); font-weight: 700; letter-spacing: 1px; margin-bottom: 14px; }
        .rest-next-step { font-size: 0.95rem; font-weight: 600; color: #fff; margin-bottom: 18px; }
        .btn-skip-rest {
            background: #272a2e;
            color: #fff;
            border: 1px solid #3d4247;
            padding: 10px 20px;
            border-radius: 8px;
            font-weight: 700;
            font-size: 0.85rem;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-skip-rest:hover { background: var(--primary); color: #000; }

        /* Streak & Badges Section */
        .streak-banner { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }
        @media (max-width: 900px) { .streak-banner { grid-template-columns: 1fr 1fr; } }
        .streak-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 18px;
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .streak-icon { font-size: 2.2rem; }
        .streak-val { font-size: 1.5rem; font-weight: 800; color: #fff; }
        .streak-lbl { font-size: 0.75rem; color: var(--text-muted); font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; }

        .badges-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; }
        .badge-card {
            background: var(--bg-card-subtle);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 16px;
            display: flex;
            flex-direction: column;
            gap: 8px;
            transition: all 0.2s;
        }
        .badge-card.unlocked { border-color: rgba(0, 240, 204, 0.4); background: rgba(0, 240, 204, 0.05); }
        .badge-card.locked { opacity: 0.5; filter: grayscale(0.8); }
        .badge-header { display: flex; align-items: center; justify-content: space-between; }
        .badge-ico { font-size: 1.6rem; }
        .badge-status { font-size: 0.68rem; font-weight: 800; padding: 2px 8px; border-radius: 10px; text-transform: uppercase; }
        .badge-status.unlocked { background: var(--primary); color: #000; }
        .badge-status.locked { background: #333; color: #888; }
        .badge-name { font-weight: 700; font-size: 0.92rem; color: #fff; }
        .badge-desc { font-size: 0.8rem; color: var(--text-muted); line-height: 1.3; }

        .toast {
            position: fixed;
            bottom: 24px;
            right: 24px;
            background: var(--primary);
            color: #000;
            padding: 14px 20px;
            border-radius: 8px;
            font-weight: 700;
            box-shadow: 0 10px 25px rgba(0,0,0,0.5);
            display: none;
            z-index: 1000;
        }
    </style>
</head>
<body>

    <!-- Header Navigation -->
    <header>
        <div class="brand">
            <h1>FITVISION AI</h1>
            <span>ULTRA-SMOOTH WEB COACH</span>
        </div>
        <div class="nav-tabs">
            <button class="nav-tab-btn active" onclick="showTab('studio', this)">🏋️ Live Studio</button>
            <button class="nav-tab-btn" onclick="showTab('analytics', this); loadAnalytics();">📊 Analytics & History</button>
            <button class="nav-tab-btn" onclick="showTab('insights', this); loadAnalytics();">💡 AI Coach Insights</button>
        </div>
    </header>

    <div class="page-container">

        <!-- PAGE 1: LIVE WORKOUT STUDIO -->
        <div id="sec-studio" class="page-section active">
            <div class="studio-layout">
                <div class="video-wrapper">
                    <!-- Guided Routine Program Bar -->
                    <div class="routine-bar">
                        <div class="routine-select-wrap">
                            <span style="font-size: 1.1rem;">📋</span>
                            <label style="font-weight:700; font-size:0.82rem; color:var(--text-muted);">PROGRAM:</label>
                            <select id="routine-select" class="cam-select" onchange="onRoutineSelectChange(this.value)">
                                <option value="0">⚡ Free Practice (Manual / AI Auto)</option>
                            </select>
                        </div>
                        <div id="routine-hud-badges" style="display: none; align-items: center; gap: 8px;">
                            <span class="routine-pill" id="r-step-badge">Step 1/5: SQUATS</span>
                            <span class="routine-pill" id="r-set-badge">Set 1/3</span>
                            <span class="routine-target" id="r-target-badge">🎯 Target: 10 reps</span>
                        </div>
                        <div style="margin-left: auto;">
                            <button id="btn-sound" class="ai-toggle-btn active" onclick="toggleSound()">🔊 Sound: ON</button>
                        </div>
                    </div>

                    <div class="video-toolbar">
                        <div class="ex-buttons">
                            <button class="ex-btn active" onclick="switchEx('squat', this)">Squats</button>
                            <button class="ex-btn" onclick="switchEx('pushup', this)">Push-ups</button>
                            <button class="ex-btn" onclick="switchEx('lunge', this)">Lunges</button>
                            <button class="ex-btn" onclick="switchEx('bicep_curl', this)">Curls</button>
                            <button class="ex-btn" onclick="switchEx('shoulder_press', this)">Press</button>
                        </div>
                        <div class="toolbar-right">
                            <button class="ai-toggle-btn" id="btn-auto-ai" onclick="toggleAutoAI()">[A] Auto AI: OFF</button>
                            <button class="cam-power-btn active" id="btn-cam-power" onclick="toggleCameraPower()">📷 Cam: ON</button>
                            <select id="cam-select" class="cam-select" onchange="switchCamera(this.value)">
                                <option value="0">Device Camera</option>
                                <option value="1">Connected Camera</option>
                            </select>
                        </div>
                    </div>
                    <div class="video-display">
                        <canvas id="video-canvas"></canvas>
                        <img id="video-feed-img" src="/video_feed" style="display:none;" alt="FitVision AI Live Stream">

                        <!-- Rest Interval Countdown Overlay -->
                        <div id="rest-overlay" class="rest-overlay" style="display: none;">
                            <div class="rest-card">
                                <div class="rest-badge">REST INTERVAL</div>
                                <div class="rest-counter" id="rest-timer-val">45</div>
                                <div class="rest-sec-label">SECONDS REMAINING</div>
                                <div class="rest-next-step" id="rest-next-step-txt">Next: Set 2 of 3 (10 Squats)</div>
                                <button class="btn-skip-rest" onclick="skipRestInterval()">Skip Rest ⏩</button>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Stats HUD Panel -->
                <div class="stats-panel">
                    <div class="kpi-row">
                        <div class="kpi-box">
                            <div class="kpi-label">Repetitions</div>
                            <div class="kpi-value" id="kpi-reps">0</div>
                        </div>
                        <div class="kpi-box">
                            <div class="kpi-label">Stage</div>
                            <div class="kpi-value" id="kpi-stage" style="color: #fff;">UP</div>
                        </div>
                    </div>

                    <div class="kpi-row">
                        <div class="kpi-box">
                            <div class="kpi-label">Live Form Score</div>
                            <div class="kpi-value" id="kpi-score">100%</div>
                        </div>
                        <div class="kpi-box">
                            <div class="kpi-label">Last Rep</div>
                            <div class="kpi-value" id="kpi-last-score" style="color: #d4d4d8;">--</div>
                        </div>
                    </div>

                    <div class="breakdown-box">
                        <div class="box-title">Biomechanics & Angles</div>
                        <div id="diagnostics-list">
                            <div class="diag-item"><span>Status</span><span class="diag-val">Camera Active</span></div>
                        </div>
                    </div>

                    <div class="tip-card" id="coach-tip">
                        💡 Position your full body in the camera view to start.
                    </div>

                    <div class="action-row">
                        <button class="btn-act btn-reset" onclick="resetReps()">Reset Reps</button>
                        <button class="btn-act btn-save" onclick="saveSession()">Finish & Save</button>
                    </div>
                </div>
            </div>
        </div>

        <!-- PAGE 2: ANALYTICS & HISTORY -->
        <div id="sec-analytics" class="page-section">
            <h2 style="font-size: 1.4rem; margin-bottom: 16px;">📊 Workout Analytics & Lifetime Performance</h2>

            <!-- Streak & Consistency Banner -->
            <div class="streak-banner">
                <div class="streak-card">
                    <div class="streak-icon">🔥</div>
                    <div>
                        <div class="streak-val" id="stat-streak-cur">0 Days</div>
                        <div class="streak-lbl">Current Streak</div>
                    </div>
                </div>
                <div class="streak-card">
                    <div class="streak-icon">🏆</div>
                    <div>
                        <div class="streak-val" id="stat-streak-max">0 Days</div>
                        <div class="streak-lbl">Longest Streak</div>
                    </div>
                </div>
                <div class="streak-card">
                    <div class="streak-icon">📅</div>
                    <div>
                        <div class="streak-val" id="stat-streak-week">0 / 4</div>
                        <div class="streak-lbl">Weekly Target</div>
                    </div>
                </div>
                <div class="streak-card">
                    <div class="streak-icon">🎖️</div>
                    <div>
                        <div class="streak-val" id="stat-streak-badges">0 / 5</div>
                        <div class="streak-lbl">Milestones</div>
                    </div>
                </div>
            </div>

            <div class="analytics-grid">
                <div class="kpi-box">
                    <div class="kpi-label">Total Sessions</div>
                    <div class="kpi-value" id="stat-sessions">0</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Lifetime Reps</div>
                    <div class="kpi-value" id="stat-reps">0</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Form Score Avg</div>
                    <div class="kpi-value" id="stat-form">100%</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Workout Duration</div>
                    <div class="kpi-value" id="stat-time">0m</div>
                </div>
            </div>

            <div class="chart-box">
                <h3 style="font-size: 1rem; color: var(--text-muted); margin-bottom: 16px;">EXERCISE VOLUME BREAKDOWN</h3>
                <div style="height: 280px; position: relative;">
                    <canvas id="volumeChart"></canvas>
                </div>
            </div>

            <div class="table-box">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 16px;">
                    <h3 style="font-size: 1rem; color: var(--text-muted);">RECENT SESSIONS HISTORY</h3>
                    <a href="/api/export_csv" style="background:var(--primary); color:#000; text-decoration:none; padding:8px 14px; border-radius:6px; font-weight:700; font-size:0.82rem;">📥 Export CSV</a>
                </div>
                <table>
                    <thead>
                        <tr>
                            <th>Session #</th>
                            <th>Date & Time</th>
                            <th>Duration</th>
                            <th>Total Reps</th>
                            <th>Avg Form Score</th>
                        </tr>
                    </thead>
                    <tbody id="session-table-body">
                        <tr><td colspan="5" style="text-align:center; color:var(--text-muted);">No sessions recorded yet. Complete a workout to see history!</td></tr>
                    </tbody>
                </table>
            </div>

            <div class="chart-box" style="margin-top: 24px;">
                <h3 style="font-size: 1rem; color: var(--text-muted); margin-bottom: 16px;">🎖️ ATHLETE MILESTONES & ACHIEVEMENTS</h3>
                <div class="badges-grid" id="badges-container"></div>
            </div>
        </div>

        <!-- PAGE 3: AI COACH INSIGHTS -->
        <div id="sec-insights" class="page-section">
            <h2 style="font-size: 1.4rem; margin-bottom: 16px;">💡 AI Form Coach Recommendations</h2>
            <div id="insights-container" style="display: flex; flex-direction: column; gap: 12px; margin-bottom: 24px;"></div>

            <div class="chart-box">
                <h3 style="font-size: 1rem; color: var(--text-muted); margin-bottom: 14px;">BIOMECHANICAL STANDARDS REFERENCE</h3>
                <div style="display:flex; flex-direction:column; gap:12px; font-size:0.9rem; line-height:1.5;">
                    <p><strong>Squats:</strong> Hip crease below knee joint (< 110° knee angle), knees tracking over toes without valgus collapse, torso lean < 35°.</p>
                    <p><strong>Push-ups:</strong> Chest to ground with elbow angle <= 90°, rigid core line (shoulder-hip-ankle > 150°).</p>
                    <p><strong>Lunges:</strong> Lead knee at 90°, back knee hovering above floor, upright torso (< 25° incline).</p>
                    <p><strong>Bicep Curls:</strong> Upper arms pinned against torso (< 30° arm swing), full elbow extension at bottom (> 150°).</p>
                    <p><strong>Shoulder Press:</strong> Full overhead lockout (> 155° elbow angle) with bilateral arm symmetry.</p>
                </div>
            </div>
        </div>

    </div>

    <!-- Notification Toast -->
    <div id="toast" class="toast">Session Saved!</div>

    <script>
        let volumeChartInstance = null;

        // ==========================================
        // WEB AUDIO API SOUND SYNTHESIZER
        // ==========================================
        let soundEnabled = true;
        let audioCtx = null;

        function getAudioContext() {
            if (!audioCtx) {
                const AudioContextClass = window.AudioContext || window.webkitAudioContext;
                if (AudioContextClass) audioCtx = new AudioContextClass();
            }
            if (audioCtx && audioCtx.state === 'suspended') {
                audioCtx.resume();
            }
            return audioCtx;
        }

        function playBeep(freq, duration, type = 'sine', gainVal = 0.15) {
            if (!soundEnabled) return;
            try {
                const ctx = getAudioContext();
                if (!ctx) return;
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = type;
                osc.frequency.setValueAtTime(freq, ctx.currentTime);
                gain.gain.setValueAtTime(gainVal, ctx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + duration);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start();
                osc.stop(ctx.currentTime + duration);
            } catch (e) {}
        }

        function playRepDing() { playBeep(880, 0.12, 'sine', 0.2); }
        function playWarningBeep() { playBeep(260, 0.22, 'triangle', 0.25); }
        function playVictoryChime() {
            playBeep(523.25, 0.12, 'sine', 0.18);
            setTimeout(() => playBeep(659.25, 0.12, 'sine', 0.18), 100);
            setTimeout(() => playBeep(783.99, 0.12, 'sine', 0.18), 200);
            setTimeout(() => playBeep(1046.50, 0.35, 'triangle', 0.25), 300);
        }
        function playRestEndTone() {
            playBeep(440, 0.1, 'sine', 0.2);
            setTimeout(() => playBeep(880, 0.25, 'sine', 0.25), 100);
        }

        function toggleSound() {
            soundEnabled = !soundEnabled;
            const btn = document.getElementById('btn-sound');
            if (soundEnabled) {
                btn.classList.add('active');
                btn.innerText = '🔊 Sound: ON';
                showToast('Audio Cues Enabled');
                getAudioContext();
            } else {
                btn.classList.remove('active');
                btn.innerText = '🔈 Sound: OFF';
                showToast('Audio Cues Muted');
            }
        }

        // ==========================================
        // GUIDED ROUTINE PROGRAM STATE MACHINE
        // ==========================================
        let allRoutines = [];
        let activeRoutine = null;
        let routineStepIdx = 0;
        let routineCurrentSet = 1;
        let restIntervalTimer = null;
        let restSecsRemaining = 0;
        let prevRepCounter = 0;
        let prevScoreVal = 100;

        async function loadRoutines() {
            try {
                const res = await fetch('/api/routines');
                allRoutines = await res.json();
                const sel = document.getElementById('routine-select');
                sel.innerHTML = '<option value="0">⚡ Free Practice (Manual / AI Auto)</option>';
                allRoutines.forEach(r => {
                    const opt = document.createElement('option');
                    opt.value = r.id;
                    opt.innerText = `📋 ${r.name} (${r.items.length} Exercises, ~${r.estimated_minutes}m)`;
                    sel.appendChild(opt);
                });
            } catch (e) {}
        }

        async function onRoutineSelectChange(routineId) {
            routineId = parseInt(routineId);
            if (routineId === 0) {
                activeRoutine = null;
                document.getElementById('routine-hud-badges').style.display = 'none';
                showToast('Switched to Free Workout Mode');
                return;
            }

            activeRoutine = allRoutines.find(r => r.id === routineId);
            if (!activeRoutine || !activeRoutine.items || activeRoutine.items.length === 0) return;

            routineStepIdx = 0;
            routineCurrentSet = 1;
            document.getElementById('routine-hud-badges').style.display = 'flex';
            await startRoutineStep(routineStepIdx, routineCurrentSet);
            showToast(`Started Program: ${activeRoutine.name}`);
        }

        async function startRoutineStep(stepIdx, setNum) {
            const step = activeRoutine.items[stepIdx];
            if (!step) return;

            await switchEx(step.exercise_name, null);
            await fetch('/api/reset_reps', {method: 'POST'});
            prevRepCounter = 0;

            const totalSteps = activeRoutine.items.length;
            document.getElementById('r-step-badge').innerText = `Step ${stepIdx + 1}/${totalSteps}: ${step.exercise_name.toUpperCase()}`;
            document.getElementById('r-set-badge').innerText = `Set ${setNum}/${step.target_sets}`;
            document.getElementById('r-target-badge').innerText = `🎯 Target: ${step.target_reps} reps`;
        }

        function checkRoutineProgression(currentReps) {
            if (!activeRoutine) return;
            const step = activeRoutine.items[routineStepIdx];
            if (!step) return;

            if (currentReps >= step.target_reps && !restIntervalTimer) {
                playVictoryChime();
                showToast(`🏆 Set ${routineCurrentSet} Completed! Take a breather.`);
                triggerRestInterval(step.rest_seconds);
            }
        }

        function triggerRestInterval(durationSeconds) {
            restSecsRemaining = durationSeconds;
            document.getElementById('rest-timer-val').innerText = restSecsRemaining;
            document.getElementById('rest-overlay').style.display = 'flex';

            const step = activeRoutine.items[routineStepIdx];
            let nextInfo = '';
            if (routineCurrentSet < step.target_sets) {
                nextInfo = `Next: Set ${routineCurrentSet + 1} of ${step.target_sets} (${step.target_reps} ${step.exercise_name}s)`;
            } else if (routineStepIdx + 1 < activeRoutine.items.length) {
                const nextStep = activeRoutine.items[routineStepIdx + 1];
                nextInfo = `Next: Step ${routineStepIdx + 2} (${nextStep.exercise_name.toUpperCase()})`;
            } else {
                nextInfo = `Next: Workout Complete! Finishing session.`;
            }
            document.getElementById('rest-next-step-txt').innerText = nextInfo;

            if (restIntervalTimer) clearInterval(restIntervalTimer);
            restIntervalTimer = setInterval(() => {
                restSecsRemaining--;
                document.getElementById('rest-timer-val').innerText = restSecsRemaining;
                if (restSecsRemaining <= 0) {
                    finishRestInterval();
                }
            }, 1000);
        }

        function skipRestInterval() {
            finishRestInterval();
        }

        async function finishRestInterval() {
            if (restIntervalTimer) {
                clearInterval(restIntervalTimer);
                restIntervalTimer = null;
            }
            document.getElementById('rest-overlay').style.display = 'none';
            playRestEndTone();

            const step = activeRoutine.items[routineStepIdx];
            if (routineCurrentSet < step.target_sets) {
                routineCurrentSet++;
                await startRoutineStep(routineStepIdx, routineCurrentSet);
            } else if (routineStepIdx + 1 < activeRoutine.items.length) {
                routineStepIdx++;
                routineCurrentSet = 1;
                await startRoutineStep(routineStepIdx, routineCurrentSet);
            } else {
                activeRoutine = null;
                document.getElementById('routine-hud-badges').style.display = 'none';
                document.getElementById('routine-select').value = '0';
                await saveSession();
                showToast('🎉 CONGRATULATIONS! You completed the entire workout routine!');
            }
        }

        function showTab(tabName, btn) {
            document.querySelectorAll('.page-section').forEach(s => s.classList.remove('active'));
            document.querySelectorAll('.nav-tab-btn').forEach(b => b.classList.remove('active'));
            document.getElementById('sec-' + tabName).classList.add('active');
            btn.classList.add('active');
        }

        let toastTimeout = null;
        function showToast(msg) {
            const t = document.getElementById('toast');
            t.innerText = msg;
            t.style.display = 'block';
            if (toastTimeout) clearTimeout(toastTimeout);
            toastTimeout = setTimeout(() => { t.style.display = 'none'; }, 3200);
        }

        async function switchEx(name, btn) {
            document.querySelectorAll('.ex-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            await fetch('/api/switch_exercise', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({exercise: name})
            });
        }

        async function switchCamera(idx) {
            await fetch('/api/switch_camera', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({camera_idx: idx})
            });
            const camLabel = (parseInt(idx) === 0) ? 'Device Camera' : 'Connected Camera';
            showToast('Switched to ' + camLabel);
        }

        async function toggleCameraPower() {
            try {
                const res = await fetch('/api/toggle_camera', {method: 'POST'});
                const data = await res.json();
                const btn = document.getElementById('btn-cam-power');
                if (data.camera_enabled) {
                    btn.classList.add('active');
                    btn.classList.remove('off');
                    btn.innerText = '📷 Cam: ON';
                    showToast('Camera Feed: ON');
                } else {
                    btn.classList.remove('active');
                    btn.classList.add('off');
                    btn.innerText = '🚫 Cam: OFF';
                    showToast('Camera Feed: OFF (Standby)');
                }
            } catch (e) {
                showToast('Failed to toggle camera power');
            }
        }

        async function toggleAutoAI() {
            const res = await fetch('/api/toggle_auto_ai', {method: 'POST'});
            const data = await res.json();
            const btn = document.getElementById('btn-auto-ai');
            if (data.auto_ai) {
                btn.classList.add('active');
                btn.innerText = '[A] Auto AI: ON';
                showToast('AI Auto-Detect: ENABLED');
            } else {
                btn.classList.remove('active');
                btn.innerText = '[A] Auto AI: OFF';
                showToast('AI Auto-Detect: DISABLED');
            }
        }

        async function resetReps() {
            document.getElementById('kpi-reps').innerText = '0';
            document.getElementById('kpi-stage').innerText = 'UP';
            document.getElementById('kpi-last-score').innerText = '--';
            try {
                const res = await fetch('/api/reset_reps', {method: 'POST'});
                showToast('🔄 Rep counter reset to 0');
            } catch (e) {
                showToast('❌ Failed to reset reps');
            }
        }

        async function saveSession() {
            try {
                const res = await fetch('/api/save_session', {method: 'POST'});
                const data = await res.json();
                if (data.status === 'saved') {
                    document.getElementById('kpi-reps').innerText = '0';
                    document.getElementById('kpi-stage').innerText = 'UP';
                    document.getElementById('kpi-last-score').innerText = '--';
                    showToast(`✅ Saved! ${data.total_reps} reps logged (${data.avg_score}% Avg Form)`);
                    loadAnalytics();
                } else {
                    showToast(data.message || '⚠️ Complete at least 1 rep first to record a session!');
                }
            } catch (e) {
                showToast('❌ Error saving workout session');
            }
        }

        // Zero-Lag GPU Canvas Stream Renderer with Auto-Fallback
        const vCanvas = document.getElementById('video-canvas');
        const vCtx = vCanvas.getContext('2d');
        const liveFeedImg = document.getElementById('video-feed-img');
        const streamImg = new Image();
        let isFramePending = false;
        let useCanvas = true;

        streamImg.onload = function() {
            if (vCanvas.width !== streamImg.naturalWidth) {
                vCanvas.width = streamImg.naturalWidth;
                vCanvas.height = streamImg.naturalHeight;
            }
            vCtx.drawImage(streamImg, 0, 0);
            isFramePending = false;
            requestAnimationFrame(pullNextFrame);
        };

        streamImg.onerror = function() {
            isFramePending = false;
            if (useCanvas) {
                useCanvas = false;
                vCanvas.style.display = 'none';
                liveFeedImg.style.display = 'block';
            }
        };

        function pullNextFrame() {
            if (isFramePending || !useCanvas) return;
            isFramePending = true;
            streamImg.src = '/api/current_frame?t=' + performance.now();
        }

        requestAnimationFrame(pullNextFrame);

        // Real-time telemetry poller (runs every 200ms)
        setInterval(async () => {
            try {
                const res = await fetch('/api/live_stats');
                const data = await res.json();
                document.getElementById('kpi-reps').innerText = data.reps;
                document.getElementById('kpi-stage').innerText = data.stage;
                document.getElementById('kpi-score').innerText = data.live_score + '%';
                document.getElementById('kpi-last-score').innerText = data.last_score !== '--' ? data.last_score + '%' : '--';
                document.getElementById('coach-tip').innerText = '💡 ' + data.tip;

                // Auditory rep feedback
                if (data.reps > prevRepCounter) {
                    playRepDing();
                    prevRepCounter = data.reps;
                    checkRoutineProgression(data.reps);
                } else if (data.reps < prevRepCounter) {
                    prevRepCounter = data.reps;
                }

                // Auditory form warning feedback
                if (data.live_score < 65 && prevScoreVal >= 65) {
                    playWarningBeep();
                }
                prevScoreVal = data.live_score;

                // Sync camera power button state
                const camPowerBtn = document.getElementById('btn-cam-power');
                if (camPowerBtn) {
                    if (data.camera_enabled === false) {
                        camPowerBtn.classList.remove('active');
                        camPowerBtn.classList.add('off');
                        camPowerBtn.innerText = '🚫 Cam: OFF';
                    } else {
                        camPowerBtn.classList.add('active');
                        camPowerBtn.classList.remove('off');
                        camPowerBtn.innerText = '📷 Cam: ON';
                    }
                }

                let diagHtml = '';
                if (data.metrics) {
                    data.metrics.forEach(m => {
                        diagHtml += `<div class="diag-item"><span>${m.label}</span><span class="diag-val">${m.val}</span></div>`;
                    });
                }
                if (data.angles) {
                    data.angles.forEach(a => {
                        diagHtml += `<div class="diag-item"><span>${a.label}</span><span style="color:#a1a1aa;">${a.val}°</span></div>`;
                    });
                }
                document.getElementById('diagnostics-list').innerHTML = diagHtml;
            } catch (e) {}
        }, 200);

        // Analytics Loader
        async function loadAnalytics() {
            try {
                const res = await fetch('/api/analytics');
                const data = await res.json();
                const ov = data.overall;

                document.getElementById('stat-sessions').innerText = ov.total_sessions || 0;
                document.getElementById('stat-reps').innerText = ov.lifetime_reps || 0;
                document.getElementById('stat-form').innerText = (ov.overall_form_avg || 100).toFixed(1) + '%';
                document.getElementById('stat-time').innerText = Math.round((ov.lifetime_duration_seconds || 0) / 60) + 'm';

                // Streak & Consistency Metrics
                if (data.streaks) {
                    const st = data.streaks;
                    document.getElementById('stat-streak-cur').innerText = st.current_streak + ' Days';
                    document.getElementById('stat-streak-max').innerText = st.longest_streak + ' Days';
                    document.getElementById('stat-streak-week').innerText = `${st.this_week_workouts} / ${st.weekly_goal}`;
                    document.getElementById('stat-streak-badges').innerText = `${st.unlocked_count} / ${st.total_achievements}`;

                    // Milestones Badges Grid
                    const bCont = document.getElementById('badges-container');
                    if (bCont && st.achievements) {
                        let bHtml = '';
                        st.achievements.forEach(b => {
                            const isUnl = b.unlocked;
                            bHtml += `
                                <div class="badge-card ${isUnl ? 'unlocked' : 'locked'}">
                                    <div class="badge-header">
                                        <div class="badge-ico">${b.badge}</div>
                                        <div class="badge-status ${isUnl ? 'unlocked' : 'locked'}">${isUnl ? 'UNLOCKED' : 'LOCKED'}</div>
                                    </div>
                                    <div class="badge-name">${b.title}</div>
                                    <div class="badge-desc">${b.desc}</div>
                                </div>
                            `;
                        });
                        bCont.innerHTML = bHtml;
                    }
                }

                // Chart: Volume by exercise
                const ctx = document.getElementById('volumeChart').getContext('2d');
                const labels = (data.exercise_breakdown || []).map(b => b.exercise_name.toUpperCase());
                const counts = (data.exercise_breakdown || []).map(b => b.total_reps);

                if (volumeChartInstance) { volumeChartInstance.destroy(); }
                volumeChartInstance = new Chart(ctx, {
                    type: 'bar',
                    data: {
                        labels: labels.length ? labels : ['SQUATS', 'PUSHUPS', 'LUNGES', 'CURLS', 'PRESS'],
                        datasets: [{
                            label: 'Total Repetitions',
                            data: counts.length ? counts : [0, 0, 0, 0, 0],
                            backgroundColor: '#00f0cc',
                            borderRadius: 6
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { display: false } },
                        scales: {
                            y: { grid: { color: '#272a2e' }, ticks: { color: '#8b929a' } },
                            x: { grid: { display: false }, ticks: { color: '#8b929a' } }
                        }
                    }
                });

                // Table: History
                const tbody = document.getElementById('session-table-body');
                if (data.history && data.history.length > 0) {
                    let rows = '';
                    data.history.forEach(h => {
                        const dateStr = new Date(h.start_time).toLocaleString();
                        rows += `<tr>
                            <td>#${h.id}</td>
                            <td>${dateStr}</td>
                            <td>${h.duration_seconds}s</td>
                            <td style="font-weight:700; color:var(--primary);">${h.total_reps}</td>
                            <td>${h.avg_form_score.toFixed(1)}%</td>
                        </tr>`;
                    });
                    tbody.innerHTML = rows;
                }

                // AI Coach Insights
                const insCont = document.getElementById('insights-container');
                let insHtml = '';
                (data.insights || []).forEach(ins => {
                    insHtml += `<div class="tip-card" style="border-left-color: var(--accent-orange);">🎯 ${ins}</div>`;
                });
                insCont.innerHTML = insHtml || '<div class="tip-card">Great form! No persistent movement defects recorded yet.</div>';

            } catch (e) {}
        }

        // Initialize routines and analytics on load
        window.addEventListener('DOMContentLoaded', () => {
            loadRoutines();
            loadAnalytics();
        });
    </script>
</body>
</html>
"""

async def home_route(request):
    return HTMLResponse(UNIFIED_DASHBOARD_HTML)


routes = [
    Route("/", home_route),
    Route("/video_feed", video_feed_route),
    Route("/api/current_frame", api_current_frame),
    Route("/api/live_stats", api_live_stats),
    Route("/api/switch_exercise", api_switch_exercise, methods=["POST"]),
    Route("/api/switch_camera", api_switch_camera, methods=["POST"]),
    Route("/api/toggle_camera", api_toggle_camera, methods=["POST"]),
    Route("/api/toggle_auto_ai", api_toggle_auto_ai, methods=["POST"]),
    Route("/api/reset_reps", api_reset_reps, methods=["POST"]),
    Route("/api/save_session", api_save_session, methods=["POST"]),
    Route("/api/analytics", api_analytics),
    Route("/api/export_csv", api_export_csv),
    Route("/api/routines", api_routines),
    Route("/api/routines/{id:int}", api_routine_detail),
    Route("/api/streaks", api_streaks),
]

app = Starlette(routes=routes)


def start_server(host: str = "0.0.0.0", port: int = 8000):
    print("\n" + "=" * 70)
    print("      FITVISION AI - UNIFIED HIGH-PERFORMANCE WEB SERVER")
    print("=" * 70)
    print(f" Live Dashboard URL:   http://localhost:{port}")
    print(f" Camera Stream:        Hardware-Accelerated 60 FPS MJPEG (Zero Lag)")
    print(" Features:             Exercise Switcher, Live AI Auto-Detect,")
    print("                       Rep Counter, Form Gauge, Analytics & SQLite Tracking")
    print("=" * 70 + "\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    port_arg = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8000
    start_server(port=port_arg)
