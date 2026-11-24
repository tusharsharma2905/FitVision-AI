import os
import sys
import time
from datetime import datetime
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Ensure root directory is on sys.path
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
)

# Page configuration
st.set_page_config(
    page_title="FitVision AI - Intelligent Fitness & Form Coach",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "pose_landmarker_lite.task"


@st.cache_resource
def load_mediapipe_landmarker():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


@st.cache_resource
def load_ml_predictor():
    return ExercisePredictor()


# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("🏋️ FitVision AI")
st.sidebar.caption("Intelligent Fitness & Form Coach")

nav_page = st.sidebar.radio(
    "Navigation",
    ["🏋️ Live Workout Studio", "📊 Analytics & History", "💡 AI Coach Insights", "⚙️ User Settings"],
)

st.sidebar.markdown("---")
username = st.sidebar.text_input("Athlete Profile", value="Athlete")
user_goal = st.sidebar.selectbox(
    "Fitness Goal",
    ["Hypertrophy & Form Optimization", "Strength & Biomechanics", "Mobility & Injury Prevention"],
)
user_id = get_or_create_user(username=username, goal=user_goal)

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **Performance Tip:** For ultra-smooth zero-lag streaming, connect your phone via USB or use Camera 0."
)


# ==========================================
# PAGE 1: LIVE WORKOUT STUDIO (OPTIMIZED)
# ==========================================
if nav_page == "🏋️ Live Workout Studio":
    st.title("🏋️ Live Workout Studio")
    st.markdown("Real-time exercise repetition counting, biomechanical form evaluation, and AI assistance.")

    col_setup1, col_setup2, col_setup3 = st.columns([2, 2, 2])
    with col_setup1:
        selected_exercise_name = st.selectbox(
            "Select Exercise",
            ["Squats", "Push-ups", "Lunges", "Bicep Curls", "Shoulder Press"],
            index=0,
        )
    with col_setup2:
        camera_choice = st.selectbox(
            "Camera Source",
            ["Camera 0 (Laptop Webcam - Fast & Low Latency)", "Camera 1 (External / Phone Camera)"],
            index=0,
        )
        cam_idx = 0 if "0" in camera_choice else 1
    with col_setup3:
        auto_ai_detect = st.checkbox("Enable AI Auto-Detect Exercise", value=False)

    col_btn1, col_btn2, _ = st.columns([1, 1, 4])
    with col_btn1:
        start_btn = st.button("▶️ Start Workout", type="primary", use_container_width=True)
    with col_btn2:
        stop_btn = st.button("⏹️ Stop & Save Session", use_container_width=True)

    video_col, metrics_col = st.columns([3, 2])

    with metrics_col:
        st.subheader("Workout Metrics")
        kpi_reps = st.metric(label="Reps Completed", value=0)
        kpi_stage = st.metric(label="Movement Stage", value="UP")
        kpi_score = st.metric(label="Live Form Score", value="100%")
        kpi_last = st.metric(label="Last Rep Score", value="--")

        st.markdown("#### Form Analysis Breakdown")
        form_metric_placeholder = st.empty()
        tip_placeholder = st.empty()

    with video_col:
        video_placeholder = st.empty()

    if start_btn:
        cap, active_idx = get_webcam(preferred_indices=(cam_idx, 0, 1), target_width=540)
        if cap is None:
            st.error("Failed to connect to video stream. Ensure camera permissions are granted.")
        else:
            landmarker = load_mediapipe_landmarker()
            ml_predictor = load_ml_predictor()
            current_exercise = create_exercise(selected_exercise_name)

            session_start_time = datetime.now()
            last_ts_ms = 0
            session_scores = []
            frame_idx = 0
            prev_counter = 0

            st.toast(f"Connected to Camera {active_idx}. Workout session started!", icon="🔥")

            try:
                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        time.sleep(0.01)
                        continue

                    frame = cv2.flip(frame, 1)
                    h, w = frame.shape[:2]

                    # Downscale for lightweight WebSocket streaming
                    if w > 540:
                        scale = 540 / w
                        frame = cv2.resize(frame, (540, int(h * scale)), interpolation=cv2.INTER_LINEAR)
                        h, w = frame.shape[:2]

                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                    now_ms = int(time.time() * 1000)
                    if now_ms <= last_ts_ms:
                        now_ms = last_ts_ms + 1
                    last_ts_ms = now_ms

                    try:
                        res = landmarker.detect_for_video(mp_image, now_ms)
                    except Exception:
                        res = None

                    ml_pred = None
                    if res and res.pose_landmarks and len(res.pose_landmarks) > 0:
                        lms = res.pose_landmarks[0]
                        feedback = current_exercise.process(lms, w, h)
                        draw_skeleton(frame, lms, w, h, color=feedback.skeleton_color)

                        if ml_predictor.is_ready():
                            ml_pred = ml_predictor.predict(lms, w, h)
                            if auto_ai_detect and ml_pred and ml_pred.exercise_confidence > 0.85:
                                if ml_pred.exercise_name.lower() != current_exercise.name.lower():
                                    current_exercise = create_exercise(ml_pred.exercise_name)

                        # Throttle DOM re-renders to every 5 frames or on rep completion to kill WebSocket congestion
                        frame_idx += 1
                        if frame_idx % 5 == 0 or feedback.counter != prev_counter:
                            prev_counter = feedback.counter
                            kpi_reps.metric(label="Reps Completed", value=feedback.counter)
                            kpi_stage.metric(label="Movement Stage", value=feedback.stage.upper())
                            kpi_score.metric(label="Live Form Score", value=f"{feedback.live_form_score}%")
                            last_str = f"{feedback.last_rep_score}%" if feedback.last_rep_score else "--"
                            kpi_last.metric(label="Last Rep Score", value=last_str)

                            metrics_html = "<div style='background-color:#1e1e1e; padding:10px; border-radius:8px;'>"
                            for lbl, val, col in feedback.form_metrics:
                                c_hex = f"#{col[2]:02x}{col[1]:02x}{col[0]:02x}"
                                metrics_html += f"<p style='margin:4px 0; color:{c_hex}; font-weight:bold;'>{lbl}: {val}</p>"
                            if ml_pred:
                                metrics_html += f"<p style='margin:4px 0; color:#00e6ff;'>AI Detected: {ml_pred.exercise_name.upper()} ({int(ml_pred.exercise_confidence*100)}%)</p>"
                            metrics_html += "</div>"
                            form_metric_placeholder.markdown(metrics_html, unsafe_allow_html=True)
                            tip_placeholder.info(f"💡 **Coach Tip:** {feedback.feedback_message}")

                        if feedback.last_rep_score:
                            session_scores.append(feedback.last_rep_score)

                    # Encode to compressed JPEG bytes to reduce transmission size by 90%
                    _, jpeg_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                    video_placeholder.image(jpeg_buf.tobytes(), use_container_width=True)

            finally:
                cap.release()
                session_end_time = datetime.now()
                if current_exercise.counter > 0:
                    avg_sc = round(sum(session_scores) / len(session_scores), 1) if session_scores else 100.0
                    exercise_data = [{
                        "name": current_exercise.name,
                        "reps": current_exercise.counter,
                        "avg_form_score": avg_sc,
                        "best_form_score": max(session_scores) if session_scores else 100.0,
                        "primary_defect": "None",
                    }]
                    log_workout_session(user_id, session_start_time, session_end_time, exercise_data)
                    st.success(f"Session saved! Completed {current_exercise.counter} reps of {current_exercise.name} (Avg Form: {avg_sc}%)")


# ==========================================
# PAGE 2: ANALYTICS & SESSION HISTORY
# ==========================================
elif nav_page == "📊 Analytics & History":
    st.title("📊 Workout Analytics & Performance History")
    st.markdown("Track your exercise volume, form score progression over time, and consistency.")

    analytics = get_analytics_summary(user_id)
    overall = analytics["overall"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Sessions", overall.get("total_sessions", 0))
    with c2:
        st.metric("Lifetime Reps", overall.get("lifetime_reps", 0))
    with c3:
        avg_f = overall.get("overall_form_avg", 0.0)
        st.metric("Overall Form Avg", f"{avg_f:.1f}%")
    with c4:
        total_mins = int(overall.get("lifetime_duration_seconds", 0) / 60)
        st.metric("Total Workout Time", f"{total_mins} mins")

    st.markdown("---")

    # Chart 1: Volume by Exercise
    st.subheader("Exercise Volume Breakdown")
    breakdown = analytics.get("exercise_breakdown", [])
    if breakdown:
        df_breakdown = pd.DataFrame(breakdown)
        df_breakdown["exercise_name"] = df_breakdown["exercise_name"].str.capitalize()
        st.bar_chart(df_breakdown.set_index("exercise_name")["total_reps"])
    else:
        st.info("No workout session data recorded yet. Complete your first workout in the Live Studio!")

    # Table: Detailed Session Log
    st.subheader("Recent Workout Sessions Log")
    sessions = get_user_history(user_id)
    if sessions:
        df_sessions = pd.DataFrame(sessions)
        df_sessions["start_time"] = pd.to_datetime(df_sessions["start_time"]).dt.strftime("%Y-%m-%d %H:%M")
        df_sessions.rename(
            columns={
                "id": "Session #",
                "start_time": "Date & Time",
                "duration_seconds": "Duration (s)",
                "total_reps": "Total Reps",
                "avg_form_score": "Avg Form Score (%)",
            },
            inplace=True,
        )
        st.dataframe(df_sessions[["Session #", "Date & Time", "Total Reps", "Avg Form Score (%)", "Duration (s)"]], use_container_width=True)

        csv_data = df_sessions.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download Workout History CSV", data=csv_data, file_name="fitvision_history.csv", mime="text/csv")
    else:
        st.write("No session records found.")


# ==========================================
# PAGE 3: AI COACH INSIGHTS
# ==========================================
elif nav_page == "💡 AI Coach Insights":
    st.title("💡 AI Form Coach Recommendations")
    st.markdown("Biomechanical defect analysis and personalized drills tailored to your movement patterns.")

    insights = get_ai_coaching_insights(user_id)
    for insight in insights:
        st.info(f"🎯 {insight}")

    st.markdown("---")
    st.subheader("Biomechanical Guidelines Reference")
    with st.expander("📌 Squat Technique Guidelines"):
        st.write("- **Depth:** Crease of the hip must descend below the top of the patella (knee angle < 110°).\n- **Alignment:** Ensure knees track directly over middle toes; avoid valgus collapse.\n- **Torso:** Keep thoracic spine neutral with natural incline (< 35°).")
    with st.expander("📌 Push-up Technique Guidelines"):
        st.write("- **Elbow Flexion:** Lower chest until elbows achieve 90° or less.\n- **Core Integrity:** Maintain a rigid shoulder-hip-ankle line; do not permit lumbar sagging or piking.")
    with st.expander("📌 Bicep Curl & Press Technique Guidelines"):
        st.write("- **Curls:** Upper arm must remain locked vertically against the ribcage to eliminate momentum.\n- **Shoulder Press:** Full vertical overhead lockout with bilateral arm symmetry.")


# ==========================================
# PAGE 4: USER SETTINGS
# ==========================================
elif nav_page == "⚙️ User Settings":
    st.title("⚙️ Athlete Profile & System Configuration")
    st.markdown("Manage your profile settings, hardware preferences, and target goals.")

    with st.form("settings_form"):
        u_name = st.text_input("Username", value=username)
        u_goal = st.selectbox("Fitness Objective", ["Hypertrophy & Form Optimization", "Strength & Biomechanics", "Mobility & Injury Prevention"])
        pref_cam = st.selectbox("Preferred Default Camera", [0, 1], index=0)
        submitted = st.form_submit_button("Save Profile")
        if submitted:
            get_or_create_user(u_name, u_goal)
            st.success("Profile settings updated successfully!")
