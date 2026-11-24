import sys
import time
from datetime import datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils import get_webcam, draw_skeleton
from exercises import EXERCISE_CLASSES, create_exercise, ExerciseFeedback
from ml.predictor import ExercisePredictor, MLPrediction
from database.db import get_or_create_user, log_workout_session


# ==========================================
# SETTINGS & CONFIGURATION
# ==========================================

MODEL_PATH = "pose_landmarker_lite.task"
WINDOW_NAME = "FitVision AI - Intelligent Exercise Form Coach"


def parse_cli_args():
    """
    Parse optional camera index and initial exercise from sys.argv.
    Examples:
        python main.py
        python main.py 0
        python main.py 1 pushup
        python main.py lunge
        python main.py curl
    """
    camera_idx = None
    exercise_name = "squat"

    for arg in sys.argv[1:]:
        clean = arg.strip().lower()
        if clean.isdigit():
            camera_idx = int(clean)
        else:
            exercise_name = clean

    return camera_idx, exercise_name


def draw_exercise_toolbar(frame, active_idx: int, auto_mode: bool):
    """
    Draw a prominent visual exercise navigation tab bar along the top of the video feed.
    """
    h, w = frame.shape[:2]
    tab_labels = ["[1] SQUAT", "[2] PUSHUP", "[3] LUNGE", "[4] CURL", "[5] PRESS"]
    tab_w = (w - 110) // len(tab_labels)
    bar_h = 36

    # Translucent background bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    for i, label in enumerate(tab_labels):
        x1 = i * tab_w + 3
        x2 = (i + 1) * tab_w - 3
        y1, y2 = 4, bar_h - 4
        is_active = (i == active_idx)

        bg_color = (0, 230, 180) if is_active else (45, 45, 45)
        text_color = (15, 15, 15) if is_active else (210, 210, 210)

        cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1)

        font_scale = 0.40 if w < 800 else 0.48
        cv2.putText(
            frame,
            label,
            (x1 + 6, y2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            2 if is_active else 1,
            cv2.LINE_AA,
        )

    # Auto Mode Indicator Tab
    auto_x1, auto_x2 = w - 105, w - 5
    auto_bg = (0, 180, 255) if auto_mode else (50, 50, 50)
    auto_text = (0, 0, 0) if auto_mode else (180, 180, 180)
    cv2.rectangle(frame, (auto_x1, 4), (auto_x2, bar_h - 4), auto_bg, -1)
    cv2.rectangle(frame, (auto_x1, 4), (auto_x2, bar_h - 4), (90, 90, 90), 1)
    cv2.putText(
        frame,
        f"[A] AUTO {'ON' if auto_mode else 'OFF'}",
        (auto_x1 + 6, bar_h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        auto_text,
        1,
        cv2.LINE_AA,
    )


def draw_hud(
    frame,
    fb: ExerciseFeedback,
    exercise_idx: int,
    total_exercises: int,
    fps: float,
    cam_idx: int,
    auto_mode: bool,
    ml_pred: MLPrediction = None,
):
    """
    Render a polished semi-transparent HUD displaying exercise metrics, feedback, ML inference, and hotkeys.
    """
    # 1. Top Exercise Navigation Toolbar
    draw_exercise_toolbar(frame, exercise_idx, auto_mode)

    # 2. Main Stats Panel
    panel_y1 = 44
    panel_w, panel_h = 360, 310
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, panel_y1), (10 + panel_w, panel_y1 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    cv2.rectangle(frame, (10, panel_y1), (10 + panel_w, panel_y1 + panel_h), (75, 75, 75), 1)

    # Header with Active Exercise Name
    cv2.putText(
        frame,
        f"COACH: {fb.exercise_name.upper()}",
        (20, panel_y1 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 200),
        2,
        cv2.LINE_AA,
    )

    # Repetition Counter & Stage
    stage_color = (0, 255, 0) if fb.stage.lower() in ("down", "curl", "contracted") else (255, 255, 255)
    cv2.putText(
        frame,
        f"Reps: {fb.counter}   [{fb.stage.upper()}]",
        (20, panel_y1 + 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        stage_color,
        2,
        cv2.LINE_AA,
    )

    # Dynamic Exercise Form Metrics
    y_offset = panel_y1 + 80
    for label, value_str, color in fb.form_metrics:
        cv2.putText(
            frame,
            f"{label:<10}: {value_str}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )
        y_offset += 24

    # Form Scores
    y_offset = max(y_offset + 4, panel_y1 + 154)
    score_color = (0, 255, 0) if fb.live_form_score >= 80 else ((0, 255, 255) if fb.live_form_score >= 60 else (0, 70, 255))
    cv2.putText(
        frame,
        f"Live Form Score: {fb.live_form_score}%",
        (20, y_offset),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        score_color,
        2,
        cv2.LINE_AA,
    )

    last_score_str = f"{fb.last_rep_score}%" if fb.last_rep_score is not None else "--"
    cv2.putText(
        frame,
        f"Last Rep Score:  {last_score_str}",
        (20, y_offset + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    # ML Classifier Inference Display
    if ml_pred is not None:
        ml_ex_str = f"{ml_pred.exercise_name.upper()} ({int(ml_pred.exercise_confidence * 100)}%)"
        cv2.putText(
            frame,
            f"AI Predict: {ml_ex_str}",
            (20, y_offset + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 230, 255),
            1,
            cv2.LINE_AA,
        )
        y_offset += 22

    # Joint Angles
    angle_strs = [f"{lbl}: {val} deg" for lbl, val in fb.angle_metrics]
    angles_line = " | ".join(angle_strs)
    cv2.putText(
        frame,
        angles_line,
        (20, y_offset + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (170, 170, 170),
        1,
        cv2.LINE_AA,
    )

    # Real-time Coaching Tip
    cv2.putText(
        frame,
        f"Tip: {fb.feedback_message}",
        (20, y_offset + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 220, 100),
        1,
        cv2.LINE_AA,
    )

    # Controls & FPS
    cv2.putText(
        frame,
        "[1-5/E] Change  [A] Auto ML  [R] Reset  [Q] Quit",
        (20, y_offset + 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (140, 140, 140),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"FPS: {int(fps)} | Cam: {cam_idx}",
        (20, y_offset + 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (120, 120, 120),
        1,
        cv2.LINE_AA,
    )


def print_startup_banner(active_exercise_name, active_cam_idx):
    print("=" * 65)
    print("      FITVISION AI - INTELLIGENT EXERCISE FORM COACH")
    print("=" * 65)
    print(f" Active Camera:   Index {active_cam_idx}")
    print(f" Active Exercise: {active_exercise_name.upper()}")
    print("-" * 65)
    print(" CONTROLS (Click video window to focus):")
    print("   [1] - [5]    -> Direct Jump to Squats, Pushups, Lunges, Curls, Press")
    print("   [E] / [TAB]  -> Cycle Through Exercises in Order")
    print("   [A]          -> Toggle AI Auto-Detect Exercise Mode (ON/OFF)")
    print("   [R]          -> Reset Current Rep Counter & Scores")
    print("   [Q] / [ESC]  -> Exit Application")
    print("=" * 65 + "\n")


def main():
    camera_idx, exercise_arg = parse_cli_args()

    # ==========================================
    # MEDIAPIPE POSE LANDMARKER INITIALIZATION
    # ==========================================
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    # ==========================================
    # CAMERA INITIALIZATION WITH FALLBACK
    # ==========================================
    preferred = (camera_idx, 0, 1) if camera_idx is not None else (0, 1)
    cap, active_cam_idx = get_webcam(preferred_indices=preferred)

    if cap is None:
        print("[FitVision AI] CRITICAL: Could not open any camera. Exiting.")
        landmarker.close()
        return

    # ==========================================
    # EXERCISE & ML PREDICTOR INITIALIZATION
    # ==========================================
    current_exercise = create_exercise(exercise_arg)
    exercise_idx = 0
    for i, cls in enumerate(EXERCISE_CLASSES):
        if isinstance(current_exercise, cls):
            exercise_idx = i
            break

    ml_predictor = ExercisePredictor()
    auto_detect_mode = False
    consistent_ml_predictions = 0
    last_ml_candidate = None

    print_startup_banner(current_exercise.name, active_cam_idx)

    session_start_time = datetime.now()
    session_history = {}

    frame_count = 0
    start_time = time.time()
    last_timestamp_ms = 0
    consecutive_dropped_frames = 0
    MAX_DROPPED_FRAMES = 30

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            success, frame = cap.read()

            if not success or frame is None:
                consecutive_dropped_frames += 1
                time.sleep(0.02)

                if consecutive_dropped_frames >= MAX_DROPPED_FRAMES:
                    print("[FitVision AI] Camera connection dropped. Attempting to reconnect...")
                    cap.release()
                    cap, active_cam_idx = get_webcam(preferred_indices=(active_cam_idx, 0, 1))

                    if cap is None:
                        print("[FitVision AI] CRITICAL: Could not recover camera connection. Exiting.")
                        break

                    consecutive_dropped_frames = 0
                    print(f"[FitVision AI] Reconnected to Camera {active_cam_idx} successfully.")

                continue

            consecutive_dropped_frames = 0

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            now_ms = int(time.time() * 1000)
            if now_ms <= last_timestamp_ms:
                now_ms = last_timestamp_ms + 1
            last_timestamp_ms = now_ms

            try:
                result = landmarker.detect_for_video(mp_image, now_ms)
            except Exception as e:
                print(f"[FitVision AI] Frame detection warning: {e}")
                result = None

            ml_prediction = None

            if result and result.pose_landmarks and len(result.pose_landmarks) > 0:
                landmarks = result.pose_landmarks[0]
                feedback = current_exercise.process(landmarks, w, h)
                draw_skeleton(frame, landmarks, w, h, color=feedback.skeleton_color)

                # Real-time ML Inference
                if ml_predictor.is_ready():
                    ml_prediction = ml_predictor.predict(landmarks, w, h)

                    # Auto-Detect Exercise Mode Logic
                    if auto_detect_mode and ml_prediction is not None:
                        pred_name = ml_prediction.exercise_name
                        if pred_name == last_ml_candidate:
                            consistent_ml_predictions += 1
                        else:
                            consistent_ml_predictions = 1
                            last_ml_candidate = pred_name

                        # If ML model is confident for 10 frames, automatically switch exercise
                        if (
                            consistent_ml_predictions >= 10
                            and ml_prediction.exercise_confidence >= 0.85
                            and pred_name.lower() != current_exercise.name.lower()
                        ):
                            current_exercise = create_exercise(pred_name)
                            for i, cls in enumerate(EXERCISE_CLASSES):
                                if isinstance(current_exercise, cls):
                                    exercise_idx = i
                                    break
                            print(f"[FitVision AI] AI Auto-Switched Exercise to: {current_exercise.name.upper()} ({int(ml_prediction.exercise_confidence*100)}% conf)")
                            consistent_ml_predictions = 0

            else:
                feedback = ExerciseFeedback(
                    exercise_name=current_exercise.name,
                    counter=current_exercise.counter,
                    stage=current_exercise.stage,
                    live_form_score=current_exercise.live_form_score,
                    last_rep_score=current_exercise.last_rep_score,
                    form_metrics=[("Subject", "Step into frame", (0, 165, 255))],
                    angle_metrics=[],
                    feedback_message="No person detected. Position body in camera view.",
                    skeleton_color=(100, 100, 100),
                )

            frame_count += 1
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0

            # Render HUD overlay & Top Navigation Bar
            draw_hud(
                frame,
                feedback,
                exercise_idx=exercise_idx,
                total_exercises=len(EXERCISE_CLASSES),
                fps=fps,
                cam_idx=active_cam_idx,
                auto_mode=auto_detect_mode,
                ml_pred=ml_prediction,
            )

            cv2.imshow(WINDOW_NAME, frame)

            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                pass

            # ==========================================
            # KEYBOARD INTERACTION
            # ==========================================
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            elif key == ord("r"):
                current_exercise.reset()
                print(f"[FitVision AI] Reset repetitions for {current_exercise.name}.")

            # Toggle AI Auto-Detect Exercise Mode
            elif key == ord("a"):
                auto_detect_mode = not auto_detect_mode
                status_str = "ENABLED (AI will auto-switch based on pose)" if auto_detect_mode else "DISABLED (Manual switcher active)"
                print(f"\n[FitVision AI] AI Auto-Detect Exercise Mode: {status_str}\n")

            elif key == ord("e") or key == 9:
                exercise_idx = (exercise_idx + 1) % len(EXERCISE_CLASSES)
                current_exercise = EXERCISE_CLASSES[exercise_idx]()
                print(f"[FitVision AI] Switched exercise to: {current_exercise.name}")

            elif ord("1") <= key <= ord("5"):
                exercise_idx = key - ord("1")
                current_exercise = EXERCISE_CLASSES[exercise_idx]()
                print(f"[FitVision AI] Switched exercise to: {current_exercise.name}")

    finally:
        session_end_time = datetime.now()

        # Archive active exercise stats into session history
        if current_exercise.counter > 0:
            last_score = current_exercise.last_rep_score or current_exercise.live_form_score
            session_history[current_exercise.name] = {
                "reps": current_exercise.counter,
                "avg_form_score": float(last_score),
                "best_form_score": float(last_score),
                "primary_defect": "None",
            }

        # Automatically persist completed workout session to SQLite
        if session_history:
            try:
                user_id = get_or_create_user(username="Athlete")
                exercise_data = [
                    {
                        "name": ex_name,
                        "reps": d["reps"],
                        "avg_form_score": d["avg_form_score"],
                        "best_form_score": d["best_form_score"],
                        "primary_defect": d["primary_defect"],
                    }
                    for ex_name, d in session_history.items()
                ]
                log_workout_session(user_id, session_start_time, session_end_time, exercise_data)
            except Exception as e:
                print(f"[FitVision DB] Notice: Session logging skipped: {e}")

        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("\n[FitVision AI] Session closed successfully.")


if __name__ == "__main__":
    main()
