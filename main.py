import sys
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils import get_webcam, draw_skeleton
from exercises import EXERCISE_CLASSES, create_exercise, ExerciseFeedback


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


def draw_exercise_toolbar(frame, active_idx: int):
    """
    Draw a prominent visual exercise navigation tab bar along the top of the video feed.
    """
    h, w = frame.shape[:2]
    tab_labels = ["[1] SQUAT", "[2] PUSHUP", "[3] LUNGE", "[4] CURL", "[5] PRESS"]
    tab_w = w // len(tab_labels)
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

        # Highlight active exercise in bright cyan/teal
        bg_color = (0, 230, 180) if is_active else (45, 45, 45)
        text_color = (15, 15, 15) if is_active else (210, 210, 210)

        cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1)

        # Center text inside tab
        font_scale = 0.42 if w < 800 else 0.50
        cv2.putText(
            frame,
            label,
            (x1 + 8, y2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            2 if is_active else 1,
            cv2.LINE_AA,
        )


def draw_hud(frame, fb: ExerciseFeedback, exercise_idx: int, total_exercises: int, fps: float, cam_idx: int):
    """
    Render a polished semi-transparent HUD displaying exercise metrics, feedback, and hotkeys.
    """
    # 1. Top Exercise Navigation Toolbar
    draw_exercise_toolbar(frame, exercise_idx)

    # 2. Main Stats Panel (placed right below the top navigation bar)
    panel_y1 = 44
    panel_w, panel_h = 360, 290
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
        (20, y_offset + 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 220, 100),
        1,
        cv2.LINE_AA,
    )

    # Controls & FPS
    cv2.putText(
        frame,
        "Click window: [1-5/E] Change  [R] Reset  [Q] Quit",
        (20, y_offset + 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (140, 140, 140),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"FPS: {int(fps)} | Cam: {cam_idx}",
        (20, y_offset + 112),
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
    print(" HOW TO CHANGE EXERCISE:")
    print("   1. Click on the popup video window to make it active.")
    print("   2. Press any of these keys on your keyboard:")
    print("        [1] -> Squats")
    print("        [2] -> Push-ups")
    print("        [3] -> Lunges")
    print("        [4] -> Bicep Curls")
    print("        [5] -> Shoulder Press")
    print("        [E] or [TAB] -> Cycle through exercises in order")
    print("        [R]          -> Reset repetition counter & history")
    print("        [Q] or [ESC] -> Quit session")
    print("-" * 65)
    print(" OR START DIRECTLY FROM TERMINAL:")
    print("   python main.py pushup    (starts with Push-ups)")
    print("   python main.py curl      (starts with Bicep Curls)")
    print("   python main.py 0 lunge   (uses laptop webcam + Lunges)")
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
    # EXERCISE INSTANTIATION & MANAGEMENT
    # ==========================================
    current_exercise = create_exercise(exercise_arg)
    exercise_idx = 0
    for i, cls in enumerate(EXERCISE_CLASSES):
        if isinstance(current_exercise, cls):
            exercise_idx = i
            break

    print_startup_banner(current_exercise.name, active_cam_idx)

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

            # Mirror webcam horizontally for intuitive user interaction
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Convert BGR -> RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Monotonically increasing millisecond timestamp
            now_ms = int(time.time() * 1000)
            if now_ms <= last_timestamp_ms:
                now_ms = last_timestamp_ms + 1
            last_timestamp_ms = now_ms

            # Safe pose detection execution
            try:
                result = landmarker.detect_for_video(mp_image, now_ms)
            except Exception as e:
                print(f"[FitVision AI] Frame detection warning: {e}")
                result = None

            if result and result.pose_landmarks and len(result.pose_landmarks) > 0:
                landmarks = result.pose_landmarks[0]
                feedback = current_exercise.process(landmarks, w, h)
                draw_skeleton(frame, landmarks, w, h, color=feedback.skeleton_color)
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

            # Compute real-time FPS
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
            )

            cv2.imshow(WINDOW_NAME, frame)

            # Detect window close ('X' button)
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                pass

            # ==========================================
            # KEYBOARD INTERACTION (Focus on Video Window)
            # ==========================================
            key = cv2.waitKey(1) & 0xFF

            # 'q' or ESC: Quit
            if key == ord("q") or key == 27:
                break

            # 'r': Reset current exercise
            elif key == ord("r"):
                current_exercise.reset()
                print(f"[FitVision AI] Reset repetitions for {current_exercise.name}.")

            # 'e' or TAB: Cycle to next exercise
            elif key == ord("e") or key == 9:
                exercise_idx = (exercise_idx + 1) % len(EXERCISE_CLASSES)
                current_exercise = EXERCISE_CLASSES[exercise_idx]()
                print(f"[FitVision AI] Switched exercise to: {current_exercise.name}")

            # Number keys '1' - '5': Direct exercise jump
            elif ord("1") <= key <= ord("5"):
                exercise_idx = key - ord("1")
                current_exercise = EXERCISE_CLASSES[exercise_idx]()
                print(f"[FitVision AI] Switched exercise to: {current_exercise.name}")

    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("\n[FitVision AI] Session closed successfully.")


if __name__ == "__main__":
    main()
