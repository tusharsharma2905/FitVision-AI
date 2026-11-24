import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from typing import List, Dict, Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils import get_webcam, draw_skeleton, calculate_angle, calculate_torso_angle
from exercises import create_exercise, EXERCISE_CLASSES


MODEL_PATH = "pose_landmarker_lite.task"
WINDOW_NAME = "FitVision AI - Dataset Recorder"

FORM_LABELS = [
    "correct",
    "insufficient_depth",
    "knee_valgus",
    "excessive_lean",
    "elbow_swing",
    "incomplete_lockout",
    "asymmetric",
]


def parse_arguments():
    parser = argparse.ArgumentParser(description="FitVision AI Dataset Collection & Video/Keypoint Recorder")
    parser.add_argument("--subject", "-s", type=str, default="P01", help="Subject identifier (e.g. P01, P02)")
    parser.add_argument("--exercise", "-e", type=str, default="squat", help="Target exercise name (squat, pushup, etc.)")
    parser.add_argument("--label", "-l", type=str, default="correct", help="Initial form quality/defect label")
    parser.add_argument("--view", "-v", type=str, default="frontal", choices=["frontal", "sagittal_left", "sagittal_right", "oblique_45"], help="Camera angle")
    parser.add_argument("--camera", "-c", type=int, default=0, help="Camera device index (0=laptop, 1=phone)")
    return parser.parse_args()


def update_manifest(sample_entry: Dict[str, Any], manifest_path="dataset/manifest.json"):
    """Register the new recording sample in the dataset manifest file."""
    manifest = {"dataset_name": "FitVision AI Benchmark Dataset", "version": "1.0", "samples": []}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            pass

    manifest.setdefault("samples", [])
    manifest["samples"].append(sample_entry)
    manifest["total_samples"] = len(manifest["samples"])

    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def save_recording(
    sample_id: str,
    subject_id: str,
    exercise_name: str,
    form_label: str,
    camera_view: str,
    frames: List[Any],
    landmarks_data: List[Dict[str, Any]],
    fps: float,
    frame_size: tuple,
) -> bool:
    """Save raw video (.mp4), landmark time-series (.csv & .json), and update manifest."""
    os.makedirs("dataset/videos", exist_ok=True)
    os.makedirs("dataset/landmarks", exist_ok=True)

    video_path = f"dataset/videos/{sample_id}.mp4"
    csv_path = f"dataset/landmarks/{sample_id}.csv"
    json_path = f"dataset/landmarks/{sample_id}.json"

    # 1. Save video clip
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, max(15.0, fps), frame_size)
    for frame in frames:
        out.write(frame)
    out.release()

    # 2. Save structured landmark CSV
    if landmarks_data:
        csv_headers = ["frame_idx", "timestamp_ms", "knee_angle", "elbow_angle", "torso_angle", "form_score"]
        # Add 33 landmarks: x, y, z, visibility
        for i in range(33):
            csv_headers.extend([f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_vis"])

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(csv_headers)
            for row in landmarks_data:
                row_data = [
                    row["frame_idx"],
                    row["timestamp_ms"],
                    row["knee_angle"],
                    row["elbow_angle"],
                    row["torso_angle"],
                    row["form_score"],
                ]
                for lm in row["landmarks"]:
                    row_data.extend([lm["x"], lm["y"], lm["z"], lm["visibility"]])
                writer.writerow(row_data)

    # 3. Save full JSON metadata
    sample_meta = {
        "sample_id": sample_id,
        "subject_id": subject_id,
        "exercise": exercise_name.lower(),
        "form_label": form_label,
        "camera_view": camera_view,
        "created_at": datetime.now().isoformat(),
        "fps": round(fps, 1),
        "frame_count": len(frames),
        "resolution": {"width": frame_size[0], "height": frame_size[1]},
        "video_file": f"videos/{sample_id}.mp4",
        "landmarks_csv": f"landmarks/{sample_id}.csv",
        "landmarks_json": f"landmarks/{sample_id}.json",
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": sample_meta, "frames": landmarks_data}, f, indent=2)

    # 4. Update manifest
    update_manifest(sample_meta)
    print(f"\n[Recorder] Successfully saved sample: {sample_id} ({len(frames)} frames)")
    return True


def main():
    args = parse_arguments()
    subject_id = args.subject
    form_label = args.label
    camera_view = args.view
    current_exercise = create_exercise(args.exercise)
    label_idx = FORM_LABELS.index(form_label) if form_label in FORM_LABELS else 0

    # Initialize MediaPipe Pose
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    # Initialize Camera
    cap, active_cam_idx = get_webcam(preferred_indices=(args.camera, 0, 1))
    if cap is None:
        print("[Recorder] ERROR: Could not open camera.")
        return

    print("=" * 65)
    print("      FITVISION AI - DATASET RECORDER & CVAT EXPORTER")
    print("=" * 65)
    print(f" Subject:  {subject_id} | View: {camera_view} | Cam: {active_cam_idx}")
    print(f" Exercise: {current_exercise.name.upper()} | Label: {form_label.upper()}")
    print("-" * 65)
    print(" CONTROLS:")
    print("   [SPACE]       -> Start / Stop Recording")
    print("   [S]           -> Save Current Recording to Dataset")
    print("   [D]           -> Discard Current Recording")
    print("   [1-5]         -> Switch Exercise")
    print("   [L]           -> Cycle Form Label (correct, poor_depth, etc.)")
    print("   [Q] or [ESC]  -> Exit Recorder")
    print("=" * 65 + "\n")

    is_recording = False
    recording_frames = []
    recording_landmarks = []
    recorded_sample_ready = False
    start_rec_time = 0
    last_ts_ms = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Convert for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            now_ms = int(time.time() * 1000)
            if now_ms <= last_ts_ms:
                now_ms = last_ts_ms + 1
            last_ts_ms = now_ms

            try:
                res = landmarker.detect_for_video(mp_img, now_ms)
            except Exception:
                res = None

            knee_ang, elbow_ang, torso_ang, form_score = 180, 180, 0, 100
            current_lm_data = []

            if res and res.pose_landmarks and len(res.pose_landmarks) > 0:
                lms = res.pose_landmarks[0]
                feedback = current_exercise.process(lms, w, h)
                draw_skeleton(frame, lms, w, h, color=feedback.skeleton_color)
                form_score = feedback.live_form_score

                # Extract key joint angles
                ls, rs = (lms[11].x * w, lms[11].y * h), (lms[12].x * w, lms[12].y * h)
                lh, rh = (lms[23].x * w, lms[23].y * h), (lms[24].x * w, lms[24].y * h)
                lk, rk = (lms[25].x * w, lms[25].y * h), (lms[26].x * w, lms[26].y * h)
                la, ra = (lms[27].x * w, lms[27].y * h), (lms[28].x * w, lms[28].y * h)
                le, re = (lms[13].x * w, lms[13].y * h), (lms[14].x * w, lms[14].y * h)
                lw, rw = (lms[15].x * w, lms[15].y * h), (lms[16].x * w, lms[16].y * h)

                knee_ang = int((calculate_angle(lh, lk, la) + calculate_angle(rh, rk, ra)) / 2)
                elbow_ang = int((calculate_angle(ls, le, lw) + calculate_angle(rs, re, rw)) / 2)
                torso_ang = int(calculate_torso_angle(ls, rs, lh, rh))

                for lm in lms:
                    current_lm_data.append({"x": round(lm.x, 4), "y": round(lm.y, 4), "z": round(lm.z, 4), "visibility": round(getattr(lm, "visibility", 1.0), 3)})

            # Recording accumulator
            if is_recording:
                recording_frames.append(frame.copy())
                recording_landmarks.append({
                    "frame_idx": len(recording_frames),
                    "timestamp_ms": now_ms,
                    "knee_angle": knee_ang,
                    "elbow_angle": elbow_ang,
                    "torso_angle": torso_ang,
                    "form_score": form_score,
                    "landmarks": current_lm_data,
                })

            # Render Recorder HUD
            hud_overlay = frame.copy()
            cv2.rectangle(hud_overlay, (10, 10), (w - 10, 80), (20, 20, 20), -1)
            cv2.addWeighted(hud_overlay, 0.75, frame, 0.25, 0, frame)
            cv2.rectangle(frame, (10, 10), (w - 10, 80), (70, 70, 70), 1)

            # Exercise and Label Header
            cv2.putText(frame, f"RECORDER: {current_exercise.name.upper()} | Label: {form_label.upper()}", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Subject: {subject_id} | View: {camera_view} | Reps: {current_exercise.counter}", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

            # Recording Status Indicator
            if is_recording:
                rec_duration = time.time() - start_rec_time
                cv2.circle(frame, (w - 120, 42), 8, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(frame, f"REC {int(rec_duration)}s ({len(recording_frames)}f)", (w - 105, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
            elif recorded_sample_ready:
                cv2.putText(frame, f"READY ({len(recording_frames)}f) [S]ave / [D]iscard", (w - 280, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, "STANDBY [SPACE] to record", (w - 230, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 150, 150), 1, cv2.LINE_AA)

            cv2.putText(frame, "[SPACE] Record/Stop  [S] Save  [D] Discard  [L] Label  [1-5] Exercise  [Q] Exit", (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

            # Toggle Recording
            elif key == ord(" "):
                if not is_recording:
                    is_recording = True
                    recording_frames.clear()
                    recording_landmarks.clear()
                    recorded_sample_ready = False
                    start_rec_time = time.time()
                    print(f"\n[Recorder] STARTED recording {current_exercise.name} ({form_label})...")
                else:
                    is_recording = False
                    recorded_sample_ready = True
                    rec_dur = max(0.1, time.time() - start_rec_time)
                    calc_fps = len(recording_frames) / rec_dur
                    print(f"[Recorder] STOPPED recording. Captured {len(recording_frames)} frames in {rec_dur:.1f}s ({calc_fps:.1f} FPS).")
                    print("[Recorder] Press [S] to SAVE to dataset, or [D] to DISCARD.")

            # Save recording
            elif key == ord("s"):
                if recorded_sample_ready and len(recording_frames) > 0:
                    rec_dur = max(0.1, time.time() - start_rec_time)
                    calc_fps = len(recording_frames) / rec_dur
                    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                    sample_id = f"{subject_id}_{current_exercise.name.lower()}_{form_label}_{timestamp_str}"
                    save_recording(
                        sample_id=sample_id,
                        subject_id=subject_id,
                        exercise_name=current_exercise.name,
                        form_label=form_label,
                        camera_view=camera_view,
                        frames=recording_frames,
                        landmarks_data=recording_landmarks,
                        fps=calc_fps,
                        frame_size=(w, h),
                    )
                    recording_frames.clear()
                    recording_landmarks.clear()
                    recorded_sample_ready = False
                else:
                    print("[Recorder] No finished recording buffer to save.")

            # Discard recording
            elif key == ord("d"):
                recording_frames.clear()
                recording_landmarks.clear()
                recorded_sample_ready = False
                print("[Recorder] Discarded recording buffer.")

            # Cycle Form Label
            elif key == ord("l"):
                label_idx = (label_idx + 1) % len(FORM_LABELS)
                form_label = FORM_LABELS[label_idx]
                print(f"[Recorder] Changed Form Label to: {form_label.upper()}")

            # Switch exercise [1-5]
            elif ord("1") <= key <= ord("5"):
                idx = key - ord("1")
                current_exercise = EXERCISE_CLASSES[idx]()
                print(f"[Recorder] Switched Target Exercise to: {current_exercise.name.upper()}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("\n[Recorder] Session closed.")


if __name__ == "__main__":
    main()
