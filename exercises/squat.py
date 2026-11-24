from exercises.base import BaseExercise, ExerciseFeedback
from utils import (
    calculate_angle,
    calculate_torso_angle,
    evaluate_squat_depth,
    evaluate_knee_alignment,
    evaluate_torso_posture,
    calculate_form_score,
)


class SquatExercise(BaseExercise):
    """
    Squat repetition counter and form analysis engine.
    Analyzes knee flexion depth, knee valgus alignment, and torso spinal inclination.
    """

    DOWN_THRESHOLD = 120
    UP_THRESHOLD = 155
    REQUIRED_DOWN_FRAMES = 5
    REQUIRED_UP_FRAMES = 5

    def __init__(self):
        super().__init__(name="Squats")
        self.rep_min_knee_angle = 180.0

    def reset(self):
        super().reset()
        self.rep_min_knee_angle = 180.0

    def process(self, landmarks, w: int, h: int) -> ExerciseFeedback:
        # Extract pixel coordinates for key landmarks
        ls = self.get_pt(landmarks[11], w, h)
        rs = self.get_pt(landmarks[12], w, h)
        lh = self.get_pt(landmarks[23], w, h)
        rh = self.get_pt(landmarks[24], w, h)
        lk = self.get_pt(landmarks[25], w, h)
        rk = self.get_pt(landmarks[26], w, h)
        la = self.get_pt(landmarks[27], w, h)
        ra = self.get_pt(landmarks[28], w, h)

        # 1. Joint angles
        left_knee_angle = calculate_angle(lh, lk, la)
        right_knee_angle = calculate_angle(rh, rk, ra)
        knee_angle = (left_knee_angle + right_knee_angle) / 2.0
        torso_angle = calculate_torso_angle(ls, rs, lh, rh)

        # 2. Form analysis
        depth_status, depth_score, depth_color = evaluate_squat_depth(knee_angle)
        align_status, align_score, align_color = evaluate_knee_alignment(lk, rk, la, ra)
        posture_status, posture_score, posture_color = evaluate_torso_posture(torso_angle)

        self.live_form_score = calculate_form_score(depth_score, align_score, posture_score)

        # Dynamic skeleton color
        if self.live_form_score >= 80:
            skeleton_color = (0, 255, 0)
        elif self.live_form_score >= 60:
            skeleton_color = (0, 255, 255)
        else:
            skeleton_color = (0, 70, 255)

        # Primary feedback message
        if depth_status == "Go Lower" and self.stage == "down":
            feedback_msg = "Squat a bit lower for full depth"
        elif align_status == "Check Knees":
            feedback_msg = "Push your knees out, don't cave in"
        elif posture_status == "Too Much Lean":
            feedback_msg = "Keep chest up, reduce forward lean"
        elif self.stage == "down":
            feedback_msg = "Good depth! Push up through your heels"
        else:
            feedback_msg = "Ready. Initiate squat with hips back"

        # 3. Repetition state machine
        if knee_angle < self.DOWN_THRESHOLD:
            self.down_frames += 1
            self.up_frames = 0
            if self.down_frames >= self.REQUIRED_DOWN_FRAMES:
                self.stage = "down"

            self.rep_scores.append(self.live_form_score)
            if knee_angle < self.rep_min_knee_angle:
                self.rep_min_knee_angle = knee_angle

        elif knee_angle > self.UP_THRESHOLD:
            self.up_frames += 1
            self.down_frames = 0
            if self.up_frames >= self.REQUIRED_UP_FRAMES:
                if self.stage == "down":
                    self.counter += 1
                    if self.rep_scores:
                        self.last_rep_score = int(sum(self.rep_scores) / len(self.rep_scores))
                    else:
                        self.last_rep_score = self.live_form_score

                    print(
                        f"[FitVision AI] SQUAT #{self.counter} COMPLETED | "
                        f"Min Knee: {int(self.rep_min_knee_angle)} deg | "
                        f"Form Score: {self.last_rep_score}%"
                    )
                    self.rep_scores.clear()
                    self.rep_min_knee_angle = 180.0

                self.stage = "up"
        else:
            self.down_frames = 0
            self.up_frames = 0

        # Build structured feedback
        form_metrics = [
            ("Depth", depth_status, depth_color),
            ("Knees", align_status, align_color),
            ("Posture", posture_status, posture_color),
        ]

        angle_metrics = [
            ("Knee Angle", int(knee_angle)),
            ("Torso Lean", int(torso_angle)),
        ]

        return ExerciseFeedback(
            exercise_name=self.name,
            counter=self.counter,
            stage=self.stage,
            live_form_score=self.live_form_score,
            last_rep_score=self.last_rep_score,
            form_metrics=form_metrics,
            angle_metrics=angle_metrics,
            feedback_message=feedback_msg,
            skeleton_color=skeleton_color,
        )
