from exercises.base import BaseExercise, ExerciseFeedback
from utils import calculate_angle, calculate_torso_angle


class ShoulderPressExercise(BaseExercise):
    """
    Overhead Shoulder Press repetition counter and form analysis engine.
    Analyzes overhead lockout extension, eccentric depth, and bilateral symmetry.
    """

    DOWN_THRESHOLD = 95    # Starting position at shoulders (degrees)
    UP_THRESHOLD = 155     # Overhead lockout position (degrees)
    REQUIRED_DOWN_FRAMES = 4
    REQUIRED_UP_FRAMES = 4

    def __init__(self):
        super().__init__(name="Shoulder Press")
        self.stage = "down"
        self.rep_max_elbow_angle = 0.0

    def reset(self):
        super().reset()
        self.stage = "down"
        self.rep_max_elbow_angle = 0.0

    def process(self, landmarks, w: int, h: int) -> ExerciseFeedback:
        ls = self.get_pt(landmarks[11], w, h)
        rs = self.get_pt(landmarks[12], w, h)
        le = self.get_pt(landmarks[13], w, h)
        re = self.get_pt(landmarks[14], w, h)
        lw = self.get_pt(landmarks[15], w, h)
        rw = self.get_pt(landmarks[16], w, h)
        lh = self.get_pt(landmarks[23], w, h)
        rh = self.get_pt(landmarks[24], w, h)

        # 1. Elbow flexion angles
        left_elbow_angle = calculate_angle(ls, le, lw)
        right_elbow_angle = calculate_angle(rs, re, rw)
        elbow_angle = (left_elbow_angle + right_elbow_angle) / 2.0

        # Bilateral symmetry
        asymmetry = abs(left_elbow_angle - right_elbow_angle)

        torso_angle = calculate_torso_angle(ls, rs, lh, rh)

        # 2. Form analysis
        # Overhead extension
        if elbow_angle > 155:
            lockout_status, lockout_score, lockout_color = "Full Lockout", 100, (0, 255, 0)
        elif elbow_angle >= 135:
            lockout_status, lockout_score, lockout_color = "Partial Press", 70, (0, 255, 255)
        else:
            lockout_status, lockout_score, lockout_color = "Press Higher", 40, (0, 140, 255)

        # Symmetry
        if asymmetry < 15:
            symmetry_status, symmetry_score, symmetry_color = "Symmetric", 100, (0, 255, 0)
        elif asymmetry < 25:
            symmetry_status, symmetry_score, symmetry_color = "Slight Uneven", 70, (0, 255, 255)
        else:
            symmetry_status, symmetry_score, symmetry_color = "Press Evenly", 40, (0, 0, 255)

        self.live_form_score = int(0.60 * lockout_score + 0.40 * symmetry_score)

        if self.live_form_score >= 80:
            skeleton_color = (0, 255, 0)
        elif self.live_form_score >= 60:
            skeleton_color = (0, 255, 255)
        else:
            skeleton_color = (0, 70, 255)

        # Guidance message
        if symmetry_status == "Press Evenly":
            feedback_msg = "Press both arms upward simultaneously"
        elif torso_angle > 20:
            feedback_msg = "Keep spine neutral, do not hyperextend back"
        elif self.stage == "up":
            feedback_msg = "Good lockout! Lower smoothly to collarbone"
        else:
            feedback_msg = "Drive dumbbells overhead to full extension"

        # 3. Repetition state machine
        # Transition: Down (at shoulders) -> Up (overhead) -> Down (at shoulders) = 1 rep
        if elbow_angle > self.UP_THRESHOLD:
            self.up_frames += 1
            self.down_frames = 0
            if self.up_frames >= self.REQUIRED_UP_FRAMES:
                self.stage = "up"

            self.rep_scores.append(self.live_form_score)
            if elbow_angle > self.rep_max_elbow_angle:
                self.rep_max_elbow_angle = elbow_angle

        elif elbow_angle < self.DOWN_THRESHOLD:
            self.down_frames += 1
            self.up_frames = 0
            if self.down_frames >= self.REQUIRED_DOWN_FRAMES:
                if self.stage == "up":
                    self.counter += 1
                    if self.rep_scores:
                        self.last_rep_score = int(sum(self.rep_scores) / len(self.rep_scores))
                    else:
                        self.last_rep_score = self.live_form_score

                    print(
                        f"[FitVision AI] SHOULDER PRESS #{self.counter} COMPLETED | "
                        f"Lockout: {int(self.rep_max_elbow_angle)} deg | "
                        f"Form Score: {self.last_rep_score}%"
                    )
                    self.rep_scores.clear()
                    self.rep_max_elbow_angle = 0.0

                self.stage = "down"
        else:
            self.up_frames = 0
            self.down_frames = 0

        form_metrics = [
            ("Lockout", lockout_status, lockout_color),
            ("Symmetry", symmetry_status, symmetry_color),
        ]

        angle_metrics = [
            ("Avg Elbow", int(elbow_angle)),
            ("Asymmetry", int(asymmetry)),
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
