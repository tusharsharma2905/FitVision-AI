from exercises.base import BaseExercise, ExerciseFeedback
from utils import calculate_angle, calculate_torso_angle


class BicepCurlExercise(BaseExercise):
    """
    Bicep Curl repetition counter and form analysis engine.
    Analyzes elbow flexion ROM, full extension, and upper arm swing stability.
    """

    CURL_THRESHOLD = 50       # Peak contraction angle (degrees)
    EXTEND_THRESHOLD = 150    # Full extension angle (degrees)
    REQUIRED_CURL_FRAMES = 4
    REQUIRED_EXTEND_FRAMES = 4

    def __init__(self):
        super().__init__(name="Bicep Curls")
        self.stage = "down"  # Starts in extended position
        self.curl_frames = 0
        self.extend_frames = 0
        self.rep_min_elbow_angle = 180.0

    def reset(self):
        super().reset()
        self.stage = "down"
        self.curl_frames = 0
        self.extend_frames = 0
        self.rep_min_elbow_angle = 180.0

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

        # Active arm (or average of bilateral curl)
        elbow_angle = min(left_elbow_angle, right_elbow_angle)

        # Upper arm swing angle (Hip - Shoulder - Elbow)
        left_arm_swing = calculate_angle(lh, ls, le)
        right_arm_swing = calculate_angle(rh, rs, re)
        arm_swing = max(left_arm_swing, right_arm_swing)

        torso_angle = calculate_torso_angle(ls, rs, lh, rh)

        # 2. Form analysis
        if elbow_angle < 50:
            curl_status, curl_score, curl_color = "Full Squeeze", 100, (0, 255, 0)
        elif elbow_angle <= 75:
            curl_status, curl_score, curl_color = "Partial Curl", 70, (0, 255, 255)
        else:
            curl_status, curl_score, curl_color = "Curl Higher", 45, (0, 140, 255)

        if arm_swing < 30:
            stability_status, stability_score, stability_color = "Stable Elbows", 100, (0, 255, 0)
        elif arm_swing < 45:
            stability_status, stability_score, stability_color = "Slight Swing", 65, (0, 255, 255)
        else:
            stability_status, stability_score, stability_color = "Don't Swing", 35, (0, 0, 255)

        self.live_form_score = int(0.60 * curl_score + 0.40 * stability_score)

        if self.live_form_score >= 80:
            skeleton_color = (0, 255, 0)
        elif self.live_form_score >= 60:
            skeleton_color = (0, 255, 255)
        else:
            skeleton_color = (0, 70, 255)

        # Guidance message
        if stability_status == "Don't Swing":
            feedback_msg = "Keep upper arms pinned to your sides"
        elif torso_angle > 25:
            feedback_msg = "Stand tall, do not lean back to swing"
        elif self.stage == "up":
            feedback_msg = "Good squeeze! Lower slowly for full ROM"
        else:
            feedback_msg = "Curl upward towards shoulders"

        # 3. Repetition state machine
        # Transition: Down (extended) -> Up (curled) -> Down (extended) increments rep
        if elbow_angle < self.CURL_THRESHOLD:
            self.curl_frames += 1
            self.extend_frames = 0
            if self.curl_frames >= self.REQUIRED_CURL_FRAMES:
                self.stage = "up"

            self.rep_scores.append(self.live_form_score)
            if elbow_angle < self.rep_min_elbow_angle:
                self.rep_min_elbow_angle = elbow_angle

        elif elbow_angle > self.EXTEND_THRESHOLD:
            self.extend_frames += 1
            self.curl_frames = 0
            if self.extend_frames >= self.REQUIRED_EXTEND_FRAMES:
                if self.stage == "up":
                    self.counter += 1
                    if self.rep_scores:
                        self.last_rep_score = int(sum(self.rep_scores) / len(self.rep_scores))
                    else:
                        self.last_rep_score = self.live_form_score

                    print(
                        f"[FitVision AI] BICEP CURL #{self.counter} COMPLETED | "
                        f"Peak Flexion: {int(self.rep_min_elbow_angle)} deg | "
                        f"Form Score: {self.last_rep_score}%"
                    )
                    self.rep_scores.clear()
                    self.rep_min_knee_angle = 180.0

                self.stage = "down"
        else:
            self.curl_frames = 0
            self.extend_frames = 0

        form_metrics = [
            ("Contraction", curl_status, curl_color),
            ("Elbows", stability_status, stability_color),
        ]

        angle_metrics = [
            ("Elbow Angle", int(elbow_angle)),
            ("Elbow Swing", int(arm_swing)),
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
