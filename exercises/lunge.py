from exercises.base import BaseExercise, ExerciseFeedback
from utils import calculate_angle, calculate_torso_angle


class LungeExercise(BaseExercise):
    """
    Lunge repetition counter and form analysis engine.
    Analyzes unilateral knee flexion depth and upright torso posture during split-stance lunges.
    """

    DOWN_THRESHOLD = 105
    UP_THRESHOLD = 155
    REQUIRED_DOWN_FRAMES = 4
    REQUIRED_UP_FRAMES = 4

    def __init__(self):
        super().__init__(name="Lunges")
        self.rep_min_knee_angle = 180.0

    def reset(self):
        super().reset()
        self.rep_min_knee_angle = 180.0

    def process(self, landmarks, w: int, h: int) -> ExerciseFeedback:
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

        # The working (lead) leg flexes the most
        active_knee_angle = min(left_knee_angle, right_knee_angle)
        torso_angle = calculate_torso_angle(ls, rs, lh, rh)

        # 2. Form analysis
        if active_knee_angle < 95:
            depth_status, depth_score, depth_color = "Deep Lunge", 100, (0, 255, 0)
        elif active_knee_angle <= 110:
            depth_status, depth_score, depth_color = "Good Depth", 90, (0, 255, 0)
        elif active_knee_angle <= 130:
            depth_status, depth_score, depth_color = "Go Lower", 60, (0, 255, 255)
        else:
            depth_status, depth_score, depth_color = "Too High", 40, (0, 140, 255)

        if torso_angle < 25:
            posture_status, posture_score, posture_color = "Upright Torso", 100, (0, 255, 0)
        elif torso_angle < 40:
            posture_status, posture_score, posture_color = "Slight Lean", 70, (0, 255, 255)
        else:
            posture_status, posture_score, posture_color = "Too Much Lean", 40, (0, 0, 255)

        self.live_form_score = int(0.60 * depth_score + 0.40 * posture_score)

        if self.live_form_score >= 80:
            skeleton_color = (0, 255, 0)
        elif self.live_form_score >= 60:
            skeleton_color = (0, 255, 255)
        else:
            skeleton_color = (0, 70, 255)

        # Guidance message
        if posture_status == "Too Much Lean":
            feedback_msg = "Keep shoulders stacked above hips"
        elif depth_status in ("Go Lower", "Too High") and self.stage == "down":
            feedback_msg = "Drop back knee closer to the floor"
        elif self.stage == "down":
            feedback_msg = "Good depth! Drive through front heel"
        else:
            feedback_msg = "Step forward into lunge"

        # 3. Repetition state machine
        if active_knee_angle < self.DOWN_THRESHOLD:
            self.down_frames += 1
            self.up_frames = 0
            if self.down_frames >= self.REQUIRED_DOWN_FRAMES:
                self.stage = "down"

            self.rep_scores.append(self.live_form_score)
            if active_knee_angle < self.rep_min_knee_angle:
                self.rep_min_knee_angle = active_knee_angle

        elif active_knee_angle > self.UP_THRESHOLD:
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
                        f"[FitVision AI] LUNGE #{self.counter} COMPLETED | "
                        f"Active Knee: {int(self.rep_min_knee_angle)} deg | "
                        f"Form Score: {self.last_rep_score}%"
                    )
                    self.rep_scores.clear()
                    self.rep_min_knee_angle = 180.0

                self.stage = "up"
        else:
            self.down_frames = 0
            self.up_frames = 0

        form_metrics = [
            ("Depth", depth_status, depth_color),
            ("Posture", posture_status, posture_color),
        ]

        angle_metrics = [
            ("Active Knee", int(active_knee_angle)),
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
