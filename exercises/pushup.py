from exercises.base import BaseExercise, ExerciseFeedback
from utils import calculate_angle


class PushUpExercise(BaseExercise):
    """
    Push-up repetition counter and form analysis engine.
    Analyzes elbow flexion depth and shoulder-hip-ankle plank alignment.
    """

    DOWN_THRESHOLD = 95
    UP_THRESHOLD = 155
    REQUIRED_DOWN_FRAMES = 4
    REQUIRED_UP_FRAMES = 4

    def __init__(self):
        super().__init__(name="Push-ups")
        self.rep_min_elbow_angle = 180.0

    def reset(self):
        super().reset()
        self.rep_min_elbow_angle = 180.0

    def process(self, landmarks, w: int, h: int) -> ExerciseFeedback:
        # Landmarks: Shoulders (11, 12), Elbows (13, 14), Wrists (15, 16), Hips (23, 24), Ankles (27, 28)
        ls = self.get_pt(landmarks[11], w, h)
        rs = self.get_pt(landmarks[12], w, h)
        le = self.get_pt(landmarks[13], w, h)
        re = self.get_pt(landmarks[14], w, h)
        lw = self.get_pt(landmarks[15], w, h)
        rw = self.get_pt(landmarks[16], w, h)
        lh = self.get_pt(landmarks[23], w, h)
        rh = self.get_pt(landmarks[24], w, h)
        la = self.get_pt(landmarks[27], w, h)
        ra = self.get_pt(landmarks[28], w, h)

        # 1. Elbow flexion angles
        left_elbow_angle = calculate_angle(ls, le, lw)
        right_elbow_angle = calculate_angle(rs, re, rw)
        elbow_angle = (left_elbow_angle + right_elbow_angle) / 2.0

        # 2. Body plank alignment (Shoulder - Hip - Ankle)
        left_plank = calculate_angle(ls, lh, la)
        right_plank = calculate_angle(rs, rh, ra)
        plank_angle = (left_plank + right_plank) / 2.0

        # 3. Form evaluation
        if elbow_angle < 90:
            depth_status, depth_score, depth_color = "Full Depth", 100, (0, 255, 0)
        elif elbow_angle <= 110:
            depth_status, depth_score, depth_color = "Half Rep", 70, (0, 255, 255)
        else:
            depth_status, depth_score, depth_color = "Go Lower", 40, (0, 140, 255)

        if plank_angle >= 155:
            plank_status, plank_score, plank_color = "Solid Plank", 100, (0, 255, 0)
        elif plank_angle >= 140:
            plank_status, plank_score, plank_color = "Slight Sag/Arch", 65, (0, 255, 255)
        else:
            plank_status, plank_score, plank_color = "Sagging Hips", 35, (0, 0, 255)

        self.live_form_score = int(0.60 * depth_score + 0.40 * plank_score)

        if self.live_form_score >= 80:
            skeleton_color = (0, 255, 0)
        elif self.live_form_score >= 60:
            skeleton_color = (0, 255, 255)
        else:
            skeleton_color = (0, 70, 255)

        # Guidance message
        if plank_status == "Sagging Hips":
            feedback_msg = "Engage core, do not let hips sag"
        elif depth_status == "Go Lower" and self.stage == "down":
            feedback_msg = "Lower chest closer to ground"
        elif self.stage == "down":
            feedback_msg = "Great depth! Push back to plank"
        else:
            feedback_msg = "Ready in plank. Lower chest smoothly"

        # 4. Repetition state machine
        if elbow_angle < self.DOWN_THRESHOLD:
            self.down_frames += 1
            self.up_frames = 0
            if self.down_frames >= self.REQUIRED_DOWN_FRAMES:
                self.stage = "down"

            self.rep_scores.append(self.live_form_score)
            if elbow_angle < self.rep_min_elbow_angle:
                self.rep_min_elbow_angle = elbow_angle

        elif elbow_angle > self.UP_THRESHOLD:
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
                        f"[FitVision AI] PUSH-UP #{self.counter} COMPLETED | "
                        f"Min Elbow: {int(self.rep_min_elbow_angle)} deg | "
                        f"Form Score: {self.last_rep_score}%"
                    )
                    self.rep_scores.clear()
                    self.rep_min_elbow_angle = 180.0

                self.stage = "up"
        else:
            self.down_frames = 0
            self.up_frames = 0

        form_metrics = [
            ("Depth", depth_status, depth_color),
            ("Plank", plank_status, plank_color),
        ]

        angle_metrics = [
            ("Elbow Angle", int(elbow_angle)),
            ("Plank Line", int(plank_angle)),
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
