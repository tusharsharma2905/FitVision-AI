import unittest
from collections import namedtuple

from exercises import (
    create_exercise,
    SquatExercise,
    PushUpExercise,
    LungeExercise,
    BicepCurlExercise,
    ShoulderPressExercise,
)

MockPoint = namedtuple("MockPoint", ["x", "y"])


def generate_mock_landmarks(overrides=None):
    """Generate a 33-element landmark list with default normalized coordinates."""
    # Default upright standing human proportions
    landmarks = [MockPoint(0.5, 0.5) for _ in range(33)]

    # Shoulders
    landmarks[11] = MockPoint(0.40, 0.25)
    landmarks[12] = MockPoint(0.60, 0.25)
    # Elbows
    landmarks[13] = MockPoint(0.38, 0.40)
    landmarks[14] = MockPoint(0.62, 0.40)
    # Wrists
    landmarks[15] = MockPoint(0.38, 0.55)
    landmarks[16] = MockPoint(0.62, 0.55)
    # Hips
    landmarks[23] = MockPoint(0.45, 0.50)
    landmarks[24] = MockPoint(0.55, 0.50)
    # Knees
    landmarks[25] = MockPoint(0.45, 0.70)
    landmarks[26] = MockPoint(0.55, 0.70)
    # Ankles
    landmarks[27] = MockPoint(0.45, 0.90)
    landmarks[28] = MockPoint(0.55, 0.90)

    if overrides:
        for idx, pt in overrides.items():
            landmarks[idx] = pt

    return landmarks


class TestExerciseEngines(unittest.TestCase):
    def test_factory_function(self):
        self.assertIsInstance(create_exercise("squat"), SquatExercise)
        self.assertIsInstance(create_exercise("pushup"), PushUpExercise)
        self.assertIsInstance(create_exercise("lunge"), LungeExercise)
        self.assertIsInstance(create_exercise("bicep_curl"), BicepCurlExercise)
        self.assertIsInstance(create_exercise("shoulder_press"), ShoulderPressExercise)
        self.assertIsInstance(create_exercise(0), SquatExercise)
        self.assertIsInstance(create_exercise(1), PushUpExercise)

    def test_squat_processing(self):
        exercise = SquatExercise()
        # Upright standing pose
        lm_up = generate_mock_landmarks()
        fb = exercise.process(lm_up, 640, 480)
        self.assertEqual(fb.exercise_name, "Squats")
        self.assertEqual(fb.counter, 0)
        self.assertEqual(fb.stage, "up")

        # Deep squat pose (knees flexed outward)
        lm_down = generate_mock_landmarks({
            23: MockPoint(0.45, 0.65),
            24: MockPoint(0.55, 0.65),
            25: MockPoint(0.35, 0.68),
            26: MockPoint(0.65, 0.68),
            27: MockPoint(0.40, 0.85),
            28: MockPoint(0.60, 0.85),
        })

        for _ in range(5):
            fb_down = exercise.process(lm_down, 640, 480)
        self.assertEqual(fb_down.stage, "down")

        for _ in range(5):
            fb_up = exercise.process(lm_up, 640, 480)
        self.assertEqual(fb_up.stage, "up")
        self.assertEqual(fb_up.counter, 1)

    def test_pushup_processing(self):
        exercise = PushUpExercise()
        # Top plank pose (elbows extended at 180 deg)
        lm_top = generate_mock_landmarks({
            11: MockPoint(0.3, 0.3), 12: MockPoint(0.3, 0.3),
            13: MockPoint(0.3, 0.45), 14: MockPoint(0.3, 0.45),
            15: MockPoint(0.3, 0.6), 16: MockPoint(0.3, 0.6),
            23: MockPoint(0.6, 0.35), 24: MockPoint(0.6, 0.35),
            27: MockPoint(0.9, 0.4), 28: MockPoint(0.9, 0.4),
        })
        fb = exercise.process(lm_top, 640, 480)
        self.assertEqual(fb.exercise_name, "Push-ups")
        self.assertEqual(fb.counter, 0)

        # Bottom pushup pose (elbows flexed < 90 deg)
        lm_bottom = generate_mock_landmarks({
            11: MockPoint(0.3, 0.48), 12: MockPoint(0.3, 0.48),
            13: MockPoint(0.2, 0.38), 14: MockPoint(0.2, 0.38),
            15: MockPoint(0.3, 0.5), 16: MockPoint(0.3, 0.5),
            23: MockPoint(0.6, 0.49), 24: MockPoint(0.6, 0.49),
            27: MockPoint(0.9, 0.5), 28: MockPoint(0.9, 0.5),
        })

        for _ in range(4):
            fb_down = exercise.process(lm_bottom, 640, 480)
        self.assertEqual(fb_down.stage, "down")

        for _ in range(4):
            fb_up = exercise.process(lm_top, 640, 480)
        self.assertEqual(fb_up.stage, "up")
        self.assertEqual(fb_up.counter, 1)

    def test_bicep_curl_processing(self):
        exercise = BicepCurlExercise()
        # Start in down/extended position
        lm_extended = generate_mock_landmarks({
            11: MockPoint(0.4, 0.2), 12: MockPoint(0.6, 0.2),
            13: MockPoint(0.4, 0.4), 14: MockPoint(0.6, 0.4),
            15: MockPoint(0.4, 0.6), 16: MockPoint(0.6, 0.6),
        })
        fb = exercise.process(lm_extended, 640, 480)
        self.assertEqual(fb.exercise_name, "Bicep Curls")
        self.assertEqual(fb.stage, "down")

        # Curled up position (wrists near shoulders)
        lm_curled = generate_mock_landmarks({
            11: MockPoint(0.4, 0.2), 12: MockPoint(0.6, 0.2),
            13: MockPoint(0.4, 0.4), 14: MockPoint(0.6, 0.4),
            15: MockPoint(0.39, 0.22), 16: MockPoint(0.59, 0.22),
        })
        for _ in range(4):
            fb_up = exercise.process(lm_curled, 640, 480)
        self.assertEqual(fb_up.stage, "up")

        # Lower back down to extended
        for _ in range(4):
            fb_down = exercise.process(lm_extended, 640, 480)
        self.assertEqual(fb_down.stage, "down")
        self.assertEqual(fb_down.counter, 1)

    def test_shoulder_press_processing(self):
        exercise = ShoulderPressExercise()
        # Bottom position (weights at shoulders, elbows flexed < 90 deg)
        lm_down = generate_mock_landmarks({
            11: MockPoint(0.4, 0.35), 12: MockPoint(0.6, 0.35),
            13: MockPoint(0.3, 0.45), 14: MockPoint(0.7, 0.45),
            15: MockPoint(0.35, 0.32), 16: MockPoint(0.65, 0.32),
        })
        fb = exercise.process(lm_down, 640, 480)
        self.assertEqual(fb.exercise_name, "Shoulder Press")

        # Overhead lockout (wrists overhead, elbows extended > 155 deg)
        lm_overhead = generate_mock_landmarks({
            11: MockPoint(0.4, 0.4), 12: MockPoint(0.6, 0.4),
            13: MockPoint(0.38, 0.25), 14: MockPoint(0.62, 0.25),
            15: MockPoint(0.37, 0.10), 16: MockPoint(0.63, 0.10),
        })

        for _ in range(4):
            fb_up = exercise.process(lm_overhead, 640, 480)
        self.assertEqual(fb_up.stage, "up")

        for _ in range(4):
            fb_down = exercise.process(lm_down, 640, 480)
        self.assertEqual(fb_down.stage, "down")
        self.assertEqual(fb_down.counter, 1)

    def test_exercise_reset(self):
        exercise = SquatExercise()
        exercise.counter = 12
        exercise.stage = "down"
        exercise.reset()
        self.assertEqual(exercise.counter, 0)
        self.assertEqual(exercise.stage, "up")


if __name__ == "__main__":
    unittest.main()
