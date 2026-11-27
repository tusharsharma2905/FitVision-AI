import os
import tempfile
import unittest
from datetime import datetime, timedelta

from database.db import (
    init_db,
    get_or_create_user,
    log_workout_session,
    get_user_history,
    get_analytics_summary,
    get_ai_coaching_insights,
    get_all_routines,
    get_routine_by_id,
    calculate_user_streak_and_achievements,
)


class TestDashboardDB(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        self.temp_file.close()
        init_db(self.db_path)

    def tearDown(self):
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_user_creation_and_retrieval(self):
        uid1 = get_or_create_user("JohnDoe", "Strength", db_path=self.db_path)
        uid2 = get_or_create_user("JohnDoe", db_path=self.db_path)
        self.assertEqual(uid1, uid2)

    def test_session_logging_and_history(self):
        uid = get_or_create_user("Athlete1", db_path=self.db_path)
        t_start = datetime.now() - timedelta(minutes=25)
        t_end = datetime.now()

        exercise_data = [
            {
                "name": "squat",
                "reps": 15,
                "avg_form_score": 92.5,
                "best_form_score": 98.0,
                "primary_defect": "None",
            },
            {
                "name": "pushup",
                "reps": 20,
                "avg_form_score": 85.0,
                "best_form_score": 90.0,
                "primary_defect": "Sagging Hips",
            },
        ]

        session_id = log_workout_session(uid, t_start, t_end, exercise_data, db_path=self.db_path)
        self.assertIsNotNone(session_id)

        history = get_user_history(uid, db_path=self.db_path)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["total_reps"], 35)
        self.assertAlmostEqual(history[0]["avg_form_score"], 88.8, places=1)

    def test_analytics_and_coaching_insights(self):
        uid = get_or_create_user("Athlete2", db_path=self.db_path)
        t_start = datetime.now() - timedelta(minutes=10)
        t_end = datetime.now()

        exercise_data = [
            {
                "name": "squat",
                "reps": 12,
                "avg_form_score": 68.0,
                "best_form_score": 75.0,
                "primary_defect": "Knee Valgus",
            }
        ]
        log_workout_session(uid, t_start, t_end, exercise_data, db_path=self.db_path)

        analytics = get_analytics_summary(uid, db_path=self.db_path)
        self.assertEqual(analytics["overall"]["total_sessions"], 1)
        self.assertEqual(analytics["overall"]["lifetime_reps"], 12)

        insights = get_ai_coaching_insights(uid, db_path=self.db_path)
        self.assertTrue(any("valgus" in i.lower() for i in insights))

    def test_default_routines_seeding_and_retrieval(self):
        routines = get_all_routines(db_path=self.db_path)
        self.assertGreaterEqual(len(routines), 4)

        first_routine = get_routine_by_id(routines[0]["id"], db_path=self.db_path)
        self.assertIsNotNone(first_routine)
        self.assertIn("items", first_routine)
        self.assertGreaterEqual(len(first_routine["items"]), 3)
        self.assertEqual(first_routine["items"][0]["step_order"], 1)

    def test_streak_and_achievements_calculation(self):
        uid = get_or_create_user("StreakUser", db_path=self.db_path)
        now = datetime.now()

        # Simulate 3 consecutive daily workouts
        for days_ago in (2, 1, 0):
            t_start = now - timedelta(days=days_ago, minutes=30)
            t_end = now - timedelta(days=days_ago)
            log_workout_session(
                uid,
                t_start,
                t_end,
                [{"name": "squat", "reps": 35, "avg_form_score": 94.0, "best_form_score": 96.0}],
                db_path=self.db_path,
            )

        streak_data = calculate_user_streak_and_achievements(uid, db_path=self.db_path)
        self.assertEqual(streak_data["current_streak"], 3)
        self.assertEqual(streak_data["longest_streak"], 3)
        self.assertEqual(streak_data["total_active_days"], 3)
        self.assertGreaterEqual(streak_data["unlocked_count"], 3)  # First step, Century club (105 reps), Streak warrior (3 days)


if __name__ == "__main__":
    unittest.main()
