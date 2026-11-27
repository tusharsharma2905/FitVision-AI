import os
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional


DB_DIR = "database"
DEFAULT_DB_PATH = os.path.join(DB_DIR, "fitvision.db")


def get_db_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Establish and return SQLite database connection with row factory enabled."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH):
    """Initialize database tables for users, workout sessions, and exercise performance records."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            fitness_goal TEXT DEFAULT 'Hypertrophy & Form Optimization',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS workout_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            start_time TIMESTAMP NOT NULL,
            end_time TIMESTAMP NOT NULL,
            duration_seconds INTEGER NOT NULL,
            total_reps INTEGER NOT NULL,
            avg_form_score REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS exercise_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            exercise_name TEXT NOT NULL,
            reps_completed INTEGER NOT NULL,
            avg_form_score REAL NOT NULL,
            best_form_score REAL NOT NULL,
            primary_defect TEXT DEFAULT 'None',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES workout_sessions(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS routines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            description TEXT,
            category TEXT DEFAULT 'Full Body',
            estimated_minutes INTEGER DEFAULT 15,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS routine_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            routine_id INTEGER NOT NULL,
            step_order INTEGER NOT NULL,
            exercise_name TEXT NOT NULL,
            target_sets INTEGER NOT NULL DEFAULT 3,
            target_reps INTEGER NOT NULL DEFAULT 10,
            rest_seconds INTEGER NOT NULL DEFAULT 45,
            FOREIGN KEY (routine_id) REFERENCES routines(id) ON DELETE CASCADE
        );
    """)

    conn.commit()
    conn.close()

    seed_default_routines(db_path)


def seed_default_routines(db_path: str = DEFAULT_DB_PATH):
    """Populate default guided exercise programs if routines table is empty."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM routines")
    count = cursor.fetchone()[0]

    if count == 0:
        default_programs = [
            {
                "name": "Full Body Hypertrophy",
                "description": "Comprehensive balanced muscle stimulation targeting all major kinetic chains.",
                "category": "Full Body",
                "estimated_minutes": 20,
                "items": [
                    {"step_order": 1, "exercise_name": "squat", "target_sets": 3, "target_reps": 10, "rest_seconds": 45},
                    {"step_order": 2, "exercise_name": "pushup", "target_sets": 3, "target_reps": 12, "rest_seconds": 45},
                    {"step_order": 3, "exercise_name": "lunge", "target_sets": 3, "target_reps": 10, "rest_seconds": 45},
                    {"step_order": 4, "exercise_name": "bicep_curl", "target_sets": 3, "target_reps": 12, "rest_seconds": 30},
                    {"step_order": 5, "exercise_name": "shoulder_press", "target_sets": 3, "target_reps": 10, "rest_seconds": 45},
                ],
            },
            {
                "name": "Leg & Core Blitz",
                "description": "High-intensity quad, hamstring, and glute volume with knee alignment tracking.",
                "category": "Lower Body",
                "estimated_minutes": 15,
                "items": [
                    {"step_order": 1, "exercise_name": "squat", "target_sets": 4, "target_reps": 12, "rest_seconds": 45},
                    {"step_order": 2, "exercise_name": "lunge", "target_sets": 3, "target_reps": 10, "rest_seconds": 45},
                    {"step_order": 3, "exercise_name": "squat", "target_sets": 2, "target_reps": 15, "rest_seconds": 30},
                ],
            },
            {
                "name": "Upper Body Sculpt",
                "description": "Chest, shoulder stability, and bicep hypertrophy program with elbow tracking.",
                "category": "Upper Body",
                "estimated_minutes": 15,
                "items": [
                    {"step_order": 1, "exercise_name": "pushup", "target_sets": 4, "target_reps": 12, "rest_seconds": 45},
                    {"step_order": 2, "exercise_name": "shoulder_press", "target_sets": 3, "target_reps": 10, "rest_seconds": 45},
                    {"step_order": 3, "exercise_name": "bicep_curl", "target_sets": 3, "target_reps": 12, "rest_seconds": 30},
                ],
            },
            {
                "name": "Quick 10-Min Form Primer",
                "description": "Rapid movement calibration routine to refine joint kinematics and posture.",
                "category": "Mobility & Primer",
                "estimated_minutes": 10,
                "items": [
                    {"step_order": 1, "exercise_name": "squat", "target_sets": 2, "target_reps": 8, "rest_seconds": 30},
                    {"step_order": 2, "exercise_name": "pushup", "target_sets": 2, "target_reps": 8, "rest_seconds": 30},
                    {"step_order": 3, "exercise_name": "bicep_curl", "target_sets": 2, "target_reps": 10, "rest_seconds": 30},
                ],
            },
        ]

        for prog in default_programs:
            cursor.execute(
                "INSERT INTO routines (name, description, category, estimated_minutes) VALUES (?, ?, ?, ?)",
                (prog["name"], prog["description"], prog["category"], prog["estimated_minutes"]),
            )
            r_id = cursor.lastrowid
            for item in prog["items"]:
                cursor.execute(
                    """
                    INSERT INTO routine_items (routine_id, step_order, exercise_name, target_sets, target_reps, rest_seconds)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (r_id, item["step_order"], item["exercise_name"], item["target_sets"], item["target_reps"], item["rest_seconds"]),
                )

        conn.commit()
    conn.close()


def get_or_create_user(username: str = "Athlete", goal: str = "Form Optimization", db_path: str = DEFAULT_DB_PATH) -> int:
    """Retrieve existing user ID or create a new user profile."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    if row:
        user_id = row["id"]
    else:
        cursor.execute("INSERT INTO users (username, fitness_goal) VALUES (?, ?)", (username, goal))
        conn.commit()
        user_id = cursor.lastrowid

    conn.close()
    return user_id


def log_workout_session(
    user_id: int,
    start_time: datetime,
    end_time: datetime,
    exercise_data: List[Dict[str, Any]],
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[int]:
    """
    Save completed workout session and individual exercise records to SQLite.
    """
    if not exercise_data:
        return None

    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    duration_secs = int((end_time - start_time).total_seconds())
    total_reps = sum(item.get("reps", 0) for item in exercise_data)
    form_scores = [item.get("avg_form_score", 100) for item in exercise_data if item.get("reps", 0) > 0]
    avg_score = round(sum(form_scores) / len(form_scores), 1) if form_scores else 100.0

    cursor.execute(
        """
        INSERT INTO workout_sessions (user_id, start_time, end_time, duration_seconds, total_reps, avg_form_score)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, start_time.isoformat(), end_time.isoformat(), duration_secs, total_reps, avg_score),
    )
    session_id = cursor.lastrowid

    for item in exercise_data:
        if item.get("reps", 0) > 0:
            cursor.execute(
                """
                INSERT INTO exercise_records (session_id, exercise_name, reps_completed, avg_form_score, best_form_score, primary_defect)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    item.get("name", "Unknown").lower(),
                    item.get("reps", 0),
                    item.get("avg_form_score", 100.0),
                    item.get("best_form_score", 100.0),
                    item.get("primary_defect", "None"),
                ),
            )

    conn.commit()
    conn.close()
    print(f"[FitVision DB] Successfully logged workout session #{session_id} ({total_reps} reps, Form: {avg_score}%)")
    return session_id


def get_user_history(user_id: int, db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve chronologically ordered session history with aggregated metrics."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id, start_time, end_time, duration_seconds, total_reps, avg_form_score
        FROM workout_sessions
        WHERE user_id = ?
        ORDER BY start_time DESC
        """,
        (user_id,),
    )
    rows = cursor.fetchall()
    sessions = [dict(r) for r in rows]
    conn.close()
    return sessions


def get_analytics_summary(user_id: int, db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """
    Generate aggregated workout statistics and defect patterns for dashboard reporting.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    try:
        cursor.execute(
            """
            SELECT 
                COUNT(id) as total_sessions,
                COALESCE(SUM(total_reps), 0) as lifetime_reps,
                COALESCE(AVG(avg_form_score), 0.0) as overall_form_avg,
                COALESCE(SUM(duration_seconds), 0) as lifetime_duration_seconds
            FROM workout_sessions
            WHERE user_id = ?
            """,
            (user_id,),
        )
        overall = dict(cursor.fetchone())

        # Exercise volume breakdown
        cursor.execute(
            """
            SELECT exercise_name, SUM(reps_completed) as total_reps, AVG(exercise_records.avg_form_score) as avg_score
            FROM exercise_records
            JOIN workout_sessions ON exercise_records.session_id = workout_sessions.id
            WHERE workout_sessions.user_id = ?
            GROUP BY exercise_name
            """,
            (user_id,),
        )
        exercise_breakdown = [dict(r) for r in cursor.fetchall()]

        # Defect patterns
        cursor.execute(
            """
            SELECT primary_defect, COUNT(exercise_records.id) as occurrences
            FROM exercise_records
            JOIN workout_sessions ON exercise_records.session_id = workout_sessions.id
            WHERE workout_sessions.user_id = ? AND primary_defect != 'None'
            GROUP BY primary_defect
            ORDER BY occurrences DESC
            """,
            (user_id,),
        )
        defects = [dict(r) for r in cursor.fetchall()]

        return {
            "overall": overall,
            "exercise_breakdown": exercise_breakdown,
            "frequent_defects": defects,
        }
    finally:
        conn.close()


def get_ai_coaching_insights(user_id: int, db_path: str = DEFAULT_DB_PATH) -> List[str]:
    """
    Generate personalized form coach recommendations based on historical exercise defects.
    """
    analytics = get_analytics_summary(user_id, db_path)
    insights = []
    defects = analytics.get("frequent_defects", [])

    if not defects:
        insights.append("Great technique! No persistent form defects flagged across your workout history.")
    else:
        for d in defects[:3]:
            defect_name = d["primary_defect"]
            cnt = d["occurrences"]
            if "valgus" in defect_name.lower():
                insights.append(f"Knee Valgus flagged in {cnt} sets. Focus on glute activation: try banded monster walks and cue pushing your knees out over your pinky toes.")
            elif "lean" in defect_name.lower():
                insights.append(f"Excessive forward torso lean flagged in {cnt} sets. Work on ankle dorsiflexion and thoracic extension; cue keeping chest tall.")
            elif "depth" in defect_name.lower():
                insights.append(f"Insufficient depth recorded in {cnt} sets. Practice box squats to safely drill parallel or sub-parallel joint flexion.")
            elif "swing" in defect_name.lower():
                insights.append(f"Elbow swing flagged in {cnt} bicep curl sets. Pin your elbows strictly to your ribcage and lighten load by 10% to eliminate momentum.")

    return insights


def get_all_routines(db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve all available guided workout programs with their individual exercise steps."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    try:
        cursor.execute("SELECT * FROM routines ORDER BY id ASC")
        routine_rows = [dict(r) for r in cursor.fetchall()]

        for r in routine_rows:
            cursor.execute(
                """
                SELECT id, step_order, exercise_name, target_sets, target_reps, rest_seconds
                FROM routine_items
                WHERE routine_id = ?
                ORDER BY step_order ASC
                """,
                (r["id"],),
            )
            r["items"] = [dict(item) for item in cursor.fetchall()]

        return routine_rows
    finally:
        conn.close()


def get_routine_by_id(routine_id: int, db_path: str = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieve a single guided workout routine with ordered exercises."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    try:
        cursor.execute("SELECT * FROM routines WHERE id = ?", (routine_id,))
        row = cursor.fetchone()
        if not row:
            return None
        routine = dict(row)
        cursor.execute(
            """
            SELECT id, step_order, exercise_name, target_sets, target_reps, rest_seconds
            FROM routine_items
            WHERE routine_id = ?
            ORDER BY step_order ASC
            """,
            (routine_id,),
        )
        routine["items"] = [dict(item) for item in cursor.fetchall()]
        return routine
    finally:
        conn.close()


def calculate_user_streak_and_achievements(user_id: int, db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """
    Calculate workout consistency streaks, weekly compliance, and milestone achievements.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    try:
        # Retrieve all distinct workout dates in ascending order
        cursor.execute(
            """
            SELECT DISTINCT substr(start_time, 1, 10) as workout_date
            FROM workout_sessions
            WHERE user_id = ?
            ORDER BY workout_date ASC
            """,
            (user_id,),
        )
        date_rows = [r["workout_date"] for r in cursor.fetchall()]

        dates = []
        for d_str in date_rows:
            try:
                clean_d = d_str.split("T")[0]
                dates.append(datetime.strptime(clean_d, "%Y-%m-%d").date())
            except Exception:
                continue

        dates = sorted(list(set(dates)))
        today = datetime.now().date()

        current_streak = 0
        longest_streak = 0

        if dates:
            last_date = dates[-1]
            if last_date == today or last_date == today - timedelta(days=1):
                streak_count = 1
                curr = last_date
                for prev in reversed(dates[:-1]):
                    if prev == curr - timedelta(days=1):
                        streak_count += 1
                        curr = prev
                    else:
                        break
                current_streak = streak_count
            else:
                current_streak = 0

            longest = 1
            running = 1
            for i in range(1, len(dates)):
                if dates[i] == dates[i-1] + timedelta(days=1):
                    running += 1
                    longest = max(longest, running)
                else:
                    running = 1
            longest_streak = max(longest_streak, longest)

        start_of_week = today - timedelta(days=today.weekday())
        this_week_workouts = sum(1 for d in dates if d >= start_of_week)

        summary = get_analytics_summary(user_id, db_path)
        ov = summary.get("overall", {})
        total_sessions = ov.get("total_sessions", 0)
        lifetime_reps = ov.get("lifetime_reps", 0)
        overall_form = ov.get("overall_form_avg", 0.0)

        achievements = [
            {
                "id": "first_rep",
                "badge": "🥉",
                "title": "First Step",
                "desc": "Complete your first recorded workout session.",
                "unlocked": total_sessions >= 1,
            },
            {
                "id": "century_club",
                "badge": "🥈",
                "title": "Century Club",
                "desc": "Accumulate 100+ lifetime repetitions across exercises.",
                "unlocked": lifetime_reps >= 100,
            },
            {
                "id": "streak_warrior",
                "badge": "⚡",
                "title": "Streak Warrior",
                "desc": "Maintain a 3-day consecutive workout streak.",
                "unlocked": longest_streak >= 3,
            },
            {
                "id": "form_perfectionist",
                "badge": "💎",
                "title": "Form Master",
                "desc": "Achieve a lifetime average form score of 90% or higher.",
                "unlocked": total_sessions >= 2 and overall_form >= 90.0,
            },
            {
                "id": "iron_athlete",
                "badge": "🥇",
                "title": "Iron Athlete",
                "desc": "Reach 500+ lifetime repetitions.",
                "unlocked": lifetime_reps >= 500,
            },
        ]

        return {
            "current_streak": current_streak,
            "longest_streak": longest_streak,
            "total_active_days": len(dates),
            "this_week_workouts": this_week_workouts,
            "weekly_goal": 4,
            "achievements": achievements,
            "unlocked_count": sum(1 for a in achievements if a["unlocked"]),
            "total_achievements": len(achievements),
        }
    finally:
        conn.close()
