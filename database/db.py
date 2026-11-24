import os
import sqlite3
from datetime import datetime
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
    """)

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
