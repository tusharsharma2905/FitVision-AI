/**
 * FitVision AI - Browser LocalStorage Persistence, Routines, Streaks, Analytics & CSV Export
 */

const STORAGE_KEY = "fitvision_ai_sessions_v1";

export const DEFAULT_ROUTINES = [
    {
        id: 1,
        name: "Full Body Hypertrophy",
        description: "Comprehensive balanced muscle stimulation targeting all major kinetic chains.",
        estimated_minutes: 20,
        items: [
            { step_order: 1, exercise_name: "squat", target_sets: 3, target_reps: 10, rest_seconds: 45 },
            { step_order: 2, exercise_name: "pushup", target_sets: 3, target_reps: 12, rest_seconds: 45 },
            { step_order: 3, exercise_name: "lunge", target_sets: 3, target_reps: 10, rest_seconds: 45 },
            { step_order: 4, exercise_name: "bicep_curl", target_sets: 3, target_reps: 12, rest_seconds: 30 },
            { step_order: 5, exercise_name: "shoulder_press", target_sets: 3, target_reps: 10, rest_seconds: 45 },
        ],
    },
    {
        id: 2,
        name: "Leg & Core Blitz",
        description: "High-intensity quad, hamstring, and glute volume with knee alignment tracking.",
        estimated_minutes: 15,
        items: [
            { step_order: 1, exercise_name: "squat", target_sets: 4, target_reps: 12, rest_seconds: 45 },
            { step_order: 2, exercise_name: "lunge", target_sets: 3, target_reps: 10, rest_seconds: 45 },
            { step_order: 3, exercise_name: "squat", target_sets: 2, target_reps: 15, rest_seconds: 30 },
        ],
    },
    {
        id: 3,
        name: "Upper Body Sculpt",
        description: "Chest, shoulder stability, and bicep hypertrophy program with elbow tracking.",
        estimated_minutes: 15,
        items: [
            { step_order: 1, exercise_name: "pushup", target_sets: 4, target_reps: 12, rest_seconds: 45 },
            { step_order: 2, exercise_name: "shoulder_press", target_sets: 3, target_reps: 10, rest_seconds: 45 },
            { step_order: 3, exercise_name: "bicep_curl", target_sets: 3, target_reps: 12, rest_seconds: 30 },
        ],
    },
    {
        id: 4,
        name: "Quick 10-Min Form Primer",
        description: "Rapid movement calibration routine to refine joint kinematics and posture.",
        estimated_minutes: 10,
        items: [
            { step_order: 1, exercise_name: "squat", target_sets: 2, target_reps: 8, rest_seconds: 30 },
            { step_order: 2, exercise_name: "pushup", target_sets: 2, target_reps: 8, rest_seconds: 30 },
            { step_order: 3, exercise_name: "bicep_curl", target_sets: 2, target_reps: 10, rest_seconds: 30 },
        ],
    },
];

export function loadSessions() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        return raw ? JSON.parse(raw) : [];
    } catch {
        return [];
    }
}

export function saveWorkoutSession(sessionRecord) {
    const sessions = loadSessions();
    const nextId = sessions.length ? Math.max(...sessions.map((s) => s.id)) + 1 : 1;
    const entry = {
        id: nextId,
        start_time: sessionRecord.start_time || new Date().toISOString(),
        duration_seconds: Math.max(1, Math.round(sessionRecord.duration_seconds || 1)),
        total_reps: sessionRecord.total_reps,
        avg_form_score: sessionRecord.avg_form_score,
        sets: sessionRecord.sets || [],
    };
    sessions.unshift(entry);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    return entry;
}

function dayDiff(dateA, dateB) {
    const ms = 24 * 60 * 60 * 1000;
    const a = new Date(dateA.getFullYear(), dateA.getMonth(), dateA.getDate());
    const b = new Date(dateB.getFullYear(), dateB.getMonth(), dateB.getDate());
    return Math.round((a - b) / ms);
}

export function getAnalyticsSummary() {
    const sessions = loadSessions();
    const total_sessions = sessions.length;
    const lifetime_reps = sessions.reduce((acc, s) => acc + (s.total_reps || 0), 0);
    const lifetime_duration_seconds = sessions.reduce((acc, s) => acc + (s.duration_seconds || 0), 0);
    const overall_form_avg = total_sessions
        ? sessions.reduce((acc, s) => acc + (s.avg_form_score || 100), 0) / total_sessions
        : 100.0;

    // Exercise breakdown & defect frequencies
    const exMap = {};
    const defectMap = {};
    for (const s of sessions) {
        for (const st of s.sets || []) {
            exMap[st.exercise_name] = (exMap[st.exercise_name] || 0) + (st.reps || 0);
            if (st.primary_defect) {
                defectMap[st.primary_defect] = (defectMap[st.primary_defect] || 0) + 1;
            }
        }
    }
    const exercise_breakdown = Object.entries(exMap).map(([exercise_name, total_reps]) => ({
        exercise_name,
        total_reps,
    }));

    // Streaks
    const uniqueDayStrings = [...new Set(sessions.map((s) => (s.start_time || "").slice(0, 10)).filter(Boolean))].sort();
    const dates = uniqueDayStrings.map((d) => {
        const [y, m, day] = d.split("-").map(Number);
        return new Date(y, m - 1, day);
    });

    const today = new Date();
    let longest_streak = 0;
    let run = 0;
    for (let i = 0; i < dates.length; i++) {
        if (i === 0 || dayDiff(dates[i], dates[i - 1]) === 1) {
            run += 1;
        } else {
            run = 1;
        }
        if (run > longest_streak) longest_streak = run;
    }

    let current_streak = 0;
    if (dates.length > 0) {
        const lastDate = dates[dates.length - 1];
        if (dayDiff(today, lastDate) <= 1) {
            current_streak = 1;
            for (let i = dates.length - 1; i > 0; i--) {
                if (dayDiff(dates[i], dates[i - 1]) === 1) current_streak += 1;
                else break;
            }
        }
    }

    const weekStart = new Date(today.getFullYear(), today.getMonth(), today.getDate() - 6);
    const this_week_workouts = sessions.filter((s) => {
        const dStr = (s.start_time || "").slice(0, 10);
        if (!dStr) return false;
        const [y, m, day] = dStr.split("-").map(Number);
        return new Date(y, m - 1, day) >= weekStart;
    }).length;

    const achievements = [
        { id: "first_rep", badge: "🥉", title: "First Step", desc: "Complete your first recorded workout session.", unlocked: total_sessions >= 1 },
        { id: "century_club", badge: "🥈", title: "Century Club", desc: "Accumulate 100+ lifetime repetitions across exercises.", unlocked: lifetime_reps >= 100 },
        { id: "streak_warrior", badge: "⚡", title: "Streak Warrior", desc: "Maintain a 3-day consecutive workout streak.", unlocked: longest_streak >= 3 },
        { id: "form_perfectionist", badge: "💎", title: "Form Master", desc: "Achieve a lifetime average form score of 90% or higher.", unlocked: total_sessions >= 2 && overall_form_avg >= 90.0 },
        { id: "iron_athlete", badge: "🥇", title: "Iron Athlete", desc: "Reach 500+ lifetime repetitions.", unlocked: lifetime_reps >= 500 },
    ];

    // Coaching Insights
    const insights = [];
    const sortedDefects = Object.entries(defectMap).sort((a, b) => b[1] - a[1]);
    if (sortedDefects.length === 0) {
        insights.push("Great technique! No persistent form defects flagged across your workout history.");
    } else {
        for (const [defect, cnt] of sortedDefects.slice(0, 3)) {
            const dl = defect.toLowerCase();
            if (dl.includes("valgus")) {
                insights.push(`Knee Valgus flagged in ${cnt} sets. Focus on glute activation: try banded monster walks and cue pushing your knees out over your pinky toes.`);
            } else if (dl.includes("lean")) {
                insights.push(`Excessive forward torso lean flagged in ${cnt} sets. Work on ankle dorsiflexion and thoracic extension; cue keeping chest tall.`);
            } else if (dl.includes("depth")) {
                insights.push(`Insufficient depth recorded in ${cnt} sets. Practice box squats to safely drill parallel or sub-parallel joint flexion.`);
            } else if (dl.includes("swing")) {
                insights.push(`Elbow swing flagged in ${cnt} bicep curl sets. Pin your elbows strictly to your ribcage and lighten load by 10% to eliminate momentum.`);
            } else if (dl.includes("sagging")) {
                insights.push(`Hip sagging flagged in ${cnt} push-up sets. Brace your core and squeeze your glutes to hold a rigid plank line.`);
            }
        }
    }

    return {
        overall: {
            total_sessions,
            lifetime_reps,
            overall_form_avg,
            lifetime_duration_seconds,
        },
        exercise_breakdown,
        history: sessions.slice(0, 25),
        streaks: {
            current_streak,
            longest_streak,
            this_week_workouts,
            weekly_goal: 4,
            achievements,
            unlocked_count: achievements.filter((a) => a.unlocked).length,
            total_achievements: achievements.length,
        },
        insights,
    };
}

export function exportSessionsCSV() {
    const sessions = loadSessions();
    const rows = [["Session ID", "Start Time", "Duration (s)", "Total Reps", "Avg Form Score (%)"]];
    for (const s of sessions) {
        rows.push([s.id, s.start_time, s.duration_seconds, s.total_reps, (s.avg_form_score || 0).toFixed(1)]);
    }
    const csv = rows.map((r) => r.join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "fitvision_workout_history.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}
