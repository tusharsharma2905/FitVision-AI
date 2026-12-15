/**
 * FitVision AI - Edge-Browser Biomechanical Exercise Engines & Skeleton Renderer
 * Direct JavaScript port of utils.py and exercises/{squat,pushup,lunge,bicep_curl,shoulder_press}.py
 */

export function calculateAngle(a, b, c) {
    let angle = (Math.atan2(c[1] - b[1], c[0] - b[0]) - Math.atan2(a[1] - b[1], a[0] - b[0])) * (180 / Math.PI);
    angle = Math.abs(angle);
    if (angle > 180) angle = 360 - angle;
    return angle;
}

export function calculateTorsoAngle(ls, rs, lh, rh) {
    const sx = (ls[0] + rs[0]) / 2.0;
    const sy = (ls[1] + rs[1]) / 2.0;
    const hx = (lh[0] + rh[0]) / 2.0;
    const hy = (lh[1] + rh[1]) / 2.0;
    const dx = Math.abs(sx - hx);
    const dy = Math.max(hy - sy, 1e-5);
    return Math.atan2(dx, dy) * (180 / Math.PI);
}

function bgrCss(bgrTuple) {
    // Input colors match Python BGR tuples for visual consistency
    const [b, g, r] = bgrTuple;
    return `rgb(${r}, ${g}, ${b})`;
}

export function drawSkeleton(ctx, landmarks, w, h, cssColor = "#00ff00") {
    const connections = [
        [11, 13], [13, 15],
        [12, 14], [14, 16],
        [11, 12],
        [11, 23], [12, 24], [23, 24],
        [23, 25], [25, 27],
        [24, 26], [26, 28],
    ];

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = cssColor;
    ctx.lineWidth = 3.5;

    for (const [s, e] of connections) {
        if (!landmarks[s] || !landmarks[e]) continue;
        ctx.beginPath();
        ctx.moveTo(landmarks[s].x * w, landmarks[s].y * h);
        ctx.lineTo(landmarks[e].x * w, landmarks[e].y * h);
        ctx.stroke();
    }

    const joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
    for (const idx of joints) {
        const lm = landmarks[idx];
        if (!lm) continue;
        const x = lm.x * w;
        const y = lm.y * h;
        ctx.beginPath();
        ctx.arc(x, y, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = cssColor;
        ctx.stroke();
    }
}

class BaseExercise {
    constructor(name, key) {
        this.name = name;
        this.key = key;
        this.counter = 0;
        this.stage = "up";
        this.live_form_score = 100;
        this.last_rep_score = null;
        this.down_frames = 0;
        this.up_frames = 0;
        this.rep_scores = [];
    }

    reset() {
        this.counter = 0;
        this.stage = "up";
        this.live_form_score = 100;
        this.last_rep_score = null;
        this.down_frames = 0;
        this.up_frames = 0;
        this.rep_scores = [];
    }

    pt(lm, w, h) {
        return [lm.x * w, lm.y * h];
    }

    scoreColor(score) {
        if (score >= 80) return "#00ff00";
        if (score >= 60) return "#ffff00";
        return "#ff4600";
    }
}

export class SquatExercise extends BaseExercise {
    constructor() {
        super("Squats", "squat");
        this.DOWN_THRESHOLD = 120;
        this.UP_THRESHOLD = 155;
        this.REQUIRED_DOWN_FRAMES = 5;
        this.REQUIRED_UP_FRAMES = 5;
        this.rep_min_knee_angle = 180.0;
    }

    reset() {
        super.reset();
        this.rep_min_knee_angle = 180.0;
    }

    process(landmarks, w, h) {
        const ls = this.pt(landmarks[11], w, h);
        const rs = this.pt(landmarks[12], w, h);
        const lh = this.pt(landmarks[23], w, h);
        const rh = this.pt(landmarks[24], w, h);
        const lk = this.pt(landmarks[25], w, h);
        const rk = this.pt(landmarks[26], w, h);
        const la = this.pt(landmarks[27], w, h);
        const ra = this.pt(landmarks[28], w, h);

        const knee_angle = (calculateAngle(lh, lk, la) + calculateAngle(rh, rk, ra)) / 2.0;
        const torso_angle = calculateTorsoAngle(ls, rs, lh, rh);

        let depth_status, depth_score;
        if (knee_angle < 110) { depth_status = "Good Depth"; depth_score = 100; }
        else if (knee_angle <= 130) { depth_status = "Almost There"; depth_score = 70; }
        else { depth_status = "Go Lower"; depth_score = 40; }

        const knee_dist = Math.abs(lk[0] - rk[0]);
        const ankle_dist = Math.abs(la[0] - ra[0]);
        let align_status = "Alignment OK", align_score = 95;
        if (ankle_dist >= 35) {
            const ratio = knee_dist / ankle_dist;
            if (ratio >= 0.82) { align_status = "Good Alignment"; align_score = 100; }
            else if (ratio >= 0.68) { align_status = "Watch Knees"; align_score = 65; }
            else { align_status = "Check Knees"; align_score = 35; }
        }

        let posture_status, posture_score;
        if (torso_angle < 35) { posture_status = "Good Posture"; posture_score = 100; }
        else if (torso_angle < 50) { posture_status = "Slight Lean"; posture_score = 70; }
        else { posture_status = "Too Much Lean"; posture_score = 35; }

        this.live_form_score = Math.max(0, Math.min(100, Math.round(0.40 * depth_score + 0.30 * align_score + 0.30 * posture_score)));

        let tip;
        if (depth_status === "Go Lower" && this.stage === "down") tip = "Squat a bit lower for full depth";
        else if (align_status === "Check Knees") tip = "Push your knees out, don't cave in";
        else if (posture_status === "Too Much Lean") tip = "Keep chest up, reduce forward lean";
        else if (this.stage === "down") tip = "Good depth! Push up through your heels";
        else tip = "Ready. Initiate squat with hips back";

        if (knee_angle < this.DOWN_THRESHOLD) {
            this.down_frames += 1;
            this.up_frames = 0;
            if (this.down_frames >= this.REQUIRED_DOWN_FRAMES) this.stage = "down";
            this.rep_scores.push(this.live_form_score);
            if (knee_angle < this.rep_min_knee_angle) this.rep_min_knee_angle = knee_angle;
        } else if (knee_angle > this.UP_THRESHOLD) {
            this.up_frames += 1;
            this.down_frames = 0;
            if (this.up_frames >= this.REQUIRED_UP_FRAMES) {
                if (this.stage === "down") {
                    this.counter += 1;
                    this.last_rep_score = this.rep_scores.length
                        ? Math.floor(this.rep_scores.reduce((a, b) => a + b, 0) / this.rep_scores.length)
                        : this.live_form_score;
                    this.rep_scores = [];
                    this.rep_min_knee_angle = 180.0;
                }
                this.stage = "up";
            }
        } else {
            this.down_frames = 0;
            this.up_frames = 0;
        }

        const primaryDefect = align_status === "Check Knees"
            ? "Knee Valgus"
            : (posture_status === "Too Much Lean" ? "Excessive Lean" : (depth_status === "Go Lower" ? "Insufficient Depth" : null));

        return {
            exercise_name: this.name,
            counter: this.counter,
            stage: this.stage.toUpperCase(),
            live_score: this.live_form_score,
            last_score: this.last_rep_score !== null ? this.last_rep_score : "--",
            tip,
            skeleton_color: this.scoreColor(this.live_form_score),
            primary_defect: primaryDefect,
            metrics: [
                { label: "Depth", val: depth_status },
                { label: "Knees", val: align_status },
                { label: "Posture", val: posture_status },
            ],
            angles: [
                { label: "Knee Angle", val: Math.round(knee_angle) },
                { label: "Torso Lean", val: Math.round(torso_angle) },
            ],
        };
    }
}

export class PushUpExercise extends BaseExercise {
    constructor() {
        super("Push-ups", "pushup");
        this.DOWN_THRESHOLD = 95;
        this.UP_THRESHOLD = 155;
        this.REQUIRED_DOWN_FRAMES = 4;
        this.REQUIRED_UP_FRAMES = 4;
    }

    process(landmarks, w, h) {
        const ls = this.pt(landmarks[11], w, h), rs = this.pt(landmarks[12], w, h);
        const le = this.pt(landmarks[13], w, h), re = this.pt(landmarks[14], w, h);
        const lw = this.pt(landmarks[15], w, h), rw = this.pt(landmarks[16], w, h);
        const lh = this.pt(landmarks[23], w, h), rh = this.pt(landmarks[24], w, h);
        const la = this.pt(landmarks[27], w, h), ra = this.pt(landmarks[28], w, h);

        const elbow_angle = (calculateAngle(ls, le, lw) + calculateAngle(rs, re, rw)) / 2.0;
        const plank_angle = (calculateAngle(ls, lh, la) + calculateAngle(rs, rh, ra)) / 2.0;

        let depth_status, depth_score;
        if (elbow_angle < 90) { depth_status = "Full Depth"; depth_score = 100; }
        else if (elbow_angle <= 110) { depth_status = "Half Rep"; depth_score = 70; }
        else { depth_status = "Go Lower"; depth_score = 40; }

        let plank_status, plank_score;
        if (plank_angle >= 155) { plank_status = "Solid Plank"; plank_score = 100; }
        else if (plank_angle >= 140) { plank_status = "Slight Sag/Arch"; plank_score = 65; }
        else { plank_status = "Sagging Hips"; plank_score = 35; }

        this.live_form_score = Math.floor(0.60 * depth_score + 0.40 * plank_score);

        let tip;
        if (plank_status === "Sagging Hips") tip = "Engage core, do not let hips sag";
        else if (depth_status === "Go Lower" && this.stage === "down") tip = "Lower chest closer to ground";
        else if (this.stage === "down") tip = "Great depth! Push back to plank";
        else tip = "Ready in plank. Lower chest smoothly";

        if (elbow_angle < this.DOWN_THRESHOLD) {
            this.down_frames += 1; this.up_frames = 0;
            if (this.down_frames >= this.REQUIRED_DOWN_FRAMES) this.stage = "down";
            this.rep_scores.push(this.live_form_score);
        } else if (elbow_angle > this.UP_THRESHOLD) {
            this.up_frames += 1; this.down_frames = 0;
            if (this.up_frames >= this.REQUIRED_UP_FRAMES) {
                if (this.stage === "down") {
                    this.counter += 1;
                    this.last_rep_score = this.rep_scores.length
                        ? Math.floor(this.rep_scores.reduce((a, b) => a + b, 0) / this.rep_scores.length)
                        : this.live_form_score;
                    this.rep_scores = [];
                }
                this.stage = "up";
            }
        } else {
            this.down_frames = 0; this.up_frames = 0;
        }

        return {
            exercise_name: this.name,
            counter: this.counter,
            stage: this.stage.toUpperCase(),
            live_score: this.live_form_score,
            last_score: this.last_rep_score !== null ? this.last_rep_score : "--",
            tip,
            skeleton_color: this.scoreColor(this.live_form_score),
            primary_defect: plank_status === "Sagging Hips" ? "Sagging Hips" : null,
            metrics: [
                { label: "Depth", val: depth_status },
                { label: "Plank", val: plank_status },
            ],
            angles: [
                { label: "Elbow Angle", val: Math.round(elbow_angle) },
                { label: "Plank Line", val: Math.round(plank_angle) },
            ],
        };
    }
}

export class LungeExercise extends BaseExercise {
    constructor() {
        super("Lunges", "lunge");
        this.DOWN_THRESHOLD = 105;
        this.UP_THRESHOLD = 155;
        this.REQUIRED_DOWN_FRAMES = 4;
        this.REQUIRED_UP_FRAMES = 4;
    }

    process(landmarks, w, h) {
        const ls = this.pt(landmarks[11], w, h), rs = this.pt(landmarks[12], w, h);
        const lh = this.pt(landmarks[23], w, h), rh = this.pt(landmarks[24], w, h);
        const lk = this.pt(landmarks[25], w, h), rk = this.pt(landmarks[26], w, h);
        const la = this.pt(landmarks[27], w, h), ra = this.pt(landmarks[28], w, h);

        const active_knee_angle = Math.min(calculateAngle(lh, lk, la), calculateAngle(rh, rk, ra));
        const torso_angle = calculateTorsoAngle(ls, rs, lh, rh);

        let depth_status, depth_score;
        if (active_knee_angle < 95) { depth_status = "Deep Lunge"; depth_score = 100; }
        else if (active_knee_angle <= 110) { depth_status = "Good Depth"; depth_score = 90; }
        else if (active_knee_angle <= 130) { depth_status = "Go Lower"; depth_score = 60; }
        else { depth_status = "Too High"; depth_score = 40; }

        let posture_status, posture_score;
        if (torso_angle < 25) { posture_status = "Upright Torso"; posture_score = 100; }
        else if (torso_angle < 40) { posture_status = "Slight Lean"; posture_score = 70; }
        else { posture_status = "Too Much Lean"; posture_score = 40; }

        this.live_form_score = Math.floor(0.60 * depth_score + 0.40 * posture_score);

        let tip;
        if (posture_status === "Too Much Lean") tip = "Keep shoulders stacked above hips";
        else if ((depth_status === "Go Lower" || depth_status === "Too High") && this.stage === "down") tip = "Drop back knee closer to the floor";
        else if (this.stage === "down") tip = "Good depth! Drive through front heel";
        else tip = "Step forward into lunge";

        if (active_knee_angle < this.DOWN_THRESHOLD) {
            this.down_frames += 1; this.up_frames = 0;
            if (this.down_frames >= this.REQUIRED_DOWN_FRAMES) this.stage = "down";
            this.rep_scores.push(this.live_form_score);
        } else if (active_knee_angle > this.UP_THRESHOLD) {
            this.up_frames += 1; this.down_frames = 0;
            if (this.up_frames >= this.REQUIRED_UP_FRAMES) {
                if (this.stage === "down") {
                    this.counter += 1;
                    this.last_rep_score = this.rep_scores.length
                        ? Math.floor(this.rep_scores.reduce((a, b) => a + b, 0) / this.rep_scores.length)
                        : this.live_form_score;
                    this.rep_scores = [];
                }
                this.stage = "up";
            }
        } else {
            this.down_frames = 0; this.up_frames = 0;
        }

        return {
            exercise_name: this.name,
            counter: this.counter,
            stage: this.stage.toUpperCase(),
            live_score: this.live_form_score,
            last_score: this.last_rep_score !== null ? this.last_rep_score : "--",
            tip,
            skeleton_color: this.scoreColor(this.live_form_score),
            primary_defect: posture_status === "Too Much Lean" ? "Excessive Lean" : null,
            metrics: [
                { label: "Depth", val: depth_status },
                { label: "Posture", val: posture_status },
            ],
            angles: [
                { label: "Active Knee", val: Math.round(active_knee_angle) },
                { label: "Torso Lean", val: Math.round(torso_angle) },
            ],
        };
    }
}

export class BicepCurlExercise extends BaseExercise {
    constructor() {
        super("Bicep Curls", "bicep_curl");
        this.stage = "down";
        this.CURL_THRESHOLD = 50;
        this.EXTEND_THRESHOLD = 150;
        this.REQUIRED_CURL_FRAMES = 4;
        this.REQUIRED_EXTEND_FRAMES = 4;
        this.curl_frames = 0;
        this.extend_frames = 0;
    }

    reset() {
        super.reset();
        this.stage = "down";
        this.curl_frames = 0;
        this.extend_frames = 0;
    }

    process(landmarks, w, h) {
        const ls = this.pt(landmarks[11], w, h), rs = this.pt(landmarks[12], w, h);
        const le = this.pt(landmarks[13], w, h), re = this.pt(landmarks[14], w, h);
        const lw = this.pt(landmarks[15], w, h), rw = this.pt(landmarks[16], w, h);
        const lh = this.pt(landmarks[23], w, h), rh = this.pt(landmarks[24], w, h);

        const elbow_angle = Math.min(calculateAngle(ls, le, lw), calculateAngle(rs, re, rw));
        const arm_swing = Math.max(calculateAngle(lh, ls, le), calculateAngle(rh, rs, re));
        const torso_angle = calculateTorsoAngle(ls, rs, lh, rh);

        let curl_status, curl_score;
        if (elbow_angle < 50) { curl_status = "Full Squeeze"; curl_score = 100; }
        else if (elbow_angle <= 75) { curl_status = "Partial Curl"; curl_score = 70; }
        else { curl_status = "Curl Higher"; curl_score = 45; }

        let stab_status, stab_score;
        if (arm_swing < 30) { stab_status = "Stable Elbows"; stab_score = 100; }
        else if (arm_swing < 45) { stab_status = "Slight Swing"; stab_score = 65; }
        else { stab_status = "Don't Swing"; stab_score = 35; }

        this.live_form_score = Math.floor(0.60 * curl_score + 0.40 * stab_score);

        let tip;
        if (stab_status === "Don't Swing") tip = "Keep upper arms pinned to your sides";
        else if (torso_angle > 25) tip = "Stand tall, do not lean back to swing";
        else if (this.stage === "up") tip = "Good squeeze! Lower slowly for full ROM";
        else tip = "Curl upward towards shoulders";

        if (elbow_angle < this.CURL_THRESHOLD) {
            this.curl_frames += 1; this.extend_frames = 0;
            if (this.curl_frames >= this.REQUIRED_CURL_FRAMES) this.stage = "up";
            this.rep_scores.push(this.live_form_score);
        } else if (elbow_angle > this.EXTEND_THRESHOLD) {
            this.extend_frames += 1; this.curl_frames = 0;
            if (this.extend_frames >= this.REQUIRED_EXTEND_FRAMES) {
                if (this.stage === "up") {
                    this.counter += 1;
                    this.last_rep_score = this.rep_scores.length
                        ? Math.floor(this.rep_scores.reduce((a, b) => a + b, 0) / this.rep_scores.length)
                        : this.live_form_score;
                    this.rep_scores = [];
                }
                this.stage = "down";
            }
        } else {
            this.curl_frames = 0; this.extend_frames = 0;
        }

        return {
            exercise_name: this.name,
            counter: this.counter,
            stage: this.stage.toUpperCase(),
            live_score: this.live_form_score,
            last_score: this.last_rep_score !== null ? this.last_rep_score : "--",
            tip,
            skeleton_color: this.scoreColor(this.live_form_score),
            primary_defect: stab_status === "Don't Swing" ? "Elbow Swing" : null,
            metrics: [
                { label: "Contraction", val: curl_status },
                { label: "Elbows", val: stab_status },
            ],
            angles: [
                { label: "Elbow Angle", val: Math.round(elbow_angle) },
                { label: "Elbow Swing", val: Math.round(arm_swing) },
            ],
        };
    }
}

export class ShoulderPressExercise extends BaseExercise {
    constructor() {
        super("Shoulder Press", "shoulder_press");
        this.stage = "down";
        this.DOWN_THRESHOLD = 95;
        this.UP_THRESHOLD = 155;
        this.REQUIRED_DOWN_FRAMES = 4;
        this.REQUIRED_UP_FRAMES = 4;
    }

    reset() {
        super.reset();
        this.stage = "down";
    }

    process(landmarks, w, h) {
        const ls = this.pt(landmarks[11], w, h), rs = this.pt(landmarks[12], w, h);
        const le = this.pt(landmarks[13], w, h), re = this.pt(landmarks[14], w, h);
        const lw = this.pt(landmarks[15], w, h), rw = this.pt(landmarks[16], w, h);
        const lh = this.pt(landmarks[23], w, h), rh = this.pt(landmarks[24], w, h);

        const left_elbow = calculateAngle(ls, le, lw);
        const right_elbow = calculateAngle(rs, re, rw);
        const elbow_angle = (left_elbow + right_elbow) / 2.0;
        const asymmetry = Math.abs(left_elbow - right_elbow);
        const torso_angle = calculateTorsoAngle(ls, rs, lh, rh);

        let lock_status, lock_score;
        if (elbow_angle > 155) { lock_status = "Full Lockout"; lock_score = 100; }
        else if (elbow_angle >= 135) { lock_status = "Partial Press"; lock_score = 70; }
        else { lock_status = "Press Higher"; lock_score = 40; }

        let sym_status, sym_score;
        if (asymmetry < 15) { sym_status = "Symmetric"; sym_score = 100; }
        else if (asymmetry < 25) { sym_status = "Slight Uneven"; sym_score = 70; }
        else { sym_status = "Press Evenly"; sym_score = 40; }

        this.live_form_score = Math.floor(0.60 * lock_score + 0.40 * sym_score);

        let tip;
        if (sym_status === "Press Evenly") tip = "Press both arms upward simultaneously";
        else if (torso_angle > 20) tip = "Keep spine neutral, do not hyperextend back";
        else if (this.stage === "up") tip = "Good lockout! Lower smoothly to collarbone";
        else tip = "Drive dumbbells overhead to full extension";

        if (elbow_angle > this.UP_THRESHOLD) {
            this.up_frames += 1; this.down_frames = 0;
            if (this.up_frames >= this.REQUIRED_UP_FRAMES) this.stage = "up";
            this.rep_scores.push(this.live_form_score);
        } else if (elbow_angle < this.DOWN_THRESHOLD) {
            this.down_frames += 1; this.up_frames = 0;
            if (this.down_frames >= this.REQUIRED_DOWN_FRAMES) {
                if (this.stage === "up") {
                    this.counter += 1;
                    this.last_rep_score = this.rep_scores.length
                        ? Math.floor(this.rep_scores.reduce((a, b) => a + b, 0) / this.rep_scores.length)
                        : this.live_form_score;
                    this.rep_scores = [];
                }
                this.stage = "down";
            }
        } else {
            this.up_frames = 0; this.down_frames = 0;
        }

        return {
            exercise_name: this.name,
            counter: this.counter,
            stage: this.stage.toUpperCase(),
            live_score: this.live_form_score,
            last_score: this.last_rep_score !== null ? this.last_rep_score : "--",
            tip,
            skeleton_color: this.scoreColor(this.live_form_score),
            primary_defect: torso_angle > 20 ? "Excessive Lean" : null,
            metrics: [
                { label: "Lockout", val: lock_status },
                { label: "Symmetry", val: sym_status },
            ],
            angles: [
                { label: "Avg Elbow", val: Math.round(elbow_angle) },
                { label: "Asymmetry", val: Math.round(asymmetry) },
            ],
        };
    }
}

export function createExercise(key) {
    const clean = String(key || "squat").trim().toLowerCase();
    if (clean === "pushup" || clean === "pushups") return new PushUpExercise();
    if (clean === "lunge" || clean === "lunges") return new LungeExercise();
    if (clean === "bicep_curl" || clean === "curl" || clean === "curls") return new BicepCurlExercise();
    if (clean === "shoulder_press" || clean === "press") return new ShoulderPressExercise();
    return new SquatExercise();
}

/**
 * Real-time client-side Auto-AI exercise recognizer using invariant joint angles and body orientation.
 */
export function predictExerciseAutoAI(landmarks) {
    const ls = [landmarks[11].x, landmarks[11].y], rs = [landmarks[12].x, landmarks[12].y];
    const le = [landmarks[13].x, landmarks[13].y], re = [landmarks[14].x, landmarks[14].y];
    const lw = [landmarks[15].x, landmarks[15].y], rw = [landmarks[16].x, landmarks[16].y];
    const lh = [landmarks[23].x, landmarks[23].y], rh = [landmarks[24].x, landmarks[24].y];
    const lk = [landmarks[25].x, landmarks[25].y], rk = [landmarks[26].x, landmarks[26].y];
    const la = [landmarks[27].x, landmarks[27].y], ra = [landmarks[28].x, landmarks[28].y];

    const torsoAngle = calculateTorsoAngle(ls, rs, lh, rh);
    const lKnee = calculateAngle(lh, lk, la);
    const rKnee = calculateAngle(rh, rk, ra);
    const minKnee = Math.min(lKnee, rKnee);
    const kneeDiff = Math.abs(lKnee - rKnee);
    const lElbow = calculateAngle(ls, le, lw);
    const rElbow = calculateAngle(rs, re, rw);
    const minElbow = Math.min(lElbow, rElbow);

    const shoulderY = (ls[1] + rs[1]) / 2.0;
    const wristY = (lw[1] + rw[1]) / 2.0;
    const ankleY = (la[1] + ra[1]) / 2.0;

    // 1. Horizontal plank orientation -> Push-up
    if (Math.abs(ankleY - shoulderY) < 0.28 || torsoAngle > 55) {
        return { key: "pushup", confidence: 0.92 };
    }
    // 2. Wrists clearly above shoulders -> Shoulder Press
    if (wristY < shoulderY - 0.08) {
        return { key: "shoulder_press", confidence: 0.90 };
    }
    // 3. Asymmetric split-stance knee flexion -> Lunge
    if (kneeDiff > 28 && minKnee < 135) {
        return { key: "lunge", confidence: 0.88 };
    }
    // 4. Symmetric knee flexion -> Squat
    if (minKnee < 140 && kneeDiff <= 25) {
        return { key: "squat", confidence: 0.91 };
    }
    // 5. Standing upright with flexed elbow -> Bicep Curl
    if (minElbow < 110 && minKnee > 155) {
        return { key: "bicep_curl", confidence: 0.89 };
    }
    return { key: null, confidence: 0.0 };
}
