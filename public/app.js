/**
 * FitVision AI - Zero-Lag Browser Edge Inference Engine & UI Controller
 * Powered by MediaPipe Tasks Vision (WASM/WebGL), Web Audio API, and localStorage.
 */

import { FilesetResolver, PoseLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { createExercise, drawSkeleton, predictExerciseAutoAI } from "./exercises.js";
import { DEFAULT_ROUTINES, saveWorkoutSession, getAnalyticsSummary, exportSessionsCSV } from "./storage.js";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

// State
let poseLandmarker = null;
let modelLoadingPromise = null;
let mediaStream = null;
let cameraEnabled = false;
let currentDeviceId = null;
let exerciseEngine = createExercise("squat");
let currentExerciseKey = "squat";
let autoAiMode = false;
let consistentAiPreds = 0;
let lastAiCandidate = null;
let sessionStart = Date.now();
let sessionScores = [];
let sessionDefectCounts = {};
let completedExercises = {};

// Guided routine state
let activeRoutine = null;
let routineStepIdx = 0;
let routineCurrentSet = 1;
let restIntervalTimer = null;
let restSecsRemaining = 0;
let prevRepCounter = 0;
let prevScoreVal = 100;

// Chart.js instance
let volumeChartInstance = null;

// Canvas & hidden video
const videoEl = document.getElementById("webcam-video");
const canvasEl = document.getElementById("video-canvas");
const ctx = canvasEl.getContext("2d");
let lastVideoTime = -1;
let rafId = null;

// ==========================================
// WEB AUDIO API SOUND SYNTHESIZER
// ==========================================
let soundEnabled = true;
let audioCtx = null;

function getAudioContext() {
    if (!audioCtx) {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (Ctx) audioCtx = new Ctx();
    }
    if (audioCtx && audioCtx.state === "suspended") {
        audioCtx.resume();
    }
    return audioCtx;
}

function playBeep(freq, duration, type = "sine", gainVal = 0.15) {
    if (!soundEnabled) return;
    try {
        const aCtx = getAudioContext();
        if (!aCtx) return;
        const osc = aCtx.createOscillator();
        const gain = aCtx.createGain();
        osc.type = type;
        osc.frequency.setValueAtTime(freq, aCtx.currentTime);
        gain.gain.setValueAtTime(gainVal, aCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.0001, aCtx.currentTime + duration);
        osc.connect(gain);
        gain.connect(aCtx.destination);
        osc.start();
        osc.stop(aCtx.currentTime + duration);
    } catch {}
}

function playRepDing() { playBeep(880, 0.12, "sine", 0.2); }
function playWarningBeep() { playBeep(260, 0.22, "triangle", 0.25); }
function playVictoryChime() {
    playBeep(523.25, 0.12, "sine", 0.18);
    setTimeout(() => playBeep(659.25, 0.12, "sine", 0.18), 100);
    setTimeout(() => playBeep(783.99, 0.12, "sine", 0.18), 200);
    setTimeout(() => playBeep(1046.5, 0.35, "triangle", 0.25), 300);
}
function playRestEndTone() {
    playBeep(440, 0.1, "sine", 0.2);
    setTimeout(() => playBeep(880, 0.25, "sine", 0.25), 100);
}

// ==========================================
// TOAST & STANDBY CANVAS
// ==========================================
let toastTimeout = null;
function showToast(msg) {
    const t = document.getElementById("toast");
    t.innerText = msg;
    t.style.display = "block";
    if (toastTimeout) clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => { t.style.display = "none"; }, 3200);
}

function drawStandbyCanvas(title, subtitle) {
    canvasEl.width = 640;
    canvasEl.height = 360;
    ctx.fillStyle = "#050607";
    ctx.fillRect(0, 0, canvasEl.width, canvasEl.height);

    ctx.textAlign = "center";
    ctx.fillStyle = "#525860";
    ctx.font = "bold 24px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.fillText(title, canvasEl.width / 2, 165);

    ctx.fillStyle = "#8b929a";
    ctx.font = "15px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.fillText(subtitle, canvasEl.width / 2, 205);
}

// ==========================================
// MEDIAPIPE MODEL LOADER
// ==========================================
async function ensurePoseLandmarker() {
    if (poseLandmarker) return poseLandmarker;
    if (modelLoadingPromise) return modelLoadingPromise;

    modelLoadingPromise = (async () => {
        drawStandbyCanvas("LOADING AI POSE MODEL...", "Initializing MediaPipe 3D Landmarker in your browser");
        const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
        try {
            poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
                baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
                runningMode: "VIDEO",
                numPoses: 1,
                minPoseDetectionConfidence: 0.5,
                minPosePresenceConfidence: 0.5,
                minTrackingConfidence: 0.5,
            });
        } catch {
            poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
                baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
                runningMode: "VIDEO",
                numPoses: 1,
                minPoseDetectionConfidence: 0.5,
                minPosePresenceConfidence: 0.5,
                minTrackingConfidence: 0.5,
            });
        }
        return poseLandmarker;
    })();

    return modelLoadingPromise;
}

// ==========================================
// WEBCAM ACQUISITION & REAL-TIME LOOP
// ==========================================
async function refreshCameraList() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoInputs = devices.filter((d) => d.kind === "videoinput");
        const sel = document.getElementById("cam-select");
        if (videoInputs.length === 0) return;

        sel.innerHTML = "";
        videoInputs.forEach((dev, idx) => {
            const opt = document.createElement("option");
            opt.value = dev.deviceId || String(idx);
            opt.innerText = dev.label || (idx === 0 ? "Device Camera" : `Connected Camera ${idx + 1}`);
            if (currentDeviceId && dev.deviceId === currentDeviceId) opt.selected = true;
            sel.appendChild(opt);
        });
    } catch {}
}

function stopCameraStream() {
    if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
    }
    if (mediaStream) {
        mediaStream.getTracks().forEach((t) => t.stop());
        mediaStream = null;
    }
    videoEl.srcObject = null;
    cameraEnabled = false;
    updateCamPowerBtn();
    drawStandbyCanvas("CAMERA IS OFF", "Click 'Cam: ON' in toolbar to start real-time AI coaching");
    document.getElementById("diagnostics-list").innerHTML =
        `<div class="diag-item"><span>Status</span><span class="diag-val">Camera is OFF</span></div>`;
    document.getElementById("coach-tip").innerText = "💡 Click 'Cam: ON' to activate your webcam locally (no video leaves your browser).";
}

async function startCameraStream(deviceId = null) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showToast("⚠️ Webcam API not supported in this browser");
        return false;
    }

    try {
        drawStandbyCanvas("REQUESTING WEBCAM...", "Allow camera permission in your browser prompt");
        await ensurePoseLandmarker();

        const constraints = {
            video: deviceId
                ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
                : { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
            audio: false,
        };

        if (mediaStream) {
            mediaStream.getTracks().forEach((t) => t.stop());
        }
        mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
        const activeTrack = mediaStream.getVideoTracks()[0];
        if (activeTrack && activeTrack.getSettings) {
            currentDeviceId = activeTrack.getSettings().deviceId || deviceId;
        }

        videoEl.srcObject = mediaStream;
        await videoEl.play();

        cameraEnabled = true;
        sessionStart = Date.now();
        updateCamPowerBtn();
        await refreshCameraList();

        lastVideoTime = -1;
        if (!rafId) rafId = requestAnimationFrame(renderLoop);
        showToast("📷 Edge Webcam AI Active (0ms Server Lag)");
        return true;
    } catch (err) {
        cameraEnabled = false;
        updateCamPowerBtn();
        drawStandbyCanvas("WEBCAM READY", "Click 'Cam: ON' to grant camera access and begin tracking");
        showToast("⚠️ Camera permission denied or unavailable");
        return false;
    }
}

function updateCamPowerBtn() {
    const btn = document.getElementById("btn-cam-power");
    if (!btn) return;
    if (cameraEnabled) {
        btn.classList.add("active");
        btn.classList.remove("off");
        btn.innerText = "📷 Cam: ON";
    } else {
        btn.classList.remove("active");
        btn.classList.add("off");
        btn.innerText = "🚫 Cam: OFF";
    }
}

function renderLoop() {
    if (!cameraEnabled || !videoEl || videoEl.readyState < 2) {
        if (cameraEnabled) rafId = requestAnimationFrame(renderLoop);
        return;
    }

    const w = videoEl.videoWidth || 640;
    const h = videoEl.videoHeight || 480;
    if (canvasEl.width !== w || canvasEl.height !== h) {
        canvasEl.width = w;
        canvasEl.height = h;
    }

    // Draw horizontally mirrored webcam frame so movements feel natural
    ctx.save();
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(videoEl, 0, 0, w, h);
    ctx.restore();

    if (poseLandmarker && videoEl.currentTime !== lastVideoTime) {
        lastVideoTime = videoEl.currentTime;
        try {
            const result = poseLandmarker.detectForVideo(videoEl, performance.now());
            if (result && result.landmarks && result.landmarks.length > 0) {
                // Mirror landmark x-coordinates to match mirrored display canvas
                const rawLms = result.landmarks[0];
                const mirroredLms = rawLms.map((lm) => ({
                    x: 1.0 - lm.x,
                    y: lm.y,
                    z: lm.z,
                    visibility: lm.visibility ?? 1.0,
                }));

                const fb = exerciseEngine.process(mirroredLms, w, h);
                drawSkeleton(ctx, mirroredLms, w, h, fb.skeleton_color);
                updateHudTelemetry(fb);

                if (autoAiMode) {
                    const pred = predictExerciseAutoAI(mirroredLms);
                    if (pred.key && pred.confidence >= 0.85) {
                        if (pred.key === lastAiCandidate) consistentAiPreds += 1;
                        else {
                            consistentAiPreds = 1;
                            lastAiCandidate = pred.key;
                        }
                        if (consistentAiPreds >= 8 && pred.key !== currentExerciseKey) {
                            const targetBtn = document.querySelector(`.ex-btn[data-ex="${pred.key}"]`);
                            switchEx(pred.key, targetBtn);
                            consistentAiPreds = 0;
                        }
                    }
                }
            } else {
                document.getElementById("diagnostics-list").innerHTML =
                    `<div class="diag-item"><span>Status</span><span class="diag-val">Searching for pose...</span></div>`;
                document.getElementById("coach-tip").innerText = "💡 Step back so your full body is visible in frame.";
            }
        } catch {}
    }

    rafId = requestAnimationFrame(renderLoop);
}

function updateHudTelemetry(fb) {
    document.getElementById("kpi-reps").innerText = fb.counter;
    document.getElementById("kpi-stage").innerText = fb.stage;
    document.getElementById("kpi-score").innerText = fb.live_score + "%";
    document.getElementById("kpi-last-score").innerText = fb.last_score !== "--" ? fb.last_score + "%" : "--";
    document.getElementById("coach-tip").innerText = "💡 " + fb.tip;

    if (fb.counter > prevRepCounter) {
        playRepDing();
        const repScore = typeof fb.last_score === "number" ? fb.last_score : fb.live_score;
        sessionScores.push(repScore);
        if (fb.primary_defect) {
            sessionDefectCounts[fb.primary_defect] = (sessionDefectCounts[fb.primary_defect] || 0) + 1;
        }
        prevRepCounter = fb.counter;
        checkRoutineProgression(fb.counter);
    } else if (fb.counter < prevRepCounter) {
        prevRepCounter = fb.counter;
    }

    if (fb.live_score < 65 && prevScoreVal >= 65) {
        playWarningBeep();
    }
    prevScoreVal = fb.live_score;

    let diagHtml = "";
    fb.metrics.forEach((m) => {
        diagHtml += `<div class="diag-item"><span>${m.label}</span><span class="diag-val">${m.val}</span></div>`;
    });
    fb.angles.forEach((a) => {
        diagHtml += `<div class="diag-item"><span>${a.label}</span><span style="color:#a1a1aa;">${a.val}°</span></div>`;
    });
    document.getElementById("diagnostics-list").innerHTML = diagHtml;
}

// ==========================================
// EXERCISE, CAMERA & ROUTINE CONTROLS
// ==========================================
function stashCurrentExercise() {
    if (exerciseEngine && exerciseEngine.counter > 0) {
        const prevKey = exerciseEngine.name;
        if (!completedExercises[prevKey]) {
            completedExercises[prevKey] = { reps: 0, scores: [], defects: {} };
        }
        completedExercises[prevKey].reps += exerciseEngine.counter;
        completedExercises[prevKey].scores.push(...sessionScores);
        for (const [k, v] of Object.entries(sessionDefectCounts)) {
            completedExercises[prevKey].defects[k] = (completedExercises[prevKey].defects[k] || 0) + v;
        }
    }
}

function switchEx(key, btn) {
    stashCurrentExercise();
    currentExerciseKey = key;
    exerciseEngine = createExercise(key);
    sessionScores = [];
    sessionDefectCounts = {};
    prevRepCounter = 0;

    document.querySelectorAll(".ex-btn").forEach((b) => b.classList.remove("active"));
    if (btn) {
        btn.classList.add("active");
    } else {
        const autoBtn = document.querySelector(`.ex-btn[data-ex="${key}"]`);
        if (autoBtn) autoBtn.classList.add("active");
    }

    document.getElementById("kpi-reps").innerText = "0";
    document.getElementById("kpi-stage").innerText = exerciseEngine.stage.toUpperCase();
    document.getElementById("kpi-last-score").innerText = "--";
    showToast(`Switched to ${exerciseEngine.name}`);
}

function toggleCameraPower() {
    if (cameraEnabled) stopCameraStream();
    else startCameraStream(currentDeviceId);
}

function switchCamera(deviceId) {
    currentDeviceId = deviceId;
    if (cameraEnabled) startCameraStream(deviceId);
    showToast("Switched camera input");
}

function toggleAutoAI() {
    autoAiMode = !autoAiMode;
    consistentAiPreds = 0;
    lastAiCandidate = null;
    const btn = document.getElementById("btn-auto-ai");
    if (autoAiMode) {
        btn.classList.add("active");
        btn.innerText = "[A] Auto AI: ON";
        showToast("AI Auto-Detect: ENABLED");
    } else {
        btn.classList.remove("active");
        btn.innerText = "[A] Auto AI: OFF";
        showToast("AI Auto-Detect: DISABLED");
    }
}

function toggleSound() {
    soundEnabled = !soundEnabled;
    const btn = document.getElementById("btn-sound");
    if (soundEnabled) {
        btn.classList.add("active");
        btn.innerText = "🔊 Sound: ON";
        getAudioContext();
        showToast("Audio Cues Enabled");
    } else {
        btn.classList.remove("active");
        btn.innerText = "🔈 Sound: OFF";
        showToast("Audio Cues Muted");
    }
}

function resetReps() {
    exerciseEngine.reset();
    sessionScores = [];
    sessionDefectCounts = {};
    completedExercises = {};
    prevRepCounter = 0;
    document.getElementById("kpi-reps").innerText = "0";
    document.getElementById("kpi-stage").innerText = exerciseEngine.stage.toUpperCase();
    document.getElementById("kpi-last-score").innerText = "--";
    showToast("🔄 Rep counter reset to 0");
}

function saveSession() {
    stashCurrentExercise();
    const sets = [];
    let totalReps = 0;
    let allScores = [];

    for (const [exName, data] of Object.entries(completedExercises)) {
        totalReps += data.reps;
        allScores.push(...data.scores);
        const topDefect = Object.entries(data.defects).sort((a, b) => b[1] - a[1])[0]?.[0] || null;
        sets.push({
            exercise_name: exName,
            reps: data.reps,
            avg_score: data.scores.length ? data.scores.reduce((a, b) => a + b, 0) / data.scores.length : 100,
            primary_defect: topDefect,
        });
    }

    if (totalReps === 0) {
        showToast("⚠️ Complete at least 1 rep first to record a session!");
        return;
    }

    const avgScore = allScores.length ? allScores.reduce((a, b) => a + b, 0) / allScores.length : 100;
    const durationSecs = Math.max(5, Math.round((Date.now() - sessionStart) / 1000));

    const saved = saveWorkoutSession({
        start_time: new Date(sessionStart).toISOString(),
        duration_seconds: durationSecs,
        total_reps: totalReps,
        avg_form_score: avgScore,
        sets,
    });

    exerciseEngine.reset();
    sessionScores = [];
    sessionDefectCounts = {};
    completedExercises = {};
    prevRepCounter = 0;
    sessionStart = Date.now();

    document.getElementById("kpi-reps").innerText = "0";
    document.getElementById("kpi-stage").innerText = exerciseEngine.stage.toUpperCase();
    document.getElementById("kpi-last-score").innerText = "--";
    showToast(`✅ Saved! ${saved.total_reps} reps logged (${saved.avg_form_score.toFixed(0)}% Avg Form)`);
    loadAnalytics();
}

// ==========================================
// GUIDED ROUTINE PROGRAM
// ==========================================
function loadRoutines() {
    const sel = document.getElementById("routine-select");
    sel.innerHTML = '<option value="0">⚡ Free Practice (Manual / AI Auto)</option>';
    DEFAULT_ROUTINES.forEach((r) => {
        const opt = document.createElement("option");
        opt.value = r.id;
        opt.innerText = `📋 ${r.name} (${r.items.length} Exercises, ~${r.estimated_minutes}m)`;
        sel.appendChild(opt);
    });
}

function onRoutineSelectChange(routineId) {
    const id = parseInt(routineId, 10);
    if (id === 0) {
        activeRoutine = null;
        document.getElementById("routine-hud-badges").style.display = "none";
        showToast("Switched to Free Workout Mode");
        return;
    }
    activeRoutine = DEFAULT_ROUTINES.find((r) => r.id === id);
    if (!activeRoutine) return;

    routineStepIdx = 0;
    routineCurrentSet = 1;
    document.getElementById("routine-hud-badges").style.display = "flex";
    startRoutineStep(routineStepIdx, routineCurrentSet);
    showToast(`Started Program: ${activeRoutine.name}`);
}

function startRoutineStep(stepIdx, setNum) {
    const step = activeRoutine.items[stepIdx];
    if (!step) return;
    switchEx(step.exercise_name, null);
    prevRepCounter = 0;

    const totalSteps = activeRoutine.items.length;
    document.getElementById("r-step-badge").innerText = `Step ${stepIdx + 1}/${totalSteps}: ${step.exercise_name.toUpperCase()}`;
    document.getElementById("r-set-badge").innerText = `Set ${setNum}/${step.target_sets}`;
    document.getElementById("r-target-badge").innerText = `🎯 Target: ${step.target_reps} reps`;
}

function checkRoutineProgression(currentReps) {
    if (!activeRoutine) return;
    const step = activeRoutine.items[routineStepIdx];
    if (!step) return;
    if (currentReps >= step.target_reps && !restIntervalTimer) {
        playVictoryChime();
        showToast(`🏆 Set ${routineCurrentSet} Completed! Take a breather.`);
        triggerRestInterval(step.rest_seconds);
    }
}

function triggerRestInterval(durationSeconds) {
    restSecsRemaining = durationSeconds;
    document.getElementById("rest-timer-val").innerText = restSecsRemaining;
    document.getElementById("rest-overlay").style.display = "flex";

    const step = activeRoutine.items[routineStepIdx];
    let nextInfo = "";
    if (routineCurrentSet < step.target_sets) {
        nextInfo = `Next: Set ${routineCurrentSet + 1} of ${step.target_sets} (${step.target_reps} ${step.exercise_name}s)`;
    } else if (routineStepIdx + 1 < activeRoutine.items.length) {
        const nextStep = activeRoutine.items[routineStepIdx + 1];
        nextInfo = `Next: Step ${routineStepIdx + 2} (${nextStep.exercise_name.toUpperCase()})`;
    } else {
        nextInfo = "Next: Workout Complete! Finishing session.";
    }
    document.getElementById("rest-next-step-txt").innerText = nextInfo;

    if (restIntervalTimer) clearInterval(restIntervalTimer);
    restIntervalTimer = setInterval(() => {
        restSecsRemaining--;
        document.getElementById("rest-timer-val").innerText = restSecsRemaining;
        if (restSecsRemaining <= 0) finishRestInterval();
    }, 1000);
}

function finishRestInterval() {
    if (restIntervalTimer) {
        clearInterval(restIntervalTimer);
        restIntervalTimer = null;
    }
    document.getElementById("rest-overlay").style.display = "none";
    playRestEndTone();
    if (!activeRoutine) return;

    const step = activeRoutine.items[routineStepIdx];
    if (routineCurrentSet < step.target_sets) {
        routineCurrentSet++;
        startRoutineStep(routineStepIdx, routineCurrentSet);
    } else if (routineStepIdx + 1 < activeRoutine.items.length) {
        routineStepIdx++;
        routineCurrentSet = 1;
        startRoutineStep(routineStepIdx, routineCurrentSet);
    } else {
        activeRoutine = null;
        document.getElementById("routine-hud-badges").style.display = "none";
        document.getElementById("routine-select").value = "0";
        saveSession();
        showToast("🎉 CONGRATULATIONS! You completed the entire workout routine!");
    }
}

// ==========================================
// NAVIGATION & ANALYTICS RENDERER
// ==========================================
function showTab(tabName, btn) {
    document.querySelectorAll(".page-section").forEach((s) => s.classList.remove("active"));
    document.querySelectorAll(".nav-tab-btn").forEach((b) => b.classList.remove("active"));
    document.getElementById("sec-" + tabName).classList.add("active");
    if (btn) btn.classList.add("active");
}

function loadAnalytics() {
    const data = getAnalyticsSummary();
    const ov = data.overall;

    document.getElementById("stat-sessions").innerText = ov.total_sessions;
    document.getElementById("stat-reps").innerText = ov.lifetime_reps;
    document.getElementById("stat-form").innerText = ov.overall_form_avg.toFixed(1) + "%";
    document.getElementById("stat-time").innerText = Math.round(ov.lifetime_duration_seconds / 60) + "m";

    const st = data.streaks;
    document.getElementById("stat-streak-cur").innerText = st.current_streak + " Days";
    document.getElementById("stat-streak-max").innerText = st.longest_streak + " Days";
    document.getElementById("stat-streak-week").innerText = `${st.this_week_workouts} / ${st.weekly_goal}`;
    document.getElementById("stat-streak-badges").innerText = `${st.unlocked_count} / ${st.total_achievements}`;

    const bCont = document.getElementById("badges-container");
    bCont.innerHTML = st.achievements
        .map(
            (b) => `
        <div class="badge-card ${b.unlocked ? "unlocked" : "locked"}">
            <div class="badge-header">
                <div class="badge-ico">${b.badge}</div>
                <div class="badge-status ${b.unlocked ? "unlocked" : "locked"}">${b.unlocked ? "UNLOCKED" : "LOCKED"}</div>
            </div>
            <div class="badge-name">${b.title}</div>
            <div class="badge-desc">${b.desc}</div>
        </div>`
        )
        .join("");

    // Chart.js volume chart
    const chartEl = document.getElementById("volumeChart");
    if (chartEl && window.Chart) {
        const labels = data.exercise_breakdown.map((b) => b.exercise_name.toUpperCase());
        const counts = data.exercise_breakdown.map((b) => b.total_reps);
        if (volumeChartInstance) volumeChartInstance.destroy();
        volumeChartInstance = new window.Chart(chartEl.getContext("2d"), {
            type: "bar",
            data: {
                labels: labels.length ? labels : ["SQUATS", "PUSH-UPS", "LUNGES", "CURLS", "PRESS"],
                datasets: [{
                    label: "Total Repetitions",
                    data: counts.length ? counts : [0, 0, 0, 0, 0],
                    backgroundColor: "#00f0cc",
                    borderRadius: 6,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { grid: { color: "#272a2e" }, ticks: { color: "#8b929a" } },
                    x: { grid: { display: false }, ticks: { color: "#8b929a" } },
                },
            },
        });
    }

    const tbody = document.getElementById("session-table-body");
    if (data.history.length > 0) {
        tbody.innerHTML = data.history
            .map(
                (h) => `<tr>
                <td>#${h.id}</td>
                <td>${new Date(h.start_time).toLocaleString()}</td>
                <td>${h.duration_seconds}s</td>
                <td style="font-weight:700; color:var(--primary);">${h.total_reps}</td>
                <td>${h.avg_form_score.toFixed(1)}%</td>
            </tr>`
            )
            .join("");
    } else {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center; color:var(--text-muted);">No sessions recorded yet. Complete a workout to see history!</td></tr>';
    }

    const insCont = document.getElementById("insights-container");
    insCont.innerHTML = data.insights
        .map((ins) => `<div class="tip-card" style="border-left-color: var(--accent-orange);">🎯 ${ins}</div>`)
        .join("");
}

// Expose handlers globally for inline UI bindings
window.showTab = showTab;
window.loadAnalytics = loadAnalytics;
window.switchEx = switchEx;
window.toggleAutoAI = toggleAutoAI;
window.toggleCameraPower = toggleCameraPower;
window.switchCamera = switchCamera;
window.toggleSound = toggleSound;
window.resetReps = resetReps;
window.saveSession = saveSession;
window.onRoutineSelectChange = onRoutineSelectChange;
window.skipRestInterval = finishRestInterval;
window.exportCSV = exportSessionsCSV;

window.addEventListener("DOMContentLoaded", () => {
    loadRoutines();
    loadAnalytics();
    drawStandbyCanvas("FITVISION AI EDGE READY", "Click 'Cam: ON' above to start tracking in your browser");
    updateCamPowerBtn();
    refreshCameraList();
});
