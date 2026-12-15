# FitVision AI

**Edge-native real-time exercise tracking, biomechanical form assessment, and workout coaching built with Python, OpenCV, MediaPipe, Scikit-learn, and Starlette/Uvicorn.**

FitVision AI runs completely locally on a standard laptop CPU with any webcam or connected phone camera—no cloud video streaming or dedicated GPU required.

---

## Key Features

- **Zero-Lag OpenCV Capture Pipeline (`utils.py` & `server.py`):**
  - Asynchronous `ThreadedCamera` frame grabber using DirectShow (`cv2.CAP_DSHOW`), single-frame buffer pinning (`CAP_PROP_BUFFERSIZE = 1`), and automatic aspect-preserving linear downscaling (`cv2.resize`).
  - Atomic single-frame overwrite eliminates socket/queue buffer bloat during live streaming, delivering JPEG-encoded frames (`cv2.IMWRITE_JPEG_QUALITY = 55`) to an HTML5 `requestAnimationFrame` canvas loop.
  - Hot-swap camera selector (`Device Camera` / `Connected Camera`) and instant standby toggle without restarting the server.
- **5 Biomechanical Exercise Engines (`exercises/`):**
  - **Squats** (`squat.py`): Tracks knee flexion depth, forward torso inclination, and dynamic knee valgus ratio.
  - **Push-ups** (`pushup.py`): Tracks elbow flexion, lumbar hip sag, and elbow flare angle.
  - **Forward Lunges** (`lunge.py`): Monitors front-knee depth and coronal/sagittal torso stability.
  - **Bicep Curls** (`bicep_curl.py`): Evaluates elbow flexion/extension ROM and anteroposterior elbow swing.
  - **Overhead Shoulder Press** (`shoulder_press.py`): Evaluates overhead lockout, lumbar hyperextension, and bilateral symmetry.
  - Each engine uses a hysteresis-bounded Finite State Machine (`READY` -> `ECCENTRIC` -> `INFLECTION` -> `CONCENTRIC`) so minor pose jitter does not double-count repetitions.
- **47-Dimensional Invariant Feature Vector & ML Auto-Detect (`ml/`):**
  - Extracts 47 scale- and position-invariant features from MediaPipe's 33 3D landmarks (`feature_extractor.py`).
  - Compares **Random Forest** (`94.89%` 5-fold CV accuracy, `0.9482` macro-F1 on the 900-sample benchmark) and **SVM** (`89.89%` accuracy, `0.511 ms` inference latency) in `ml/train.py` (`ml/weights/evaluation_report.json`).
  - Optional Auto-AI mode switches exercises automatically when predictions hold `>= 0.85` confidence across 8 consecutive frames.
- **Guided Routines, Web Audio Cues & SQLite Analytics (`database/db.py` & `server.py`):**
  - Built-in workout programs with rest countdown timers and Web Audio API feedback chimes.
  - Local SQLite persistence tracking workout sessions, per-rep form scores, daily streaks, and achievement badges, plus CSV export.
- **Dataset Recording & CVAT Export (`record_dataset.py`, `dataset/`):**
  - Tooling to capture labeled multi-view exercise sequences, generate landmark metadata, and split train/val/test sets (`dataset/dataset_manager.py`, `dataset/cvat_schema.json`).

---

## Project Structure

```text
FitVision AI/
├── server.py                  # Unified high-speed web studio (Starlette + Uvicorn, port 8000)
├── main.py                    # OpenCV desktop HUD application with CLI args
├── app.py                     # Streamlit dashboard application
├── web_app.py                 # Lightweight web stream entry point
├── utils.py                   # ThreadedCamera capture, vector angles, HUD skeleton drawing
├── record_dataset.py          # Multi-view landmark & video recorder
├── camera_test.py             # Hardware camera index probe utility
├── exercises/                 # Modular exercise FSMs (squat, pushup, lunge, bicep_curl, shoulder_press)
├── ml/                        # 47-D feature extractor, Random Forest & SVM training/inference & weights
├── database/                  # SQLite schema, workout logging, analytics, routines & streaks
├── dataset/                   # CVAT annotation schema, manifest & stratified split utilities
├── docs/
│   └── CVAT_ANNOTATION_GUIDELINES.md
├── public/                    # Static browser-native edition for Vercel / GitHub Pages
│   ├── index.html             # Unified dark web studio UI
│   ├── app.js                 # MediaPipe Tasks Vision (WASM/WebGL) + webcam pipeline
│   ├── exercises.js           # Client-side biomechanical FSMs & Auto-AI recognizer
│   └── storage.js             # Browser localStorage persistence, streaks & CSV export
├── vercel.json                # Static Vercel deployment configuration (`outputDirectory: public`)
├── run_fast_web.bat           # Launch unified web server (Windows)
├── run_desktop.bat            # Launch desktop OpenCV coach (Windows)
├── run_dashboard.bat          # Launch Streamlit dashboard (Windows)
├── test_squat_logic.py        # Biomechanical math & squat FSA unit tests
├── test_exercises.py          # Multi-exercise FSM & factory unit tests
├── test_ml_pipeline.py        # Feature invariance & ML classifier unit tests
├── test_dashboard_db.py       # SQLite logging, routines & streak unit tests
└── test_dataset_pipeline.py   # Dataset recording & CVAT schema unit tests
```

---

## Getting Started

### 1. Prerequisites
- Python 3.10+
- A standard webcam (or virtual webcam client such as DroidCam / Iriun)
- MediaPipe Pose Landmarker model file (`pose_landmarker_lite.task`) placed in the project root (ignored by Git due to binary size)

### 2. Installation

```bash
git clone https://github.com/tusharsharma2905/FitVision-AI.git
cd FitVision-AI

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
pip install starlette uvicorn
```

### 3. Running FitVision AI

**Unified Web Studio (Recommended — Port 8000):**
```bash
python server.py 8000
# or on Windows:
.\run_fast_web.bat
```
Open `http://localhost:8000` in your browser.

**Desktop OpenCV Window:**
```bash
python main.py             # default camera + squats
python main.py 1 pushup    # camera index 1 + push-ups
```

**Streamlit Analytics & Coach Dashboard:**
```bash
streamlit run app.py
```

**Retraining ML Models:**
```bash
python ml/train.py
```

### 4. Deploying Publicly on Vercel (Free Static Edge Edition)

The `public/` folder runs **MediaPipe PoseLandmarker (`@mediapipe/tasks-vision`)** and all 5 biomechanical state machines directly inside each visitor's browser via WebAssembly/WebGL and `getUserMedia`—meaning zero server video lag and 100% free hosting:

1. Push this repository to GitHub (already configured with `vercel.json`).
2. Go to [vercel.com/new](https://vercel.com/new) and import `tusharsharma2905/FitVision-AI`.
3. Leave Framework Preset as **Other** (Vercel automatically picks up `outputDirectory: "public"` from `vercel.json`) and click **Deploy**.

---

## Running Tests

Execute all 28 automated unit and integration tests across exercise logic, ML invariance, database tracking, and dataset utilities:

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

---

## Author

**Tushar Sharma**  
Department of Computer Science and Engineering, JECRC University, Jaipur  
Email: `tushar.23bcon1893@jecrcu.edu.in`
