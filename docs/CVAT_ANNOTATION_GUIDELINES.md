# FitVision AI: Dataset Annotation Guidelines & CVAT Protocol

**Research Paper Reference:** *Real-Time Exercise Form Analysis Using Computer Vision*  
**Annotation Tool:** Computer Vision Annotation Tool (CVAT)  
**Target Schema:** `dataset/cvat_schema.json`

---

## 1. Objective

This document establishes the standardized annotation protocol for creating the FitVision AI Ground-Truth Exercise Dataset. The dataset is used to benchmark rule-based pose analytics and train downstream machine learning classifiers for exercise recognition, repetition phase segmentation, and movement defect diagnosis.

---

## 2. Repetition Phase Taxonomy

Every repetition must be segmented into five sequential temporal phases:

| Phase Label | Description | Frame Trigger Criteria |
| :--- | :--- | :--- |
| `neutral_start` | Subject is stationary in initial starting position. | Prior to initiation of eccentric movement. |
| `eccentric` | Working muscles are lengthening (lowering phase). | Continuous joint flexion begins until lowest depth. |
| `inflection_point` | The reversal point at maximum depth / peak contraction. | Velocity reaches near-zero at turnaround (1–3 frames). |
| `concentric` | Working muscles contracting (lifting/pressing phase). | Upward movement returning toward start position. |
| `rep_complete` | Subject has returned to full lockout/neutral position. | Final stationary frame completing the repetition cycle. |

---

## 3. Exercise Form Defect Criteria

Annotators must mark the binary error attributes and overall form quality based on the following biomechanical ground truth:

### A. Squats
* **`error_depth` (Insufficient Depth):** Marked if the knee joint does not achieve at least parallel depth (knee flexion $> 110^\circ$).
* **`error_knee_valgus` (Knees Caving In):** Marked if one or both knees track inward inside the vertical alignment of the ankles during eccentric or concentric phases.
* **`error_excessive_lean` (Forward Torso Collapse):** Marked if the spinal inclination angle exceeds $45^\circ$ forward lean relative to vertical.

### B. Push-ups
* **`error_depth` (Incomplete ROM):** Marked if elbows fail to reach $\le 90^\circ$ flexion at the bottom position.
* **`error_plank_sag` (Broken Core Line):** Marked if hip-shoulder-ankle line breaks below $150^\circ$ (sagging hips or excessive pike).

### C. Lunges
* **`error_depth` (Shallow Lunge):** Marked if lead knee fails to achieve $\le 95^\circ$ flexion or back knee remains elevated $> 130^\circ$.
* **`error_excessive_lean`:** Marked if torso tilts forward $\ge 35^\circ$ rather than staying upright.

### D. Bicep Curls
* **`error_elbow_swing` (Momentum Cheating):** Marked if the upper arm swings forward $> 30^\circ$ away from the torso to generate momentum.
* **`error_depth` (Incomplete ROM):** Marked if arm is not extended $> 150^\circ$ at bottom or contracted $< 50^\circ$ at top.

### E. Shoulder Press
* **`error_depth` (Incomplete Lockout):** Marked if elbows fail to achieve $> 155^\circ$ extension overhead.
* **`error_asymmetry`:** Marked if left and right arms press unevenly ($> 20^\circ$ angle difference).

---

## 4. Overall Form Quality Grading

* **`correct` (100%):** All biomechanical criteria satisfied; smooth tempo and controlled cadence; zero error flags checked.
* **`acceptable` (70%):** Minor deviations (e.g. slight torso incline or borderline depth) that do not pose acute injury risk; at most one minor error flag checked.
* **`incorrect` (35%):** Major compensatory pattern (severe valgus collapse, lumbar hyperextension, or excessive swing); two or more error flags checked.

---

## 5. CVAT Project Setup & Task Configuration

1. Launch CVAT and create a new project named **`FitVision-AI-Benchmark`**.
2. Go to **Setup Labels** $\rightarrow$ Click **Raw Format** $\rightarrow$ Paste the contents of `dataset/cvat_schema.json`.
3. Create a Task for each recorded workout video clip from `dataset/videos/`.
4. Export annotations in **CVAT for video 1.1** (XML) or **COCO Keypoints 1.0** format into `dataset/annotations/`.

---

## 6. Inter-Annotator Reliability Protocol

For research paper rigor:
* 20% of all video clips must be independently annotated by two annotators (e.g., Annotator A and Annotator B).
* Measure inter-rater agreement using **Cohen’s Kappa ($\kappa$)** for categorical labels (Form Quality) and **Intraclass Correlation Coefficient (ICC)** for continuous angle thresholds:
  $$\kappa = \frac{p_o - p_e}{1 - p_e}$$
* Target $\kappa \ge 0.80$ (near-perfect agreement) before incorporating data into the official benchmark.
