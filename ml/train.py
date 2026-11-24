import os
import sys
import json
import time

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from collections import namedtuple
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix

from ml.feature_extractor import extract_features
from ml.models import (
    build_classifier,
    save_model,
    EXERCISE_CLASSES,
    FORM_CLASSES,
)

MockPoint = namedtuple("MockPoint", ["x", "y", "z"])


def create_synthetic_pose(exercise: str, state: str = "peak", noise_std: float = 0.02) -> list:
    """
    Generate kinematically valid human pose landmarks for an exercise and movement state.
    """
    lms = [MockPoint(0.5, 0.5, 0.0) for _ in range(33)]

    # Standard upright base
    ls_x, ls_y = 0.40, 0.25
    rs_x, rs_y = 0.60, 0.25
    lh_x, lh_y = 0.45, 0.50
    rh_x, rh_y = 0.55, 0.50
    lk_x, lk_y = 0.45, 0.70
    rk_x, rk_y = 0.55, 0.70
    la_x, la_y = 0.45, 0.90
    ra_x, ra_y = 0.55, 0.90
    le_x, le_y = 0.38, 0.40
    re_x, re_y = 0.62, 0.40
    lw_x, lw_y = 0.38, 0.55
    rw_x, rw_y = 0.62, 0.55

    if exercise == "squat":
        if state == "peak":  # Deep squat
            lh_y, rh_y = 0.65, 0.65
            lk_x, lk_y = 0.35, 0.68
            rk_x, rk_y = 0.65, 0.68
            la_y, ra_y = 0.85, 0.85
        elif state == "valgus":  # Knees caved in
            lh_y, rh_y = 0.65, 0.65
            lk_x, lk_y = 0.48, 0.68
            rk_x, rk_y = 0.52, 0.68
            la_x, ra_x = 0.38, 0.85
        elif state == "lean":  # Excessive forward torso lean
            ls_x, rs_x = 0.30, 0.50
            ls_y, rs_y = 0.45, 0.45
            lh_y, rh_y = 0.65, 0.65
            lk_x, rk_x = 0.40, 0.60
            lk_y, rk_y = 0.70, 0.70

    elif exercise == "pushup":
        # Horizontal body orientation
        ls_x, rs_x = 0.30, 0.30
        ls_y, rs_y = 0.35, 0.35
        lh_x, rh_x = 0.60, 0.60
        lh_y, rh_y = 0.36, 0.36
        la_x, ra_x = 0.90, 0.90
        la_y, ra_y = 0.38, 0.38
        if state == "peak":  # Bottom of pushup (arms flexed)
            le_x, re_x = 0.20, 0.20
            le_y, re_y = 0.30, 0.30
            lw_x, rw_x = 0.30, 0.30
            lw_y, rw_y = 0.40, 0.40
        else:  # Top plank
            le_x, re_x = 0.30, 0.30
            le_y, re_y = 0.45, 0.45
            lw_x, rw_x = 0.30, 0.30
            lw_y, rw_y = 0.55, 0.55

    elif exercise == "lunge":
        # Split stance: left forward, right back
        lk_x, lk_y = 0.40, 0.68
        rk_x, rk_y = 0.60, 0.80
        la_x, la_y = 0.40, 0.85
        ra_x, ra_y = 0.65, 0.88

    elif exercise == "bicep_curl":
        if state == "peak":  # Curled up to shoulders
            lw_x, lw_y = 0.39, 0.26
            rw_x, rw_y = 0.61, 0.26
        else:  # Extended down
            lw_y, rw_y = 0.58, 0.58

    elif exercise == "shoulder_press":
        if state == "peak":  # Locked out overhead
            le_x, re_x = 0.38, 0.62
            le_y, re_y = 0.22, 0.22
            lw_x, rw_x = 0.38, 0.10
            rw_y = 0.10
            lw_y = 0.10
        else:  # At shoulders
            le_x, re_x = 0.30, 0.70
            le_y, re_y = 0.40, 0.40
            lw_x, rw_x = 0.35, 0.30
            lw_y, rw_y = 0.30, 0.30

    # Inject Gaussian noise for variance across subjects
    def noisy(val):
        return float(np.clip(val + np.random.normal(0, noise_std), 0.05, 0.95))

    lms[11] = MockPoint(noisy(ls_x), noisy(ls_y), noisy(0.0))
    lms[12] = MockPoint(noisy(rs_x), noisy(rs_y), noisy(0.0))
    lms[13] = MockPoint(noisy(le_x), noisy(le_y), noisy(0.0))
    lms[14] = MockPoint(noisy(re_x), noisy(re_y), noisy(0.0))
    lms[15] = MockPoint(noisy(lw_x), noisy(lw_y), noisy(0.0))
    lms[16] = MockPoint(noisy(rw_x), noisy(rw_y), noisy(0.0))
    lms[23] = MockPoint(noisy(lh_x), noisy(lh_y), noisy(0.0))
    lms[24] = MockPoint(noisy(rh_x), noisy(rh_y), noisy(0.0))
    lms[25] = MockPoint(noisy(lk_x), noisy(lk_y), noisy(0.0))
    lms[26] = MockPoint(noisy(rk_x), noisy(rk_y), noisy(0.0))
    lms[27] = MockPoint(noisy(la_x), noisy(la_y), noisy(0.0))
    lms[28] = MockPoint(noisy(ra_x), noisy(ra_y), noisy(0.0))

    return lms


def generate_training_dataset(samples_per_class: int = 150):
    """
    Generate balanced training dataset with feature extraction across all exercises and form conditions.
    """
    np.random.seed(42)
    X = []
    y_exercise = []
    y_form = []

    for ex_idx, ex_name in enumerate(EXERCISE_CLASSES):
        for _ in range(samples_per_class):
            state = np.random.choice(["start", "peak", "valgus", "lean"], p=[0.4, 0.3, 0.15, 0.15])
            lms = create_synthetic_pose(ex_name, state=state, noise_std=0.02)
            feat = extract_features(lms, 640, 480)
            X.append(feat)
            y_exercise.append(ex_idx)

            if state == "valgus":
                y_form.append(FORM_CLASSES.index("knee_valgus"))
            elif state == "lean":
                y_form.append(FORM_CLASSES.index("excessive_lean"))
            elif state == "peak":
                # Randomize correct vs insufficient depth
                y_form.append(FORM_CLASSES.index("correct") if np.random.rand() > 0.3 else FORM_CLASSES.index("insufficient_depth"))
            else:
                y_form.append(FORM_CLASSES.index("correct"))

    return np.array(X, dtype=np.float32), np.array(y_exercise), np.array(y_form)


def evaluate_and_compare_models(X, y, target_name: str = "Exercise Classification"):
    """
    Perform 5-fold Stratified Cross-Validation comparing Random Forest and SVM.
    """
    print(f"\nEvaluating models on {target_name} ({len(X)} samples, {X.shape[1]} features)...")
    models = {
        "Random Forest": build_classifier("random_forest"),
        "Support Vector Machine (SVM)": build_classifier("svm"),
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        t0 = time.time()
        cv_res = cross_validate(
            model, X, y, cv=cv, scoring=["accuracy", "f1_macro", "precision_macro", "recall_macro"]
        )
        fit_time = time.time() - t0

        # Benchmark single-sample inference latency
        model.fit(X, y)
        latencies = []
        for _ in range(100):
            idx = np.random.randint(0, len(X))
            sample = X[idx : idx + 1]
            t_inf = time.time()
            model.predict(sample)
            latencies.append((time.time() - t_inf) * 1000)

        avg_latency = float(np.mean(latencies))

        results[name] = {
            "accuracy_mean": float(np.mean(cv_res["test_accuracy"])),
            "accuracy_std": float(np.std(cv_res["test_accuracy"])),
            "f1_macro": float(np.mean(cv_res["test_f1_macro"])),
            "precision_macro": float(np.mean(cv_res["test_precision_macro"])),
            "recall_macro": float(np.mean(cv_res["test_recall_macro"])),
            "avg_latency_ms": round(avg_latency, 3),
            "model_instance": model,
        }

    # Print Research Paper Comparison Table
    print("\n" + "=" * 78)
    print(f" EXPERIMENTAL COMPARISON: {target_name.upper()}")
    print("=" * 78)
    print(f"{'Model Architecture':<30} | {'Accuracy':<10} | {'F1-Score':<10} | {'Latency (ms)':<12}")
    print("-" * 78)
    for name, metrics in results.items():
        acc_str = f"{metrics['accuracy_mean']*100:.2f}% ± {metrics['accuracy_std']*100:.2f}%"
        f1_str = f"{metrics['f1_macro']*100:.2f}%"
        lat_str = f"{metrics['avg_latency_ms']:.2f} ms"
        print(f"{name:<30} | {acc_str:<10} | {f1_str:<10} | {lat_str:<12}")
    print("=" * 78)

    # Pick best model by F1-Score
    best_name = max(results, key=lambda k: results[k]["f1_macro"])
    print(f"Selected Best Model: {best_name} (F1: {results[best_name]['f1_macro']*100:.2f}%)\n")
    return best_name, results[best_name]["model_instance"], results


def train_and_export():
    """
    Main training workflow for exercise classification and form quality diagnosis.
    """
    os.makedirs("ml/weights", exist_ok=True)
    X, y_ex, y_form = generate_training_dataset(samples_per_class=180)

    # 1. Train & Benchmark Exercise Classifier
    best_ex_name, best_ex_model, ex_results = evaluate_and_compare_models(
        X, y_ex, target_name="Exercise Recognition"
    )
    save_model(best_ex_model, "ml/weights/exercise_classifier.joblib")

    # 2. Train & Benchmark Form Defect Classifier
    best_form_name, best_form_model, form_results = evaluate_and_compare_models(
        X, y_form, target_name="Form Defect Diagnosis"
    )
    save_model(best_form_model, "ml/weights/form_classifier.joblib")

    # 3. Export Evaluation Report
    clean_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(X),
        "feature_dim": int(X.shape[1]),
        "exercise_classification": {
            k: {m: v for m, v in metrics.items() if m != "model_instance"}
            for k, metrics in ex_results.items()
        },
        "form_classification": {
            k: {m: v for m, v in metrics.items() if m != "model_instance"}
            for k, metrics in form_results.items()
        },
    }

    with open("ml/weights/evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(clean_report, f, indent=2)

    print("[FitVision ML] Training complete. Artifacts saved to 'ml/weights/'.")


if __name__ == "__main__":
    train_and_export()
