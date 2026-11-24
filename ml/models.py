import os
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


EXERCISE_CLASSES = ["squat", "pushup", "lunge", "bicep_curl", "shoulder_press"]
FORM_CLASSES = ["correct", "insufficient_depth", "knee_valgus", "excessive_lean"]


def build_classifier(model_type: str = "random_forest"):
    """
    Factory function to construct machine learning model pipelines.

    Args:
        model_type: 'random_forest', 'svm', or 'gradient_boosting'
    """
    clean_type = model_type.lower().strip()

    if clean_type == "svm":
        # Support Vector Machine with standard normalization pipeline
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, C=1.0, random_state=42)),
        ])

    elif clean_type in ("gradient_boosting", "gbm"):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("gbm", GradientBoostingClassifier(n_estimators=80, learning_rate=0.1, max_depth=4, random_state=42)),
        ])

    else:
        # Default: Random Forest (robust, fast inference, non-linear feature interactions)
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1,
        )


def save_model(model, filepath: str):
    """Serialize and save trained model artifact using joblib."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"[FitVision ML] Saved model weights to: {filepath}")


def load_model(filepath: str):
    """Deserialize and load trained model pipeline from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found at: {filepath}")
    return joblib.load(filepath)
