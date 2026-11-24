import os
from collections import deque
from dataclasses import dataclass
from typing import List, Any, Optional
import numpy as np

from ml.feature_extractor import extract_features
from ml.models import load_model, EXERCISE_CLASSES, FORM_CLASSES


@dataclass
class MLPrediction:
    """Structured container for real-time machine learning predictions."""
    exercise_name: str
    exercise_confidence: float
    form_status: str
    form_confidence: float
    raw_probabilities: dict


class ExercisePredictor:
    """
    Real-time inference engine with rolling temporal probability smoothing.
    Eliminates frame-to-frame prediction flicker across continuous video streams.
    """

    def __init__(
        self,
        ex_model_path: str = "ml/weights/exercise_classifier.joblib",
        form_model_path: str = "ml/weights/form_classifier.joblib",
        history_len: int = 7,
    ):
        self.ex_model = load_model(ex_model_path) if os.path.exists(ex_model_path) else None
        self.form_model = load_model(form_model_path) if os.path.exists(form_model_path) else None

        self.history_len = history_len
        self.ex_prob_history = deque(maxlen=history_len)
        self.form_prob_history = deque(maxlen=history_len)

    def is_ready(self) -> bool:
        """Returns True if trained model weights are loaded and ready."""
        return self.ex_model is not None

    def reset(self):
        """Reset temporal smoothing history buffers."""
        self.ex_prob_history.clear()
        self.form_prob_history.clear()

    def predict(self, landmarks: List[Any], w: int = 640, h: int = 480) -> Optional[MLPrediction]:
        """
        Extract features and perform smoothed real-time classification.

        Args:
            landmarks: 33 MediaPipe pose landmarks.
            w: Frame width in pixels.
            h: Frame height in pixels.

        Returns:
            MLPrediction or None if model is unavailable.
        """
        if not self.is_ready():
            return None

        # 1. Invariant feature extraction
        features = extract_features(landmarks, w, h).reshape(1, -1)

        # 2. Exercise recognition probabilities
        ex_probs = self.ex_model.predict_proba(features)[0]
        self.ex_prob_history.append(ex_probs)

        # Temporal probability smoothing across rolling window
        avg_ex_probs = np.mean(self.ex_prob_history, axis=0)
        best_ex_idx = int(np.argmax(avg_ex_probs))
        best_ex_conf = float(avg_ex_probs[best_ex_idx])
        pred_exercise = EXERCISE_CLASSES[best_ex_idx]

        # 3. Form defect diagnosis probabilities
        pred_form = "correct"
        best_form_conf = 1.0
        if self.form_model is not None:
            form_probs = self.form_model.predict_proba(features)[0]
            self.form_prob_history.append(form_probs)
            avg_form_probs = np.mean(self.form_prob_history, axis=0)
            best_form_idx = int(np.argmax(avg_form_probs))
            best_form_conf = float(avg_form_probs[best_form_idx])
            pred_form = FORM_CLASSES[best_form_idx]

        prob_dict = {EXERCISE_CLASSES[i]: round(float(avg_ex_probs[i]), 3) for i in range(len(EXERCISE_CLASSES))}

        return MLPrediction(
            exercise_name=pred_exercise,
            exercise_confidence=best_ex_conf,
            form_status=pred_form,
            form_confidence=best_form_conf,
            raw_probabilities=prob_dict,
        )
