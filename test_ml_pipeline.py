import json
import os
import unittest
import numpy as np

from ml.feature_extractor import extract_features, FEATURE_NAMES
from ml.models import build_classifier, load_model, EXERCISE_CLASSES, FORM_CLASSES
from ml.predictor import ExercisePredictor
from test_exercises import generate_mock_landmarks, MockPoint


class TestMLPipeline(unittest.TestCase):
    def test_feature_extractor_shape_and_names(self):
        lms = generate_mock_landmarks()
        feat = extract_features(lms, 640, 480)
        self.assertEqual(feat.ndim, 1)
        self.assertEqual(len(feat), len(FEATURE_NAMES))
        self.assertEqual(len(feat), 47)
        self.assertEqual(feat.dtype, np.float32)

    def test_feature_scale_invariance(self):
        # Coordinates at (640, 480) vs (1280, 960) should yield identical normalized features
        lms = generate_mock_landmarks()
        feat_1 = extract_features(lms, 640, 480)
        feat_2 = extract_features(lms, 1280, 960)
        np.testing.assert_allclose(feat_1, feat_2, atol=1e-4)

    def test_model_construction_and_fitting(self):
        rf = build_classifier("random_forest")
        svm = build_classifier("svm")

        X = np.random.randn(20, 47).astype(np.float32)
        y = np.random.randint(0, 5, size=(20,))

        rf.fit(X, y)
        svm.fit(X, y)

        rf_preds = rf.predict(X[:2])
        svm_preds = svm.predict(X[:2])

        self.assertEqual(len(rf_preds), 2)
        self.assertEqual(len(svm_preds), 2)
        self.assertEqual(rf.predict_proba(X[:2]).shape, (2, 5))
        self.assertEqual(svm.predict_proba(X[:2]).shape, (2, 5))

    def test_trained_weights_and_report_exist(self):
        ex_model_path = "ml/weights/exercise_classifier.joblib"
        form_model_path = "ml/weights/form_classifier.joblib"
        report_path = "ml/weights/evaluation_report.json"

        self.assertTrue(os.path.exists(ex_model_path))
        self.assertTrue(os.path.exists(form_model_path))
        self.assertTrue(os.path.exists(report_path))

        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        self.assertIn("exercise_classification", report)
        self.assertIn("form_classification", report)
        self.assertGreater(report["total_samples"], 0)

    def test_exercise_predictor_inference(self):
        predictor = ExercisePredictor()
        self.assertTrue(predictor.is_ready())

        lms = generate_mock_landmarks()
        pred = predictor.predict(lms, 640, 480)

        self.assertIsNotNone(pred)
        self.assertIn(pred.exercise_name, EXERCISE_CLASSES)
        self.assertGreaterEqual(pred.exercise_confidence, 0.0)
        self.assertLessEqual(pred.exercise_confidence, 1.0)
        self.assertIn(pred.form_status, FORM_CLASSES)


if __name__ == "__main__":
    unittest.main()
