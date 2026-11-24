import json
import os
import shutil
import tempfile
import unittest
import numpy as np

from record_dataset import save_recording
from dataset.dataset_manager import (
    load_manifest,
    validate_dataset,
    get_dataset_statistics,
    split_dataset,
)


class TestDatasetPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.orig_cwd = os.getcwd()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_cvat_schema_validity(self):
        schema_path = "dataset/cvat_schema.json"
        self.assertTrue(os.path.exists(schema_path))
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)

        self.assertIn("labels", schema)
        label = schema["labels"][0]
        self.assertEqual(label["name"], "exerciser")

        attr_names = [a["name"] for a in label["attributes"]]
        self.assertIn("exercise_type", attr_names)
        self.assertIn("rep_phase", attr_names)
        self.assertIn("form_quality", attr_names)
        self.assertIn("error_depth", attr_names)
        self.assertIn("error_knee_valgus", attr_names)
        self.assertIn("error_excessive_lean", attr_names)

    def test_save_and_manage_dataset(self):
        # Create a mock recording
        sample_id = "TEST_P01_squat_correct_001"
        frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(10)]
        landmarks_data = []
        for i in range(10):
            mock_lms = [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.99} for _ in range(33)]
            landmarks_data.append({
                "frame_idx": i + 1,
                "timestamp_ms": i * 33,
                "knee_angle": 100,
                "elbow_angle": 170,
                "torso_angle": 12,
                "form_score": 95,
                "landmarks": mock_lms,
            })

        # Save recording
        success = save_recording(
            sample_id=sample_id,
            subject_id="TEST_P01",
            exercise_name="Squats",
            form_label="correct",
            camera_view="frontal",
            frames=frames,
            landmarks_data=landmarks_data,
            fps=30.0,
            frame_size=(160, 120),
        )
        self.assertTrue(success)

        # Verify files created
        vid_path = f"dataset/videos/{sample_id}.mp4"
        csv_path = f"dataset/landmarks/{sample_id}.csv"
        json_path = f"dataset/landmarks/{sample_id}.json"
        self.assertTrue(os.path.exists(vid_path))
        self.assertTrue(os.path.exists(csv_path))
        self.assertTrue(os.path.exists(json_path))

        # Validate dataset
        report = validate_dataset()
        self.assertGreaterEqual(report["valid_samples"], 1)

        # Verify statistics
        stats = get_dataset_statistics()
        self.assertGreaterEqual(stats["total_samples"], 1)
        self.assertIn("squats", stats["exercise_distribution"])
        self.assertIn("correct", stats["form_label_distribution"])

        # Test splitting
        split_res = split_dataset(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
        self.assertGreaterEqual(split_res["train"] + split_res["val"] + split_res["test"], 1)

        # Cleanup test artifacts
        for p in [vid_path, csv_path, json_path]:
            if os.path.exists(p):
                os.remove(p)

        # Remove from manifest
        manifest = load_manifest()
        manifest["samples"] = [s for s in manifest["samples"] if s["sample_id"] != sample_id]
        manifest["total_samples"] = len(manifest["samples"])
        with open("dataset/manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    unittest.main()
