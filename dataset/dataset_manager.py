import argparse
import json
import os
import random
from collections import Counter, defaultdict
from typing import Dict, List, Any


MANIFEST_PATH = "dataset/manifest.json"
SPLITS_DIR = "dataset/splits"


def load_manifest(manifest_path: str = MANIFEST_PATH) -> Dict[str, Any]:
    """Load and parse dataset manifest file."""
    if not os.path.exists(manifest_path):
        return {"dataset_name": "FitVision AI Benchmark Dataset", "samples": [], "total_samples": 0}
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_dataset(manifest_path: str = MANIFEST_PATH) -> Dict[str, Any]:
    """
    Validate that all referenced video and landmark files exist on disk and have valid structure.
    """
    manifest = load_manifest(manifest_path)
    samples = manifest.get("samples", [])
    valid_count = 0
    missing_files = []

    for s in samples:
        sample_id = s.get("sample_id", "unknown")
        vid = os.path.join("dataset", s.get("video_file", ""))
        csv_file = os.path.join("dataset", s.get("landmarks_csv", ""))
        json_file = os.path.join("dataset", s.get("landmarks_json", ""))

        missing = []
        if not os.path.exists(vid):
            missing.append(vid)
        if not os.path.exists(csv_file):
            missing.append(csv_file)
        if not os.path.exists(json_file):
            missing.append(json_file)

        if missing:
            missing_files.append({"sample_id": sample_id, "missing": missing})
        else:
            valid_count += 1

    report = {
        "total_manifest_entries": len(samples),
        "valid_samples": valid_count,
        "corrupted_or_missing": len(missing_files),
        "details": missing_files,
    }
    return report


def get_dataset_statistics(manifest_path: str = MANIFEST_PATH) -> Dict[str, Any]:
    """
    Generate comprehensive dataset summary statistics for research paper reporting.
    """
    manifest = load_manifest(manifest_path)
    samples = manifest.get("samples", [])

    total_frames = 0
    exercise_counts = Counter()
    label_counts = Counter()
    subject_counts = Counter()
    view_counts = Counter()

    for s in samples:
        exercise_counts[s.get("exercise", "unknown")] += 1
        label_counts[s.get("form_label", "unknown")] += 1
        subject_counts[s.get("subject_id", "unknown")] += 1
        view_counts[s.get("camera_view", "unknown")] += 1
        total_frames += s.get("frame_count", 0)

    stats = {
        "total_samples": len(samples),
        "total_frames": total_frames,
        "exercise_distribution": dict(exercise_counts),
        "form_label_distribution": dict(label_counts),
        "subject_distribution": dict(subject_counts),
        "camera_view_distribution": dict(view_counts),
    }
    return stats


def print_statistics(stats: Dict[str, Any]):
    """Print formatted summary table for experimental documentation."""
    print("=" * 65)
    print("      FITVISION AI - DATASET SUMMARY & RESEARCH STATS")
    print("=" * 65)
    print(f" Total Samples: {stats['total_samples']} | Total Frames: {stats['total_frames']}")
    print("-" * 65)
    print(" Exercise Breakdown:")
    for ex, cnt in stats["exercise_distribution"].items():
        print(f"   * {ex.capitalize():<15}: {cnt:>4} samples")
    print("-" * 65)
    print(" Form Label Breakdown:")
    for lbl, cnt in stats["form_label_distribution"].items():
        print(f"   * {lbl:<20}: {cnt:>4} samples")
    print("-" * 65)
    print(" Subject Breakdown:")
    for sub, cnt in stats["subject_distribution"].items():
        print(f"   * {sub:<15}: {cnt:>4} samples")
    print("=" * 65)


def split_dataset(
    manifest_path: str = MANIFEST_PATH,
    splits_dir: str = SPLITS_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Split manifest samples into train, validation, and test subsets with stratified sampling.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"
    manifest = load_manifest(manifest_path)
    samples = manifest.get("samples", [])

    if not samples:
        print("[DatasetManager] No samples found in manifest to split.")
        return {"train": 0, "val": 0, "test": 0}

    random.seed(seed)

    # Group samples by (exercise, form_label) for stratified allocation
    grouped = defaultdict(list)
    for s in samples:
        key = (s.get("exercise", "squat"), s.get("form_label", "correct"))
        grouped[key].append(s)

    train_set, val_set, test_set = [], [], []

    for key, group_samples in grouped.items():
        random.shuffle(group_samples)
        n = len(group_samples)
        n_train = max(1, int(round(n * train_ratio))) if n >= 3 else 1
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        
        train_set.extend(group_samples[:n_train])
        val_set.extend(group_samples[n_train:n_train + n_val])
        test_set.extend(group_samples[n_train + n_val:])

    os.makedirs(splits_dir, exist_ok=True)
    with open(os.path.join(splits_dir, "train.json"), "w", encoding="utf-8") as f:
        json.dump({"split": "train", "total": len(train_set), "samples": train_set}, f, indent=2)
    with open(os.path.join(splits_dir, "val.json"), "w", encoding="utf-8") as f:
        json.dump({"split": "val", "total": len(val_set), "samples": val_set}, f, indent=2)
    with open(os.path.join(splits_dir, "test.json"), "w", encoding="utf-8") as f:
        json.dump({"split": "test", "total": len(test_set), "samples": test_set}, f, indent=2)

    result = {"train": len(train_set), "val": len(val_set), "test": len(test_set)}
    print(f"\n[DatasetManager] Stratified split complete: Train={result['train']}, Val={result['val']}, Test={result['test']}")
    return result


def main():
    parser = argparse.ArgumentParser(description="FitVision AI Dataset Management & Splitting Utility")
    parser.add_argument("--stats", action="store_true", help="Print dataset statistics and class distribution")
    parser.add_argument("--validate", action="store_true", help="Validate integrity of all dataset files")
    parser.add_argument("--split", action="store_true", help="Generate train/val/test splits")
    args = parser.parse_args()

    if args.stats or (not args.validate and not args.split):
        stats = get_dataset_statistics()
        print_statistics(stats)

    if args.validate:
        report = validate_dataset()
        print(f"\n[Validation] Total Manifest: {report['total_manifest_entries']}, Valid: {report['valid_samples']}, Missing/Corrupt: {report['corrupted_or_missing']}")
        if report["details"]:
            for d in report["details"]:
                print(f"  - Missing in {d['sample_id']}: {d['missing']}")

    if args.split:
        split_dataset()


if __name__ == "__main__":
    main()
