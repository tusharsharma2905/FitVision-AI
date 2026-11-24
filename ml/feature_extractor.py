import math
import numpy as np
from typing import List, Any
from utils import calculate_angle, calculate_torso_angle


KEYPOINT_INDICES = [
    11, 12,  # Left, Right Shoulder
    13, 14,  # Left, Right Elbow
    15, 16,  # Left, Right Wrist
    23, 24,  # Left, Right Hip
    25, 26,  # Left, Right Knee
    27, 28,  # Left, Right Ankle
]

FEATURE_NAMES = []
# 12 keypoints * (x, y, z) = 36 features
for idx in KEYPOINT_INDICES:
    FEATURE_NAMES.extend([f"kp{idx}_x", f"kp{idx}_y", f"kp{idx}_z"])

# 11 geometric / kinematic angles
FEATURE_NAMES.extend([
    "left_knee_angle",
    "right_knee_angle",
    "left_elbow_angle",
    "right_elbow_angle",
    "left_hip_angle",
    "right_hip_angle",
    "torso_lean_angle",
    "left_plank_angle",
    "right_plank_angle",
    "knee_valgus_ratio",
    "wrist_shoulder_rel_y",
])


def extract_features(landmarks: List[Any], w: int = 640, h: int = 480) -> np.ndarray:
    """
    Extract a normalized, invariant 47-dimensional feature vector from MediaPipe pose landmarks.
    Features include torso-scaled hip-centered coordinates and 11 biomechanical joint angles.

    Args:
        landmarks: 33 MediaPipe pose landmarks.
        w: Frame width in pixels.
        h: Frame height in pixels.

    Returns:
        np.ndarray: 1D array of shape (47,) with float32 values.
    """
    pts = {}
    pts_norm = {}

    for idx in KEYPOINT_INDICES:
        lm = landmarks[idx]
        pts[idx] = (lm.x * w, lm.y * h)
        z = getattr(lm, "z", 0.0)
        pts_norm[idx] = (lm.x, lm.y, z)

    # Reference origins: Hip midpoint and Shoulder midpoint
    hip_mid_x = (pts_norm[23][0] + pts_norm[24][0]) / 2.0
    hip_mid_y = (pts_norm[23][1] + pts_norm[24][1]) / 2.0
    hip_mid_z = (pts_norm[23][2] + pts_norm[24][2]) / 2.0

    sh_mid_x = (pts_norm[11][0] + pts_norm[12][0]) / 2.0
    sh_mid_y = (pts_norm[11][1] + pts_norm[12][1]) / 2.0

    # Torso length normalization scale (scale-invariance)
    torso_scale = math.sqrt((sh_mid_x - hip_mid_x) ** 2 + (sh_mid_y - hip_mid_y) ** 2)
    torso_scale = max(torso_scale, 1e-4)

    features = []

    # 1. Torso-scaled, hip-centered normalized coordinates (36 features)
    for idx in KEYPOINT_INDICES:
        nx = (pts_norm[idx][0] - hip_mid_x) / torso_scale
        ny = (pts_norm[idx][1] - hip_mid_y) / torso_scale
        nz = (pts_norm[idx][2] - hip_mid_z) / torso_scale
        features.extend([nx, ny, nz])

    # 2. Biomechanical joint angles (normalized to [0, 1])
    lh, rh = pts[23], pts[24]
    lk, rk = pts[25], pts[26]
    la, ra = pts[27], pts[28]
    ls, rs = pts[11], pts[12]
    le, re = pts[13], pts[14]
    lw, rw = pts[15], pts[16]

    left_knee_ang = calculate_angle(lh, lk, la) / 180.0
    right_knee_ang = calculate_angle(rh, rk, ra) / 180.0
    left_elbow_ang = calculate_angle(ls, le, lw) / 180.0
    right_elbow_ang = calculate_angle(rs, re, rw) / 180.0
    left_hip_ang = calculate_angle(ls, lh, lk) / 180.0
    right_hip_ang = calculate_angle(rs, rh, rk) / 180.0
    torso_lean = calculate_torso_angle(ls, rs, lh, rh) / 90.0

    left_plank = calculate_angle(ls, lh, la) / 180.0
    right_plank = calculate_angle(rs, rh, ra) / 180.0

    knee_w = abs(lk[0] - rk[0])
    ankle_w = max(abs(la[0] - ra[0]), 10.0)
    valgus_ratio = min(2.0, knee_w / ankle_w)

    wrist_y = (lw[1] + rw[1]) / 2.0
    shoulder_y = (ls[1] + rs[1]) / 2.0
    rel_wrist_y = (wrist_y - shoulder_y) / (torso_scale * h)

    features.extend([
        left_knee_ang,
        right_knee_ang,
        left_elbow_ang,
        right_elbow_ang,
        left_hip_ang,
        right_hip_ang,
        torso_lean,
        left_plank,
        right_plank,
        valgus_ratio,
        rel_wrist_y,
    ])

    return np.array(features, dtype=np.float32)
