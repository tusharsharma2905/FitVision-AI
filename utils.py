import math
import threading
import time
import cv2


class ThreadedCamera:
    """
    Asynchronous threaded video capture stream.
    Eliminates buffer lag for network/phone cameras (e.g. DroidCam, Iriun) by continuously
    grabbing the freshest available frame in a background thread and automatically downscaling
    oversized frames (e.g. 1080p -> 640p) to keep MediaPipe running smoothly at high FPS.
    """

    def __init__(self, src=0, target_width=640):
        self.src = src
        self.target_width = target_width
        self.stopped = False
        self.lock = threading.Lock()
        self.ret = False
        self.frame = None

        # Try DirectShow first on Windows
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(src)

        if self.cap.isOpened():
            # Minimize driver buffer to 1 frame to kill latency
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Test initial frame
            self.ret, raw_frame = self.cap.read()
            if self.ret and raw_frame is not None:
                self.frame = self._process_frame(raw_frame)

            # Start background frame grabber daemon thread
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()

    def isOpened(self) -> bool:
        return self.cap.isOpened() and not self.stopped

    def _process_frame(self, frame):
        """Downscale frame if larger than target width to optimize CPU inference."""
        if self.target_width and frame.shape[1] > self.target_width:
            scale = self.target_width / frame.shape[1]
            new_h = int(frame.shape[0] * scale)
            return cv2.resize(frame, (self.target_width, new_h), interpolation=cv2.INTER_LINEAR)
        return frame

    def _update(self):
        """Worker loop constantly pulling and flushing frames so queue never accumulates."""
        while not self.stopped:
            # Using grab() rapidly empties any driver FIFO queue so we always stay on live real-time
            grabbed = self.cap.grab()
            if grabbed:
                ret, frame = self.cap.retrieve()
                if ret and frame is not None:
                    processed = self._process_frame(frame)
                    with self.lock:
                        self.ret = True
                        self.frame = processed
            else:
                time.sleep(0.005)

    def read(self):
        """Return the most recent processed frame with zero queue delay."""
        with self.lock:
            if not self.ret or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def release(self):
        """Stop background worker and safely release hardware device."""
        self.stopped = True
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=0.5)
        self.cap.release()


def calculate_angle(a, b, c):
    """
    Calculate the 2D planar angle ABC in degrees with vertex at point b.

    Args:
        a: First point (x, y)
        b: Middle point / vertex (x, y)
        c: Third point (x, y)

    Returns:
        float: Angle in degrees in range [0, 180].
    """
    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0])
        - math.atan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(angle)
    if angle > 180:
        angle = 360 - angle

    return angle


def calculate_torso_angle(left_shoulder, right_shoulder, left_hip, right_hip):
    """
    Calculate forward torso inclination angle in degrees relative to vertical (0 deg = upright).

    Args:
        left_shoulder: (x, y) in pixel coordinates
        right_shoulder: (x, y) in pixel coordinates
        left_hip: (x, y) in pixel coordinates
        right_hip: (x, y) in pixel coordinates

    Returns:
        float: Torso inclination angle from vertical in degrees.
    """
    sx = (left_shoulder[0] + right_shoulder[0]) / 2.0
    sy = (left_shoulder[1] + right_shoulder[1]) / 2.0

    hx = (left_hip[0] + right_hip[0]) / 2.0
    hy = (left_hip[1] + right_hip[1]) / 2.0

    dx = abs(sx - hx)
    dy = max(hy - sy, 1e-5)

    return math.degrees(math.atan2(dx, dy))


def evaluate_squat_depth(knee_angle):
    if knee_angle < 110:
        return "Good Depth", 100, (0, 255, 0)
    elif knee_angle <= 130:
        return "Almost There", 70, (0, 255, 255)
    else:
        return "Go Lower", 40, (0, 140, 255)


def evaluate_knee_alignment(left_knee, right_knee, left_ankle, right_ankle):
    knee_dist = abs(left_knee[0] - right_knee[0])
    ankle_dist = abs(left_ankle[0] - right_ankle[0])

    if ankle_dist < 35:
        return "Alignment OK", 95, (0, 255, 0)

    ratio = knee_dist / ankle_dist

    if ratio >= 0.82:
        return "Good Alignment", 100, (0, 255, 0)
    elif ratio >= 0.68:
        return "Watch Knees", 65, (0, 255, 255)
    else:
        return "Check Knees", 35, (0, 0, 255)


def evaluate_torso_posture(torso_angle):
    if torso_angle < 35:
        return "Good Posture", 100, (0, 255, 0)
    elif torso_angle < 50:
        return "Slight Lean", 70, (0, 255, 255)
    else:
        return "Too Much Lean", 35, (0, 0, 255)


def calculate_form_score(depth_score, alignment_score, posture_score):
    score = (0.40 * depth_score) + (0.30 * alignment_score) + (0.30 * posture_score)
    return int(max(0, min(100, round(score))))


def draw_skeleton(frame, landmarks, w, h, color=(0, 255, 0)):
    """
    Draw connected full-body skeletal lines between anatomical joints.
    """
    connections = [
        (11, 13), (13, 15),
        (12, 14), (14, 16),
        (11, 12),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27),
        (24, 26), (26, 28),
    ]

    for start_idx, end_idx in connections:
        pt1 = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
        pt2 = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
        cv2.line(frame, pt1, pt2, color, 3, cv2.LINE_AA)

    for idx in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
        pt = (int(landmarks[idx].x * w), int(landmarks[idx].y * h))
        cv2.circle(frame, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 7, color, 2, cv2.LINE_AA)


def get_webcam(preferred_indices=(0, 1), fallback_range=3, target_width=640):
    """
    Initialize and return a high-performance ThreadedCamera instance with automatic fallback.
    Uses asynchronous background frame acquisition and dynamic downscaling to ensure real-time,
    lag-free video even when using wireless/phone cameras.
    """
    candidates = list(preferred_indices)
    for idx in range(fallback_range):
        if idx not in candidates:
            candidates.append(idx)

    for idx in candidates:
        try:
            cam = ThreadedCamera(src=idx, target_width=target_width)
            if cam.isOpened():
                for _ in range(15):
                    ret, test_frame = cam.read()
                    if ret and test_frame is not None:
                        h, w = test_frame.shape[:2]
                        print(f"[FitVision AI] Connected to Camera {idx} ({w}x{h}) [Threaded zero-lag mode active]")
                        return cam, idx
                    time.sleep(0.05)
                cam.release()
        except Exception:
            continue

    print("[FitVision AI] ERROR: Could not initialize any camera.")
    return None, -1
