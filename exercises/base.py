from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class ExerciseFeedback:
    """
    Standardized feedback container passed from an exercise engine to the HUD renderer.
    """
    exercise_name: str
    counter: int
    stage: str
    live_form_score: int
    last_rep_score: Optional[int]
    form_metrics: List[Tuple[str, str, Tuple[int, int, int]]] = field(default_factory=list)
    angle_metrics: List[Tuple[str, int]] = field(default_factory=list)
    feedback_message: str = "Ready"
    skeleton_color: Tuple[int, int, int] = (0, 255, 0)


class BaseExercise(ABC):
    """
    Abstract base class for all exercise tracking and form analysis engines.
    """

    def __init__(self, name: str):
        self.name = name
        self.counter = 0
        self.stage = "up"
        self.down_frames = 0
        self.up_frames = 0
        self.live_form_score = 100
        self.last_rep_score: Optional[int] = None
        self.rep_scores: List[int] = []

    def reset(self):
        """Reset exercise repetition count, stage, and form tracking history."""
        self.counter = 0
        self.stage = "up"
        self.down_frames = 0
        self.up_frames = 0
        self.live_form_score = 100
        self.last_rep_score = None
        self.rep_scores.clear()

    @staticmethod
    def get_pt(landmark, w: int, h: int) -> Tuple[float, float]:
        """Convert normalized MediaPipe landmark coordinates to pixel coordinates."""
        return (landmark.x * w, landmark.y * h)

    @abstractmethod
    def process(self, landmarks, w: int, h: int) -> ExerciseFeedback:
        """
        Process pose landmarks for the current frame, update repetitions and form evaluation.

        Args:
            landmarks: List of MediaPipe pose landmarks for detected subject.
            w: Frame width in pixels.
            h: Frame height in pixels.

        Returns:
            ExerciseFeedback with updated repetitions, stages, scores, and HUD metrics.
        """
        pass
