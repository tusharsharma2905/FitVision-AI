from exercises.base import BaseExercise, ExerciseFeedback
from exercises.squat import SquatExercise
from exercises.pushup import PushUpExercise
from exercises.lunge import LungeExercise
from exercises.bicep_curl import BicepCurlExercise
from exercises.shoulder_press import ShoulderPressExercise

EXERCISE_CLASSES = [
    SquatExercise,
    PushUpExercise,
    LungeExercise,
    BicepCurlExercise,
    ShoulderPressExercise,
]

EXERCISE_REGISTRY = {
    "squat": SquatExercise,
    "squats": SquatExercise,
    "pushup": PushUpExercise,
    "pushups": PushUpExercise,
    "lunge": LungeExercise,
    "lunges": LungeExercise,
    "bicep_curl": BicepCurlExercise,
    "bicep_curls": BicepCurlExercise,
    "curl": BicepCurlExercise,
    "curls": BicepCurlExercise,
    "shoulder_press": ShoulderPressExercise,
    "press": ShoulderPressExercise,
}


def create_exercise(identifier) -> BaseExercise:
    """
    Factory function to instantiate an exercise by name or index.

    Args:
        identifier: int (0 to 4) or str ('squat', 'pushup', etc.)
    """
    if isinstance(identifier, int):
        idx = identifier % len(EXERCISE_CLASSES)
        return EXERCISE_CLASSES[idx]()

    clean_name = str(identifier).strip().lower().replace("-", "_").replace(" ", "_")
    exercise_cls = EXERCISE_REGISTRY.get(clean_name, SquatExercise)
    return exercise_cls()
