"""
ExerciseManager — loads and delegates to the correct exercise evaluator.
"""

from exercises.squat import SquatEvaluator
from exercises.deadlift import DeadliftEvaluator
from exercises.pushup import PushupEvaluator
from exercises.lunge import LungeEvaluator
from utils.logger import log

EVALUATORS = {
    "squat":    SquatEvaluator,
    "deadlift": DeadliftEvaluator,
    "pushup":   PushupEvaluator,
    "lunge":    LungeEvaluator,
}


class ExerciseManager:
    def __init__(self, exercise_name: str):
        if exercise_name not in EVALUATORS:
            raise ValueError(f"Unknown exercise: {exercise_name}. Choose from {list(EVALUATORS.keys())}")
        self.evaluator = EVALUATORS[exercise_name]()
        log.info(f"Exercise evaluator loaded: {exercise_name}")

    def evaluate(self, keypoints, angles: dict) -> tuple[list[str], float]:
        """
        Returns:
            corrections: list of feedback strings (empty = good form)
            form_score:  float 0.0–1.0 (1.0 = perfect form)
        """
        return self.evaluator.evaluate(keypoints, angles)
