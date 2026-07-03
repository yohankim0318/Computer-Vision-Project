"""
RepCounter — tracks exercise repetitions using a state machine.

State machine per exercise:
  SQUAT:    UP (knee ~170°) ↔ DOWN (knee < 100°)
  DEADLIFT: UP (hip ~170°)  ↔ DOWN (hip < 120°)
  PUSHUP:   UP (elbow ~160°) ↔ DOWN (elbow < 90°)
  LUNGE:    UP (knee ~170°) ↔ DOWN (knee < 110°)

A rep is counted on the transition: DOWN → UP
"""

from dataclasses import dataclass, field
from utils.logger import log


@dataclass
class RepState:
    total_reps: int = 0
    phase: str = "up"        # "up" or "down"
    just_completed: bool = False   # True for one frame when rep finishes


# Thresholds per exercise: (primary_angle_key, up_threshold, down_threshold)
REP_CONFIG = {
    "squat":    ("knee_avg",       160, 100),
    "deadlift": ("left_hip",       155, 120),
    "pushup":   ("left_elbow",     155,  95),
    "lunge":    ("knee_avg",       160, 110),
}


class RepCounter:
    def __init__(self, exercise: str):
        if exercise not in REP_CONFIG:
            raise ValueError(f"No rep config for exercise: {exercise}")
        self.angle_key, self.up_thresh, self.down_thresh = REP_CONFIG[exercise]
        self.state = RepState()
        self.total_reps = 0
        log.info(f"RepCounter: tracking '{self.angle_key}' | up>{self.up_thresh}° down<{self.down_thresh}°")

    def update(self, angles: dict) -> RepState:
        """Call every frame. Returns updated RepState."""
        angle = angles.get(self.angle_key, 180)
        self.state.just_completed = False

        if self.state.phase == "up" and angle < self.down_thresh:
            self.state.phase = "down"

        elif self.state.phase == "down" and angle > self.up_thresh:
            self.state.phase = "up"
            self.state.total_reps += 1
            self.total_reps = self.state.total_reps
            self.state.just_completed = True
            log.info(f"Rep completed! Total: {self.total_reps}")

        return self.state
