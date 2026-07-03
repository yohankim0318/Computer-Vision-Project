"""
SquatEvaluator — rule-based form analysis for squats.

Key angles monitored:
  - Knee angle:   should reach < 100° at bottom (90° = parallel)
  - Spine lean:   should stay < 45° forward lean
  - Knee symmetry: both knees should track symmetrically
  - Hip angle:    hip crease should drop below knee level

Each rule returns a correction string if violated, or None if OK.
"""

import numpy as np
from core.keypoint_schema import KP


class SquatEvaluator:
    """
    Thresholds are tunable — adjust based on your testing.
    """

    # Angle thresholds
    KNEE_DEPTH_THRESHOLD   = 100   # degrees — below this = good depth
    SPINE_LEAN_MAX         = 50    # degrees — above this = too much forward lean
    KNEE_SYMMETRY_MAX      = 15    # degrees difference — above = knees uneven
    KNEE_CAVE_SPINE_RATIO  = 0.8   # ratio check for knee valgus (advanced)

    def evaluate(self, keypoints, angles: dict) -> tuple[list[str], float]:
        corrections = []
        scores = []

        # ── Rule 1: Squat depth ─────────────────────────────────────────
        knee_avg = angles.get("knee_avg", 180)
        if knee_avg > self.KNEE_DEPTH_THRESHOLD:
            deficit = knee_avg - self.KNEE_DEPTH_THRESHOLD
            if deficit > 30:
                corrections.append("Go deeper — squat below parallel")
            elif deficit > 10:
                corrections.append("A little deeper — aim for parallel")
            scores.append(max(0, 1 - deficit / 90))
        else:
            scores.append(1.0)

        # ── Rule 2: Spine / back lean ────────────────────────────────────
        spine_lean = angles.get("spine_lean", 0)
        if spine_lean > self.SPINE_LEAN_MAX:
            corrections.append("Keep your chest up — back is leaning too far forward")
            scores.append(max(0, 1 - (spine_lean - self.SPINE_LEAN_MAX) / 45))
        else:
            scores.append(1.0)

        # ── Rule 3: Knee symmetry ────────────────────────────────────────
        knee_sym = angles.get("knee_symmetry", 0)
        if knee_sym > self.KNEE_SYMMETRY_MAX:
            corrections.append("Balance your weight evenly — knees are uneven")
            scores.append(max(0, 1 - knee_sym / 30))
        else:
            scores.append(1.0)

        # ── Rule 4: Knee valgus (cave inward) — from hip/knee/ankle positions
        knee_valgus = self._check_knee_valgus(keypoints)
        if knee_valgus:
            corrections.append("Push your knees out — don't let them cave inward")
            scores.append(0.5)
        else:
            scores.append(1.0)

        form_score = sum(scores) / len(scores) if scores else 1.0
        return corrections, form_score

    def _check_knee_valgus(self, keypoints) -> bool:
        """
        Knee valgus: knee x-coordinate is between hip and ankle x-coordinate
        (knees caving inward toward midline).
        """
        try:
            left_hip_x   = keypoints[KP["left_hip"]][0]
            left_knee_x  = keypoints[KP["left_knee"]][0]
            left_ankle_x = keypoints[KP["left_ankle"]][0]

            right_hip_x   = keypoints[KP["right_hip"]][0]
            right_knee_x  = keypoints[KP["right_knee"]][0]
            right_ankle_x = keypoints[KP["right_ankle"]][0]

            # Left knee should be LEFT of left hip (in mirrored camera view)
            left_cave  = left_knee_x  > left_hip_x  + 20
            right_cave = right_knee_x < right_hip_x - 20

            return left_cave or right_cave
        except Exception:
            return False
