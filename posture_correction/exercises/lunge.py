"""
LungeEvaluator — rule-based form analysis for lunges.
"""

from core.keypoint_schema import KP


class LungeEvaluator:
    FRONT_KNEE_MAX  = 100  # front knee should not extend past 90°
    BACK_KNEE_MIN   = 80   # back knee should drop low
    SPINE_LEAN_MAX  = 30   # torso stays upright

    def evaluate(self, keypoints, angles: dict) -> tuple[list[str], float]:
        corrections = []
        scores = []

        # ── Rule 1: Front knee angle ─────────────────────────────────────
        # The leading leg knee should be ~90° at bottom
        front_knee = min(angles.get("left_knee", 180), angles.get("right_knee", 180))
        if front_knee > self.FRONT_KNEE_MAX:
            corrections.append("Step further forward — front knee should reach 90°")
            scores.append(max(0, 1 - (front_knee - self.FRONT_KNEE_MAX) / 80))
        else:
            scores.append(1.0)

        # ── Rule 2: Torso upright ─────────────────────────────────────────
        spine_lean = angles.get("spine_lean", 0)
        if spine_lean > self.SPINE_LEAN_MAX:
            corrections.append("Keep your torso upright — you are leaning forward")
            scores.append(max(0, 1 - (spine_lean - self.SPINE_LEAN_MAX) / 40))
        else:
            scores.append(1.0)

        # ── Rule 3: Knee over toe ─────────────────────────────────────────
        knee_over_toe = self._check_knee_over_toe(keypoints)
        if knee_over_toe:
            corrections.append("Front knee is too far past your toes — step further out")
            scores.append(0.6)
        else:
            scores.append(1.0)

        form_score = sum(scores) / len(scores) if scores else 1.0
        return corrections, form_score

    def _check_knee_over_toe(self, keypoints) -> bool:
        """Check if knee is excessively past the toe (x-axis comparison)."""
        try:
            left_knee_x  = keypoints[KP["left_knee"]][0]
            left_ankle_x = keypoints[KP["left_ankle"]][0]
            right_knee_x  = keypoints[KP["right_knee"]][0]
            right_ankle_x = keypoints[KP["right_ankle"]][0]
            # Knee x should not be far beyond ankle x in frontal view
            left_over  = abs(left_knee_x  - left_ankle_x)  > 50
            right_over = abs(right_knee_x - right_ankle_x) > 50
            return left_over or right_over
        except Exception:
            return False
