"""
DeadliftEvaluator — rule-based form analysis for deadlifts.

Key danger points:
  - Rounded lower back (spine hyperflexion)
  - Bar path drifting away from body
  - Hips rising faster than shoulders (good morning pattern)
  - Neck hyperextension
"""

from core.keypoint_schema import KP
import numpy as np


class DeadliftEvaluator:
    SPINE_LEAN_MAX    = 70   # degrees from vertical — more than this = rounding
    HIP_ANGLE_MIN     = 50   # hip angle at setup should be open enough
    SPINE_NEUTRAL_MAX = 35   # ideally spine stays fairly neutral

    def evaluate(self, keypoints, angles: dict) -> tuple[list[str], float]:
        corrections = []
        scores = []

        # ── Rule 1: Back rounding (spine lean) ──────────────────────────
        spine_lean = angles.get("spine_lean", 0)
        if spine_lean > self.SPINE_LEAN_MAX:
            corrections.append("Keep your back straight — you are rounding your lower back")
            scores.append(max(0, 1 - (spine_lean - self.SPINE_LEAN_MAX) / 30))
        else:
            scores.append(1.0)

        # ── Rule 2: Hip hinge check ──────────────────────────────────────
        left_hip  = angles.get("left_hip", 180)
        right_hip = angles.get("right_hip", 180)
        hip_avg   = (left_hip + right_hip) / 2

        if hip_avg > 160:  # hips too straight — not hinging
            corrections.append("Hinge at the hips — push your hips back more")
            scores.append(0.6)
        else:
            scores.append(1.0)

        # ── Rule 3: Knee bend at setup ───────────────────────────────────
        knee_avg = angles.get("knee_avg", 180)
        if knee_avg > 165:
            corrections.append("Bend your knees slightly at the start")
            scores.append(0.7)
        else:
            scores.append(1.0)

        # ── Rule 4: Neck alignment ───────────────────────────────────────
        neck_issue = self._check_neck(keypoints)
        if neck_issue:
            corrections.append("Keep your neck neutral — don't look up too far")
            scores.append(0.7)
        else:
            scores.append(1.0)

        form_score = sum(scores) / len(scores) if scores else 1.0
        return corrections, form_score

    def _check_neck(self, keypoints) -> bool:
        """Check if nose is excessively forward relative to shoulders."""
        try:
            nose_y      = keypoints[KP["nose"]][1]
            l_shoulder_y = keypoints[KP["left_shoulder"]][1]
            r_shoulder_y = keypoints[KP["right_shoulder"]][1]
            shoulder_y  = (l_shoulder_y + r_shoulder_y) / 2
            # If nose is much higher than expected (extreme neck extension)
            return nose_y < shoulder_y - 120  # threshold in pixels
        except Exception:
            return False
