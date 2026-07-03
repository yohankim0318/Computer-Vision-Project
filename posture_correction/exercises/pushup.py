"""
PushupEvaluator — rule-based form analysis for push-ups.

Key form points:
  - Body stays in a straight plank (no sagging hips or raised hips)
  - Elbows track at correct angle (not flared too wide)
  - Full range of motion (chest near floor at bottom)
"""

from core.keypoint_schema import KP
import numpy as np


class PushupEvaluator:
    ELBOW_BOTTOM_MAX = 90    # elbow should bend to ~90° at bottom
    SPINE_PLANK_MAX  = 20    # spine lean — should stay nearly flat
    HIP_SAG_THRESH   = 30    # hip angle threshold for sagging

    def evaluate(self, keypoints, angles: dict) -> tuple[list[str], float]:
        corrections = []
        scores = []

        # ── Rule 1: Elbow depth (range of motion) ────────────────────────
        elbow_avg = (angles.get("left_elbow", 180) + angles.get("right_elbow", 180)) / 2
        if elbow_avg > 120:  # not low enough
            corrections.append("Lower your chest — bend your elbows more")
            scores.append(max(0, 1 - (elbow_avg - 120) / 60))
        else:
            scores.append(1.0)

        # ── Rule 2: Body plank alignment (hips) ──────────────────────────
        hip_sag = self._check_hip_alignment(keypoints)
        if hip_sag == "sag":
            corrections.append("Engage your core — hips are sagging down")
            scores.append(0.5)
        elif hip_sag == "raised":
            corrections.append("Lower your hips — they are too high (piking)")
            scores.append(0.6)
        else:
            scores.append(1.0)

        # ── Rule 3: Elbow flare ───────────────────────────────────────────
        elbow_flare = self._check_elbow_flare(keypoints)
        if elbow_flare:
            corrections.append("Tuck your elbows slightly — avoid excessive flare")
            scores.append(0.7)
        else:
            scores.append(1.0)

        form_score = sum(scores) / len(scores) if scores else 1.0
        return corrections, form_score

    def _check_hip_alignment(self, keypoints) -> str:
        """Check if hips are sagging or raised compared to shoulder-ankle line."""
        try:
            shoulder_y = (keypoints[KP["left_shoulder"]][1] + keypoints[KP["right_shoulder"]][1]) / 2
            hip_y      = (keypoints[KP["left_hip"]][1] + keypoints[KP["right_hip"]][1]) / 2
            ankle_y    = (keypoints[KP["left_ankle"]][1] + keypoints[KP["right_ankle"]][1]) / 2

            # Expected hip y on straight line from shoulder to ankle
            expected_hip_y = (shoulder_y + ankle_y) / 2
            deviation = hip_y - expected_hip_y  # positive = lower = sagging

            if deviation > 30:
                return "sag"
            elif deviation < -40:
                return "raised"
            return "ok"
        except Exception:
            return "ok"

    def _check_elbow_flare(self, keypoints) -> bool:
        """Elbows should stay relatively close to the body, not flared 90° out."""
        try:
            l_shoulder = keypoints[KP["left_shoulder"]]
            l_elbow    = keypoints[KP["left_elbow"]]
            r_shoulder = keypoints[KP["right_shoulder"]]
            r_elbow    = keypoints[KP["right_elbow"]]

            shoulder_width = abs(l_shoulder[0] - r_shoulder[0])
            elbow_width    = abs(l_elbow[0]    - r_elbow[0])

            # Elbows should not be much wider than shoulders
            return elbow_width > shoulder_width * 1.5
        except Exception:
            return False
