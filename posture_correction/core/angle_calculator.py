"""
AngleCalculator — computes joint angles from keypoints.

Uses the law of cosines / arctan2 to get the angle at joint B
given three points A → B → C.
"""

import numpy as np
from core.keypoint_schema import KP
from utils.logger import log


def angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Calculate the angle (degrees) at point B formed by A-B-C.

    Args:
        a, b, c: (x, y) coordinate arrays

    Returns:
        angle in degrees [0, 180]
    """
    a, b, c = np.array(a, dtype=float), np.array(b, dtype=float), np.array(c, dtype=float)

    # Vectors from B to A and B to C
    ba = a - b
    bc = c - b

    # Guard against zero-length vectors (invisible joint)
    if np.linalg.norm(ba) == 0 or np.linalg.norm(bc) == 0:
        return 0.0

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosine = np.clip(cosine, -1.0, 1.0)  # numerical safety
    return float(np.degrees(np.arccos(cosine)))


class AngleCalculator:
    """
    Computes a dictionary of named joint angles from a (17, 2) keypoints array.
    All angles are in degrees.
    """

    def compute_all(self, kp: np.ndarray) -> dict:
        """
        Args:
            kp: (17, 2) array of (x, y) pixel coordinates

        Returns:
            dict of angle_name → float (degrees)
        """
        angles = {}

        # Helper: get point by name
        def p(name):
            return kp[KP[name]]

        # ── Lower body ──────────────────────────────────────────────────────
        # Knee angles (hip → knee → ankle)
        angles["left_knee"]  = angle_between(p("left_hip"),  p("left_knee"),  p("left_ankle"))
        angles["right_knee"] = angle_between(p("right_hip"), p("right_knee"), p("right_ankle"))
        angles["knee_avg"]   = (angles["left_knee"] + angles["right_knee"]) / 2

        # Hip angles (shoulder → hip → knee)
        angles["left_hip"]  = angle_between(p("left_shoulder"),  p("left_hip"),  p("left_knee"))
        angles["right_hip"] = angle_between(p("right_shoulder"), p("right_hip"), p("right_knee"))

        # Ankle dorsiflexion (knee → ankle → toe approximated by shin angle)
        angles["left_ankle"]  = angle_between(p("left_knee"),  p("left_ankle"),  p("left_knee") + np.array([0, 50]))
        angles["right_ankle"] = angle_between(p("right_knee"), p("right_ankle"), p("right_knee") + np.array([0, 50]))

        # ── Upper body ───────────────────────────────────────────────────────
        # Elbow angles (shoulder → elbow → wrist)
        angles["left_elbow"]  = angle_between(p("left_shoulder"),  p("left_elbow"),  p("left_wrist"))
        angles["right_elbow"] = angle_between(p("right_shoulder"), p("right_elbow"), p("right_wrist"))

        # Shoulder angles (hip → shoulder → elbow)
        angles["left_shoulder"]  = angle_between(p("left_hip"),  p("left_shoulder"),  p("left_elbow"))
        angles["right_shoulder"] = angle_between(p("right_hip"), p("right_shoulder"), p("right_elbow"))

        # ── Spine / torso lean ───────────────────────────────────────────────
        # Spine angle: vertical vs shoulder-hip vector
        mid_shoulder = (p("left_shoulder") + p("right_shoulder")) / 2
        mid_hip      = (p("left_hip") + p("right_hip")) / 2
        vertical_ref = mid_hip + np.array([0, -100])  # point directly above hip
        angles["spine_lean"] = angle_between(mid_shoulder, mid_hip, vertical_ref)

        # ── Symmetry checks ──────────────────────────────────────────────────
        angles["knee_symmetry"] = abs(angles["left_knee"] - angles["right_knee"])
        angles["hip_symmetry"]  = abs(angles["left_hip"]  - angles["right_hip"])

        return angles
