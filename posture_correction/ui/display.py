"""
Display — renders the annotated video frame.

Draws:
  - Skeleton overlay (color-coded by form quality)
  - Joint angle values at key joints
  - HUD: exercise name, rep count, form score, FPS
  - Correction messages panel
"""

import cv2
import numpy as np
from core.keypoint_schema import SKELETON_CONNECTIONS, KP


# Color constants (BGR)
GREEN  = (0, 220, 100)
YELLOW = (0, 200, 220)
RED    = (60, 60, 230)
WHITE  = (240, 240, 240)
GRAY   = (160, 160, 160)
BLACK  = (0, 0, 0)
DARK   = (20, 20, 20)
TEAL   = (180, 200, 0)


class Display:
    def render(self, frame, keypoints, confidences, angles, corrections,
               form_score, rep_state, fps, exercise_name) -> np.ndarray:
        """Main render call — returns annotated frame."""
        frame = frame.copy()

        # Draw skeleton
        self._draw_skeleton(frame, keypoints, confidences, form_score)

        # Draw angle labels at key joints
        self._draw_angles(frame, keypoints, angles, exercise_name)

        # Draw HUD (top bar)
        self._draw_hud(frame, exercise_name, rep_state, form_score, fps)

        # Draw corrections panel (bottom)
        self._draw_corrections(frame, corrections)

        return frame

    def render_no_detection(self, frame) -> np.ndarray:
        frame = frame.copy()
        self._overlay_text(frame, "No person detected", (20, 40), scale=0.8, color=YELLOW)
        return frame

    # ── Skeleton ─────────────────────────────────────────────────────────────

    def _draw_skeleton(self, frame, kp, conf, form_score):
        # Color based on form score
        if form_score > 0.85:
            joint_color = GREEN
        elif form_score > 0.6:
            joint_color = YELLOW
        else:
            joint_color = RED

        h, w = frame.shape[:2]
        CONF_THRESHOLD = 0.4

        # Draw connections
        for (i, j) in SKELETON_CONNECTIONS:
            if conf[i] > CONF_THRESHOLD and conf[j] > CONF_THRESHOLD:
                x1, y1 = int(kp[i][0]), int(kp[i][1])
                x2, y2 = int(kp[j][0]), int(kp[j][1])
                if 0 < x1 < w and 0 < y1 < h and 0 < x2 < w and 0 < y2 < h:
                    cv2.line(frame, (x1, y1), (x2, y2), joint_color, 2, cv2.LINE_AA)

        # Draw joints
        for i in range(17):
            if conf[i] > CONF_THRESHOLD:
                x, y = int(kp[i][0]), int(kp[i][1])
                if 0 < x < w and 0 < y < h:
                    cv2.circle(frame, (x, y), 5, joint_color, -1, cv2.LINE_AA)
                    cv2.circle(frame, (x, y), 5, WHITE, 1, cv2.LINE_AA)

    # ── Angle labels ─────────────────────────────────────────────────────────

    ANGLE_DISPLAY = {
        "squat":    ["left_knee", "right_knee", "spine_lean"],
        "deadlift": ["left_hip", "right_hip", "spine_lean"],
        "pushup":   ["left_elbow", "right_elbow"],
        "lunge":    ["left_knee", "right_knee", "spine_lean"],
    }

    # Joint to place the label near
    ANGLE_JOINT = {
        "left_knee":    KP["left_knee"],
        "right_knee":   KP["right_knee"],
        "left_hip":     KP["left_hip"],
        "right_hip":    KP["right_hip"],
        "left_elbow":   KP["left_elbow"],
        "right_elbow":  KP["right_elbow"],
        "spine_lean":   KP["left_hip"],
    }

    def _draw_angles(self, frame, kp, angles, exercise_name):
        display_keys = self.ANGLE_DISPLAY.get(exercise_name, [])
        for key in display_keys:
            val = angles.get(key)
            if val is None:
                continue
            joint_idx = self.ANGLE_JOINT.get(key)
            if joint_idx is None:
                continue
            x, y = int(kp[joint_idx][0]) + 8, int(kp[joint_idx][1]) - 8
            label = f"{key.split('_')[0][:1].upper()} {int(val)}°"
            self._overlay_text(frame, label, (x, y), scale=0.5, color=TEAL)

    # ── HUD ──────────────────────────────────────────────────────────────────

    def _draw_hud(self, frame, exercise_name, rep_state, form_score, fps):
        h, w = frame.shape[:2]

        # Semi-transparent top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 55), DARK, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Exercise name
        self._overlay_text(frame, exercise_name.upper(), (14, 32),
                           scale=0.8, color=WHITE, thickness=2)

        # Rep count
        rep_text = f"Reps: {rep_state.total_reps}"
        self._overlay_text(frame, rep_text, (w // 2 - 40, 32), scale=0.8, color=GREEN)

        # Form score bar
        score_pct = int(form_score * 100)
        score_color = GREEN if score_pct > 85 else (YELLOW if score_pct > 60 else RED)
        bar_x, bar_y, bar_w, bar_h = w - 160, 16, 140, 14
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), GRAY, -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * form_score), bar_y + bar_h), score_color, -1)
        self._overlay_text(frame, f"Form {score_pct}%", (bar_x, bar_y + bar_h + 12), scale=0.45, color=score_color)

        # FPS
        self._overlay_text(frame, f"{fps:.0f} FPS", (w - 70, bar_y + bar_h + 12), scale=0.45, color=GRAY)

    # ── Corrections panel ─────────────────────────────────────────────────────

    def _draw_corrections(self, frame, corrections):
        if not corrections:
            return
        h, w = frame.shape[:2]
        panel_h = 28 * len(corrections) + 10
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - panel_h - 4), (w, h), DARK, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        for i, msg in enumerate(corrections):
            y = h - panel_h + 22 + i * 28
            # Red dot indicator
            cv2.circle(frame, (14, y - 4), 5, RED, -1)
            self._overlay_text(frame, msg, (26, y), scale=0.55, color=WHITE)

    # ── Helper ────────────────────────────────────────────────────────────────

    def _overlay_text(self, frame, text, pos, scale=0.6, color=WHITE, thickness=1):
        x, y = pos
        # Shadow for readability
        cv2.putText(frame, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, BLACK, thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)
