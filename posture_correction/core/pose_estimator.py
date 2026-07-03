"""
PoseEstimator — wraps YOLOv8 Pose inference.
Returns keypoints as a (17, 2) numpy array and confidences as (17,).
Returns (None, None) if no person is detected.
"""

import numpy as np
from ultralytics import YOLO
from utils.logger import log


class PoseEstimator:
    def __init__(self, model_path: str = "yolov8n-pose.pt", conf: float = 0.5):
        """
        Args:
            model_path: YOLOv8 model file. Options:
                        yolov8n-pose.pt  (nano  — fastest, less accurate)
                        yolov8s-pose.pt  (small — good balance)
                        yolov8m-pose.pt  (medium — most accurate, slower)
            conf: minimum confidence to consider a detection
        """
        log.info(f"Loading pose model: {model_path}")
        self.model = YOLO(model_path)
        self.conf = conf
        log.info("Pose model ready.")

    def detect(self, frame: np.ndarray):
        """
        Run inference on a single BGR frame.

        Returns:
            keypoints:   np.ndarray shape (17, 2)  — x,y pixel coords
            confidences: np.ndarray shape (17,)    — per-joint confidence
            OR (None, None) if no person detected
        """
        results = self.model(frame, verbose=False)

        if not results or results[0].keypoints is None:
            return None, None

        kp_data = results[0].keypoints

        # Take the highest-confidence person if multiple detected
        if len(kp_data) == 0:
            return None, None

        # kp_data.xy  shape: (num_persons, 17, 2)
        # kp_data.conf shape: (num_persons, 17)
        xy   = kp_data.xy.cpu().numpy()
        conf = kp_data.conf.cpu().numpy() if kp_data.conf is not None else np.ones((len(xy), 17))

        # Pick person with highest mean confidence
        best_idx = int(np.argmax(conf.mean(axis=1)))
        keypoints   = xy[best_idx]    # (17, 2)
        confidences = conf[best_idx]  # (17,)

        return keypoints, confidences
