"""
PosturePipeline — threaded version for macOS.
Camera read runs continuously in background thread.
YOLO inference runs on latest frame only, never blocking the capture loop.
"""

import cv2
import time
import threading
import numpy as np
from ultralytics import YOLO
from core.angle_calculator import AngleCalculator
from exercises.exercise_manager import ExerciseManager
from feedback.feedback_engine import FeedbackEngine
from feedback.rep_counter import RepCounter
from ui.display import Display
from data.session_logger import SessionLogger
from utils.logger import log


class FrameGrabber(threading.Thread):
    """Continuously grabs frames in background so buffer never fills up."""
    def __init__(self, source):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.ret = False
        self.lock = threading.Lock()
        self.running = True

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame

    def get_frame(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        self.cap.release()


class PosturePipeline:
    def __init__(self, source, exercise, model_path, conf_threshold, audio_enabled):
        self.source = source
        self.exercise_name = exercise
        self.conf_threshold = conf_threshold

        log.info("Initializing modules...")
        self.model = YOLO(model_path)
        self.angle_calc = AngleCalculator()
        self.exercise_mgr = ExerciseManager(exercise)
        self.feedback = FeedbackEngine(audio_enabled=audio_enabled)
        self.rep_counter = RepCounter(exercise)
        self.display = Display()
        self.session = SessionLogger(exercise)
        self.frame_times = []

    def run(self):
        grabber = FrameGrabber(self.source)
        grabber.start()
        time.sleep(0.5)  # let grabber fill first frame

        cv2.namedWindow("Posture Correction System", cv2.WINDOW_NORMAL)
        log.info("Pipeline running. Press Q to quit.")

        try:
            while True:
                t_start = time.time()

                ret, frame = grabber.get_frame()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                # YOLO inference on latest frame
                results = self.model(frame, verbose=False)
                kp_data = results[0].keypoints

                if kp_data is not None and len(kp_data) > 0:
                    xy   = kp_data.xy.cpu().numpy()
                    conf = kp_data.conf.cpu().numpy() if kp_data.conf is not None else np.ones((len(xy), 17))
                    best = int(np.argmax(conf.mean(axis=1)))
                    keypoints   = xy[best]
                    confidences = conf[best]

                    angles = self.angle_calc.compute_all(keypoints)
                    corrections, form_score = self.exercise_mgr.evaluate(keypoints, angles)
                    rep_state = self.rep_counter.update(angles)
                    self.feedback.update(corrections, rep_state)
                    self.session.log_frame(angles, form_score, rep_state)

                    fps = self._compute_fps(t_start)
                    frame = self.display.render(
                        frame=frame,
                        keypoints=keypoints,
                        confidences=confidences,
                        angles=angles,
                        corrections=corrections,
                        form_score=form_score,
                        rep_state=rep_state,
                        fps=fps,
                        exercise_name=self.exercise_name,
                    )
                else:
                    frame = self.display.render_no_detection(frame)

                cv2.imshow("Posture Correction System", frame)
                if cv2.waitKey(20) & 0xFF == ord("q"):
                    break

        finally:
            grabber.stop()
            cv2.destroyAllWindows()
            self.session.save()
            log.info(f"Session saved. Total reps: {self.rep_counter.total_reps}")

    def _compute_fps(self, t_start):
        elapsed = time.time() - t_start
        self.frame_times.append(elapsed)
        if len(self.frame_times) > 30:
            self.frame_times.pop(0)
        avg = sum(self.frame_times) / len(self.frame_times)
        return 1.0 / avg if avg > 0 else 0