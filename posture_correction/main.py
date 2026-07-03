import os
os.environ["OPENCV_VIDEOIO_PRIORITY_AVFOUNDATION"] = "1"
"""
Real-Time 3D Workout Posture Correction System
Entry point — run this to start the system.

Usage:
    python main.py                    # webcam (default)
    python main.py --source 0         # webcam index 0
    python main.py --source video.mp4 # video file
    python main.py --source http://192.168.x.x:4747/video  # DroidCam
    python main.py --exercise squat   # start with specific exercise
"""

import argparse
import cv2
from core.pipeline import PosturePipeline
from utils.logger import log


def parse_args():
    parser = argparse.ArgumentParser(description="Workout Posture Correction System")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file path, or DroidCam URL")
    parser.add_argument("--exercise", default="squat",
                        choices=["squat", "deadlift", "pushup", "lunge"],
                        help="Exercise to evaluate")
    parser.add_argument("--model", default="yolov8n-pose.pt",
                        help="YOLOv8 pose model (n=nano, s=small, m=medium)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Keypoint confidence threshold")
    parser.add_argument("--no-audio", action="store_true",
                        help="Disable audio feedback")
    return parser.parse_args()


def main():
    args = parse_args()

    # Convert source to int if it's a digit (webcam index)
    source = int(args.source) if str(args.source).isdigit() else args.source

    log.info(f"Starting system | exercise={args.exercise} | source={source}")

    pipeline = PosturePipeline(
        source=source,
        exercise=args.exercise,
        model_path=args.model,
        conf_threshold=args.conf,
        audio_enabled=not args.no_audio,
    )
    pipeline.run()


if __name__ == "__main__":
    main()
