"""
ML Training Data Collector (Phase 3 tool)

Records labeled keypoint sequences to CSV for training your classifier.
Run this to build your dataset:

    python data/collect_training_data.py --exercise squat --label good
    python data/collect_training_data.py --exercise squat --label bad

Controls:
    SPACE — toggle recording on/off
    Q     — quit and save
"""

import argparse
import cv2
import csv
import time
import numpy as np
from core.pose_estimator import PoseEstimator
from core.angle_calculator import AngleCalculator
from ui.display import Display


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", required=True, choices=["squat", "deadlift", "pushup", "lunge"])
    parser.add_argument("--label",    required=True, choices=["good", "bad"])
    parser.add_argument("--source",   default=0)
    parser.add_argument("--output",   default=None)
    args = parser.parse_args()

    source = int(args.source) if str(args.source).isdigit() else args.source
    output_file = args.output or f"data/{args.exercise}_{args.label}_{int(time.time())}.csv"

    estimator  = PoseEstimator()
    angle_calc = AngleCalculator()
    display    = Display()

    cap = cv2.VideoCapture(source)
    recording = False
    rows = []

    print(f"\nCollecting: exercise={args.exercise}  label={args.label}")
    print("Press SPACE to start/stop recording | Q to quit and save\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        kp, conf = estimator.detect(frame)
        if kp is not None:
            angles = angle_calc.compute_all(kp)

            if recording:
                row = {
                    "exercise": args.exercise,
                    "label":    args.label,
                    "timestamp": time.time(),
                    **{k: round(v, 2) for k, v in angles.items()},
                    # Flatten keypoints too (useful for LSTM input)
                    **{f"kp_{i}_x": round(kp[i][0], 1) for i in range(17)},
                    **{f"kp_{i}_y": round(kp[i][1], 1) for i in range(17)},
                }
                rows.append(row)

            # Show status
            status = "● REC" if recording else "○ PAUSED"
            color = (0, 60, 230) if recording else (160, 160, 160)
            cv2.putText(frame, f"{status}  [{len(rows)} frames]", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Data Collection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            recording = not recording
            print(f"Recording {'started' if recording else 'paused'}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if rows:
        with open(output_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {len(rows)} frames → {output_file}")
    else:
        print("No data recorded.")


if __name__ == "__main__":
    main()
