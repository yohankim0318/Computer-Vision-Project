# Real-Time 3D Workout Posture Correction System

Graduation project — Waseda University, Ishikawa Lab  
Computer Vision + AI — YOLOv8 Pose Estimation

---

## Project Structure

```
posture_correction/
├── main.py                        # Entry point
├── requirements.txt
│
├── core/
│   ├── pipeline.py                # Main loop (camera → display)
│   ├── pose_estimator.py          # YOLOv8 wrapper
│   ├── angle_calculator.py        # Joint angle math
│   └── keypoint_schema.py         # COCO 17-keypoint mapping
│
├── exercises/
│   ├── exercise_manager.py        # Loads correct evaluator
│   ├── squat.py                   # Squat rules & thresholds
│   ├── deadlift.py
│   ├── pushup.py
│   └── lunge.py
│
├── feedback/
│   ├── feedback_engine.py         # Audio + visual feedback, debounce
│   └── rep_counter.py             # State machine rep counting
│
├── ui/
│   └── display.py                 # OpenCV frame rendering
│
├── data/
│   ├── session_logger.py          # SQLite session recording
│   ├── collect_training_data.py   # ML dataset collection tool
│   └── sessions.db                # Auto-created on first run
│
├── models/
│   ├── train_classifier.py        # Train RF or LSTM classifier
│   └── saved/                     # Trained model files (.pkl / .pt)
│
└── utils/
    └── logger.py
```

---

## Setup

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. YOLOv8 will auto-download the model on first run
```

---

## Run

```bash
# Webcam — squat mode
python main.py --exercise squat

# Video file
python main.py --source data/videos/squat_test.mp4 --exercise squat

# DroidCam (replace IP with your phone's IP)
python main.py --source http://192.168.1.5:4747/video --exercise squat

# No audio
python main.py --exercise deadlift --no-audio

# More accurate model (slower)
python main.py --model yolov8s-pose.pt --exercise squat
```

---

## Phase 3 — Collect ML Training Data

```bash
# Record "good" form squats
python data/collect_training_data.py --exercise squat --label good

# Record "bad" form squats
python data/collect_training_data.py --exercise squat --label bad

# Train Random Forest
python models/train_classifier.py --data "data/squat_*.csv" --exercise squat --model rf

# Train LSTM (thesis model)
python models/train_classifier.py --data "data/squat_*.csv" --exercise squat --model lstm
```

---

## Controls (during live run)

| Key | Action |
|-----|--------|
| Q   | Quit   |
| SPACE (collect mode) | Toggle recording |

---

## Architecture

```
Camera Input
    ↓
YOLOv8 Pose Estimation (pose_estimator.py)
    ↓
Keypoint Extraction — (17, 2) x,y array
    ↓
Joint Angle Calculation (angle_calculator.py)
    ↓
Form Evaluation — Rules / ML Model (exercises/)
    ↓
Feedback Engine — Visual + Text + Audio (feedback/)
    ↓
Display Output (ui/display.py)
    ↓
Session Logging (data/session_logger.py)
```

---

## Supported Exercises

| Exercise | Key Angles Monitored |
|----------|---------------------|
| Squat    | Knee depth, spine lean, knee valgus, symmetry |
| Deadlift | Back rounding, hip hinge, neck alignment |
| Push-up  | Elbow depth, hip plank alignment, elbow flare |
| Lunge    | Front knee angle, torso upright, knee over toe |
