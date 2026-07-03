import streamlit as st
import cv2
import numpy as np
import time
from ultralytics import YOLO
from core.angle_calculator import AngleCalculator
from exercises.exercise_manager import ExerciseManager
from feedback.rep_counter import RepCounter
from ui.display import Display

st.set_page_config(page_title="Posture Correction System", layout="wide")
st.title("💪 Real-Time Workout Posture Correction")

# Sidebar controls
exercise = st.sidebar.selectbox("Exercise", ["squat", "deadlift", "pushup", "lunge"])
run = st.sidebar.toggle("Start Camera", value=False)
st.sidebar.markdown("---")
st.sidebar.markdown("Press **Stop** to end session")

# Load models once
@st.cache_resource
def load_models(exercise_name):
    return (
        YOLO("yolov8n-pose.pt"),
        AngleCalculator(),
        ExerciseManager(exercise_name),
        RepCounter(exercise_name),
        Display(),
    )

model, angle_calc, exercise_mgr, rep_counter, display = load_models(exercise)

# Layout
col1, col2 = st.columns([3, 1])
frame_placeholder = col1.empty()

with col2:
    st.markdown("### 📊 Live Stats")
    rep_box    = st.empty()
    score_box  = st.empty()
    fps_box    = st.empty()
    st.markdown("---")
    st.markdown("### ⚠️ Corrections")
    correction_box = st.empty()

if run:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    frame_times = []

    while run:
        t_start = time.time()
        ret, frame = cap.read()
        if not ret:
            st.warning("Camera read failed")
            break

        results = model(frame, verbose=False)
        kp_data = results[0].keypoints

        if kp_data is not None and len(kp_data) > 0:
            xy   = kp_data.xy.cpu().numpy()
            conf = kp_data.conf.cpu().numpy() if kp_data.conf is not None else np.ones((len(xy), 17))
            best = int(np.argmax(conf.mean(axis=1)))
            keypoints   = xy[best]
            confidences = conf[best]

            angles      = angle_calc.compute_all(keypoints)
            corrections, form_score = exercise_mgr.evaluate(keypoints, angles)
            rep_state   = rep_counter.update(angles)

            elapsed = time.time() - t_start
            frame_times.append(elapsed)
            if len(frame_times) > 30:
                frame_times.pop(0)
            fps = 1.0 / (sum(frame_times) / len(frame_times))

            frame = display.render(
                frame=frame, keypoints=keypoints, confidences=confidences,
                angles=angles, corrections=corrections, form_score=form_score,
                rep_state=rep_state, fps=fps, exercise_name=exercise,
            )

            # Update stats panel
            rep_box.metric("Reps", rep_state.total_reps)
            score_box.metric("Form Score", f"{int(form_score * 100)}%")
            fps_box.metric("FPS", f"{fps:.0f}")
            if corrections:
                correction_box.error("\n\n".join(f"• {c}" for c in corrections))
            else:
                correction_box.success("✅ Good form!")
        else:
            frame = display.render_no_detection(frame)

        # Convert BGR→RGB for Streamlit
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

    cap.release()
else:
    frame_placeholder.info("👈 Toggle **Start Camera** to begin")