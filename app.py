import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile
import time
from collections import Counter

# -------------------------
# Configurable parameters
# -------------------------
MODEL_NAME = "yolov8n.pt"   # Replace with "best.pt" if you trained your own
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
BASE_GREEN = 5
PER_VEHICLE_GREEN = 0.5
MAX_FRAMES_PROCESS = 100000

# -------------------------
# Helper utilities
# -------------------------
@st.cache_resource
def load_model():
    return YOLO(MODEL_NAME)

def normalize_results(results):
    if results is None:
        return None
    if isinstance(results, (list, tuple)):
        return results[0] if len(results) > 0 else None
    return results

def _get_names(res, model):
    names = getattr(res, "names", None)
    return names if names is not None else getattr(model, "names", None)

def count_vehicles(results, model):
    counts = Counter()
    res = normalize_results(results)
    if res is None or not hasattr(res, "boxes"):
        return dict(counts)

    try:
        cls_array = res.boxes.cls.cpu().numpy()
    except Exception:
        cls_array = np.array(res.boxes.cls)

    names = _get_names(res, model)

    for c in cls_array:
        cls_idx = int(c)
        try:
            label = names[cls_idx]
        except Exception:
            label = str(cls_idx)
        if label in VEHICLE_CLASSES:
            counts[label] += 1
    return dict(counts)

def annotate_frame(results, frame, model):
    res = normalize_results(results)
    if res is None:
        return frame
    try:
        return res.plot()
    except Exception:
        return frame

def compute_green_duration(total_vehicles):
    dur = BASE_GREEN + PER_VEHICLE_GREEN * float(total_vehicles)
    return int(round(max(3, min(30, dur))))

# -------------------------
# Traffic Light Class
# -------------------------
class TrafficLight:
    def __init__(self, start_state="RED"):
        self.state = start_state
        self.time_left = 10

    def update(self, vehicle_count):
        if self.time_left > 0:
            self.time_left -= 1
        else:
            if self.state == "RED":
                self.state = "GREEN"
                self.time_left = 10 + min(vehicle_count // 2, 10)
            elif self.state == "GREEN":
                self.state = "YELLOW"
                self.time_left = 3
            elif self.state == "YELLOW":
                self.state = "RED"
                self.time_left = 7

    def render_html(self):
        """Return HTML traffic light with 3 stacked circles"""
        color_map = {
            "RED": "#FF0000",
            "YELLOW": "#FFD700",
            "GREEN": "#00FF00"
        }
        active = self.state
        html = f"""
        <div style="text-align:left; margin-bottom:15px;">
            <h2 style="color:#333; font-size:28px; font-weight:bold;">🚦 TRAFFIC LIGHT</h2>
        </div>
        <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; padding:15px; background:black; border-radius:20px; width:140px;">
            <div style="width:90px; height:90px; border-radius:50%; margin:12px;
                        background-color:{'#FF0000' if active=='RED' else '#330000'}; 
                        display:flex; align-items:center; justify-content:center;
                        font-size:32px; font-weight:bold; color:white;">
                {'0' if active!='RED' else self.time_left}
            </div>
            <div style="width:90px; height:90px; border-radius:50%; margin:12px;
                        background-color:{'#FFD700' if active=='YELLOW' else '#332b00'}; 
                        display:flex; align-items:center; justify-content:center;
                        font-size:32px; font-weight:bold; color:black;">
                {'0' if active!='YELLOW' else self.time_left}
            </div>
            <div style="width:90px; height:90px; border-radius:50%; margin:12px;
                        background-color:{'#00FF00' if active=='GREEN' else '#003300'}; 
                        display:flex; align-items:center; justify-content:center;
                        font-size:32px; font-weight:bold; color:white;">
                {'0' if active!='GREEN' else self.time_left}
            </div>
        </div>
        """
        return html

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Smart Traffic Management System for Emission Reduction", layout="wide")
st.title("🚦 AI Smart Traffic Management System for Emission Reduction")

col_left, col_right = st.columns([2, 1])

with col_left:
    st.markdown("### Input Source")
    input_mode = st.radio("Choose input:", ("Image Upload", "Video Upload (.mp4)", "Webcam (local)"))

    with st.spinner("Loading YOLO model..."):
        model = load_model()
    st.success("Model loaded ✅")

    # ---------------- IMAGE MODE ----------------
    if input_mode == "Image Upload":
        uploaded_image = st.file_uploader("Upload image (jpg, png)", type=["jpg", "jpeg", "png"])
        if uploaded_image is not None:
            image = Image.open(uploaded_image).convert("RGB")
            frame = np.array(image)[:, :, ::-1]
            results = model(frame)
            counts = count_vehicles(results, model)
            total_vehicles = sum(counts.values())

            annotated = annotate_frame(results, frame, model)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected Vehicles", use_container_width=True)

            st.subheader(f"🚗 Total Vehicles: **{total_vehicles}**")
            st.json({k: f"**{v}**" for k, v in counts.items()})

            # Traffic light: start GREEN and cycle once to RED
            traffic_light = TrafficLight(start_state="GREEN")
            duration = compute_green_duration(total_vehicles)
            countdown_placeholder = st.empty()

            # cycle through GREEN → YELLOW → RED
            for cycle in range(3):
                for t in range(duration, -1, -1):
                    traffic_light.time_left = t
                    countdown_placeholder.markdown(traffic_light.render_html(), unsafe_allow_html=True)
                    time.sleep(0.7)  # faster timer
                traffic_light.update(total_vehicles)

    # ---------------- VIDEO MODE ----------------
    elif input_mode == "Video Upload (.mp4)":
        uploaded_video = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])
        use_demo = st.checkbox("Use demo video file (data/samples/traffic_demo.mp4)", value=False)
        start_btn = st.button("▶ Start Video Detection")
        pause_btn = st.button("⏸ Pause/Play Toggle")

        if "paused" not in st.session_state:
            st.session_state["paused"] = False

        if pause_btn:
            st.session_state["paused"] = not st.session_state["paused"]

        if uploaded_video is None and not use_demo:
            st.info("Upload a video or check 'Use demo video file'.")
        elif start_btn:
            if uploaded_video is not None:
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_video.read())
                video_path = tfile.name
            else:
                video_path = "./data/samples/traffic_demo.mp4"

            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            stframe = st.empty()
            counts_placeholder = st.empty()
            light_placeholder = st.empty()
            traffic_light = TrafficLight()
            frame_count = 0

            try:
                while cap.isOpened() and frame_count < MAX_FRAMES_PROCESS:
                    if st.session_state["paused"]:
                        time.sleep(0.1)
                        continue
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_count += 1
                    results = model(frame)
                    counts = count_vehicles(results, model)
                    total_vehicles = sum(counts.values())
                    annotated = annotate_frame(results, frame, model)

                    if frame_count % int(fps) == 0:
                        traffic_light.update(total_vehicles)

                    stframe.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                    counts_placeholder.subheader(f"🚗 Total Vehicles: **{total_vehicles}**")
                    counts_placeholder.json({k: f"**{v}**" for k, v in counts.items()})
                    light_placeholder.markdown(traffic_light.render_html(), unsafe_allow_html=True)

                    time.sleep(1.0 / fps)
            finally:
                cap.release()

    # ---------------- WEBCAM MODE ----------------
    elif input_mode == "Webcam (local)":
        st.write("⚠ Webcam works only locally")
        start_cam = st.button("▶ Start Webcam")
        stop_cam = st.button("⏹ Stop Webcam")

        if "cam_running" not in st.session_state:
            st.session_state["cam_running"] = False

        if start_cam:
            st.session_state["cam_running"] = True
        if stop_cam:
            st.session_state["cam_running"] = False

        if st.session_state["cam_running"]:
            cap = cv2.VideoCapture(0)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            stframe = st.empty()
            counts_placeholder = st.empty()
            light_placeholder = st.empty()
            traffic_light = TrafficLight()
            frame_count = 0

            try:
                while st.session_state["cam_running"]:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Cannot access webcam")
                        break
                    frame_count += 1
                    results = model(frame)
                    counts = count_vehicles(results, model)
                    total_vehicles = sum(counts.values())
                    annotated = annotate_frame(results, frame, model)

                    if frame_count % int(fps) == 0:
                        traffic_light.update(total_vehicles)

                    stframe.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                    counts_placeholder.subheader(f"🚗 Total Vehicles: **{total_vehicles}**")
                    counts_placeholder.json({k: f"**{v}**" for k, v in counts.items()})
                    light_placeholder.markdown(traffic_light.render_html(), unsafe_allow_html=True)

                    time.sleep(1.0 / fps)
            finally:
                cap.release()
                st.session_state["cam_running"] = False

with col_right:
    st.markdown("## Settings")
    base = st.number_input("Base green seconds", min_value=1, max_value=30, value=BASE_GREEN, step=1)
    per_vehicle = st.number_input("Extra sec per vehicle", min_value=0.0, max_value=5.0, value=PER_VEHICLE_GREEN, step=0.1)

    globals()['BASE_GREEN'] = int(base)
    globals()['PER_VEHICLE_GREEN'] = float(per_vehicle)

st.caption("Built for local/demo use. No data is saved.")
