# app.py (multi-camera main dashboard)
"""
Streamlit multi-camera dashboard.
- Accepts multiple sources (webcam indices or HTTP MJPEG URLs).
- Single model instance (safe) — processes cameras round-robin.
- Shows per-camera annotated frames and unified analytics.
Requirements:
    pip install streamlit ultralytics opencv-python pillow plotly pandas
Run:
    streamlit run app.py
"""

import streamlit as st
import cv2
import pandas as pd
from ultralytics import YOLO
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import plotly.express as px
import time

# -----------------------------
# CONFIG / Load model
# -----------------------------
MODEL_PATH = "best.pt"  # your model file
model = YOLO(MODEL_PATH)

# CLASS MAP (modify if your model uses different class ids/order)
CLASS_MAP = {
    0: "Hand Raise",
    1: "Writing",
    2: "Reading"
}

# global stats (keeps counts for current session) - now nested per camera
student_stats = {}  # format: { "cam0": {student_id: {...}}, "cam1": {...} }

# -----------------------------
# Utility functions
# -----------------------------
def update_stats(cam_id, student_id, cls):
    if cam_id not in student_stats:
        student_stats[cam_id] = {}
    if student_id not in student_stats[cam_id]:
        student_stats[cam_id][student_id] = {"Reading": 0, "Writing": 0, "Hand Raise": 0, "Points": 0}
    behavior = CLASS_MAP.get(cls, "Unknown")
    student_stats[cam_id][student_id][behavior] += 1
    points_map = {"Reading": 2, "Writing": 3, "Hand Raise": 5}
    student_stats[cam_id][student_id]["Points"] += points_map.get(behavior, 0)

def annotate_frame_with_model(frame, frame_res=(640,360), cam_id="cam0"):
    # Resize and run model on resized frame
    target_w, target_h = frame_res
    small = cv2.resize(frame, (target_w, target_h))
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_small).convert("RGBA")
    draw = ImageDraw.Draw(pil_img)

    # Run model (single-threaded)
    results = model.predict(small, verbose=False)[0]

    # Draw boxes / labels on the small PIL image
    for i, det in enumerate(results.boxes.xyxy):
        x1, y1, x2, y2 = map(int, det)
        cls = int(results.boxes.cls[i])
        label = CLASS_MAP.get(cls, str(cls))

        # simple student id placeholder
        student_id = i + 1
        update_stats(cam_id, student_id, cls)

        box_color = (255, 120, 0, 255)
        text_color = (255, 255, 255, 255)

        try:
            draw.rounded_rectangle([x1, y1, x2, y2], outline=box_color, width=3, radius=8)
        except Exception:
            draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)

        txt = f"{label}"
        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), txt, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        bg_x1 = x1
        bg_y1 = max(0, y1 - text_h - 8)
        bg_x2 = x1 + text_w + 12
        bg_y2 = y1
        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(255, 120, 0, 200))
        draw.text((bg_x1 + 6, bg_y1 + 2), txt, fill=text_color, font=font)

    annotated = np.array(pil_img.convert("RGB"))
    return annotated

def parse_sources(text):
    sources = [s.strip() for s in text.split(",") if s.strip()]
    parsed = []
    for s in sources:
        if s.isdigit():
            parsed.append(int(s))
        else:
            parsed.append(s)
    return parsed

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(layout="wide", page_title="Multi-Cam Classroom Monitoring")
st.title("🎓 Multi-Camera Classroom Monitoring (Main PC)")

# Sidebar
st.sidebar.header("Processing settings")
FRAME_SKIP = st.sidebar.slider("Process 1 frame every N frames (per camera)", min_value=1, max_value=30, value=5)
WIDTH = st.sidebar.selectbox("Inference width (px)", [320, 480, 640, 960], index=2)
HEIGHT = int(WIDTH * 9 / 16)
st.sidebar.caption(f"Inference resolution: {WIDTH}x{HEIGHT}")
RESET_STATS = st.sidebar.button("Reset session stats")
if RESET_STATS:
    student_stats.clear()
    st.sidebar.success("Session stats cleared")

# Tabs
tab1, tab2, tab3 = st.tabs(["📷 Live / Multi-Cam", "📊 Analytics", "🏆 Rankings"])

# --- Tab 1: Live / Multi-Cam ---
with tab1:
    st.header("Inputs: local webcam indices or remote camera URLs")
    st.markdown("Enter sources separated by commas. Examples:\n- `0` (local webcam)\n- `0,1` (two webcams)\n- `http://192.168.1.10:5000/video_feed, http://192.168.1.11:5000/video_feed`")
    sources_text = st.text_input("Camera sources (comma-separated)", value="0")
    use_multi = st.checkbox("Enable multi-camera mode", value=True)
    show_fps = st.checkbox("Show per-camera FPS", value=True)

    display_area = st.empty()
    info_area = st.empty()

    if use_multi:
        camera_sources = parse_sources(sources_text)
        if not camera_sources:
            st.warning("Add at least one camera source.")
        else:
            # open video captures
            caps = []
            for src in camera_sources:
                try:
                    caps.append(cv2.VideoCapture(src))
                except Exception:
                    caps.append(None)

            n = len(caps)
            # create display placeholders in a grid (max 3 columns)
            cols_per_row = 3
            cols = display_area.columns(cols_per_row)
            placeholders = [None] * n
            for i in range(n):
                col = cols[i % cols_per_row]
                placeholders[i] = col.empty()

            frame_counters = [0] * n
            last_times = [cv2.getTickCount()] * n
            fps_displays = [0.0] * n

            try:
                while True:
                    for cam_idx, cap in enumerate(caps):
                        if cap is None or not cap.isOpened():
                            placeholders[cam_idx].text(f"Camera {cam_idx} not open. URL/Index: {camera_sources[cam_idx]}")
                            continue

                        ret, frame = cap.read()
                        if not ret or frame is None:
                            placeholders[cam_idx].text(f"No frame from camera {cam_idx}.")
                            continue

                        frame_counters[cam_idx] += 1
                        if frame_counters[cam_idx] % FRAME_SKIP != 0:
                            # occasionally show a thumbnail to indicate liveness
                            if frame_counters[cam_idx] % (FRAME_SKIP * 10) == 0:
                                thumb = cv2.resize(frame, (int(WIDTH/3), int(HEIGHT/3)))
                                placeholders[cam_idx].image(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB), caption=f"Cam {cam_idx} (live)")
                            continue

                        annotated = annotate_frame_with_model(frame, frame_res=(WIDTH, HEIGHT), cam_id=f"cam{cam_idx}")

                        if show_fps:
                            now = cv2.getTickCount()
                            diff = now - last_times[cam_idx] if (now - last_times[cam_idx]) != 0 else 1
                            fps_displays[cam_idx] = cv2.getTickFrequency() / diff
                            last_times[cam_idx] = now
                            info_area.markdown(f"**Cam {cam_idx} FPS:** {fps_displays[cam_idx]:.1f}  |  **Frame skip:** {FRAME_SKIP}")

                        placeholders[cam_idx].image(annotated, caption=f"Camera {cam_idx}", use_container_width=True)

                    # small sleep to let Streamlit update
                    time.sleep(0.01)

            except Exception as e:
                st.error(f"Multi-camera loop stopped: {e}")
            finally:
                for cap in caps:
                    try:
                        cap.release()
                    except:
                        pass

    else:
        st.info("Enable multi-camera mode or upload a video/image to start.")

# --- Tab 2: Analytics ---
with tab2:
    st.header("Analytics")
    if student_stats:
        # show combined analytics and per-camera selector
        cams = sorted(student_stats.keys())
        selected_cam = st.selectbox("Select camera for per-camera stats", options=["ALL"] + cams, index=0)
        if selected_cam == "ALL":
            # aggregate across cameras
            agg = {}
            for camid, camdata in student_stats.items():
                for sid, v in camdata.items():
                    key = f"{camid}_S{sid}"
                    agg[key] = v
            if agg:
                df = pd.DataFrame(agg).T
                st.subheader("Combined per-entity behaviour counts")
                st.dataframe(df, use_container_width=True)
                fig = px.bar(df, x=df.index, y=["Reading", "Writing", "Hand Raise"], title="Behaviour Counts (All)")
                st.plotly_chart(fig, use_container_width=True)
                fig2 = px.pie(df, values="Points", names=df.index, title="Points Distribution (All)")
                st.plotly_chart(fig2, use_container_width=True)
        else:
            df = pd.DataFrame(student_stats[selected_cam]).T
            st.subheader(f"Per-student behaviour counts - {selected_cam}")
            st.dataframe(df, use_container_width=True)
            fig = px.bar(df, x=df.index, y=["Reading", "Writing", "Hand Raise"], title=f"Behaviour Counts - {selected_cam}")
            st.plotly_chart(fig, use_container_width=True)
            fig2 = px.pie(df, values="Points", names=df.index, title=f"Points - {selected_cam}")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No detection stats yet. Process camera feeds to populate analytics.")

# --- Tab 3: Rankings ---
with tab3:
    st.header("Rankings")
    if student_stats:
        combined = []
        for camid, camdata in student_stats.items():
            df = pd.DataFrame(camdata).T
            df["cam"] = camid
            df["student"] = df.index
            combined.append(df.reset_index(drop=True))
        if combined:
            all_df = pd.concat(combined, ignore_index=True)
            all_df_sorted = all_df.sort_values("Points", ascending=False)
            st.dataframe(all_df_sorted[["cam","student","Points","Reading","Writing","Hand Raise"]].reset_index(drop=True))
    else:
        st.info("No data to rank yet. Process camera feeds first.")
