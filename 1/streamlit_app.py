# app.py
"""
Streamlit Classroom Behaviour Monitoring (Fast Video Processing)
- Runs YOLO on only every Nth frame (FRAME_SKIP) to improve speed.
- Optionally resizes frames before inference to reduce computation.
- Clean PIL-based annotations compatible with Pillow 10+.
- Supports image and mp4 uploads.
Requirements:
    pip install streamlit ultralytics opencv-python pillow plotly pandas
Run:
    streamlit run app.py
"""

import streamlit as st
import cv2
import pandas as pd
from ultralytics import YOLO
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import plotly.express as px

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

# global stats (keeps counts for current session)
student_stats = {}

# -----------------------------
# Utility: update stats
# -----------------------------
def update_stats(student_id, cls):
    if student_id not in student_stats:
        student_stats[student_id] = {"Reading": 0, "Writing": 0, "Hand Raise": 0, "Points": 0}
    behavior = CLASS_MAP.get(cls, "Unknown")
    student_stats[student_id][behavior] += 1
    # adjustable point weights
    points_map = {"Reading": 2, "Writing": 3, "Hand Raise": 5}
    student_stats[student_id]["Points"] += points_map.get(behavior, 0)


# -----------------------------
# Annotation function (Pillow 10+ compatible)
# frame_res will be (width, height) for resizing before inference & drawing
# -----------------------------
def annotate_frame(frame, frame_res=(640, 360)):
    # Resize to configured inference resolution for speed (and return final annotated image scaled back)
    target_w, target_h = frame_res
    # keep original aspect / but for speed force requested resolution
    small = cv2.resize(frame, (target_w, target_h))
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_small).convert("RGBA")
    draw = ImageDraw.Draw(pil_img)

    # Run model on the small frame (faster)
    results = model.predict(small, verbose=False)[0]

    # Draw boxes / labels on the small PIL image
    for i, det in enumerate(results.boxes.xyxy):
        # det coordinates are relative to the small image (same coords)
        x1, y1, x2, y2 = map(int, det)
        cls = int(results.boxes.cls[i])
        label = CLASS_MAP.get(cls, str(cls))

        student_id = i + 1  # placeholder ID; replace with face-id if available
        update_stats(student_id, cls)

        # Styles
        box_color = (255, 120, 0, 255)  # orange
        text_color = (255, 255, 255, 255)

        # rounded rectangle
        try:
            draw.rounded_rectangle([x1, y1, x2, y2], outline=box_color, width=3, radius=8)
        except Exception:
            # fallback if older pillow; use regular rectangle
            draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)

        # Label background + text
        txt = f"{label}"
        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), txt, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        # background rectangle slightly above the box
        bg_x1 = x1
        bg_y1 = max(0, y1 - text_h - 8)
        bg_x2 = x1 + text_w + 12
        bg_y2 = y1
        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(255, 120, 0, 200))

        # text
        draw.text((bg_x1 + 6, bg_y1 + 2), txt, fill=text_color, font=font)

    # convert back to numpy RGB for displaying in Streamlit
    annotated = np.array(pil_img.convert("RGB"))
    return annotated  # returns numpy RGB image at the resized resolution


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(layout="wide", page_title="Classroom Behaviour Monitoring")
st.title("🎓 Classroom Behaviour Monitoring")

# Sidebar controls for speed vs accuracy
st.sidebar.header("Processing settings")
FRAME_SKIP = st.sidebar.slider("Process 1 frame every N frames", min_value=1, max_value=30, value=5, step=1,
                               help="Higher = faster, less frequent detections")
WIDTH = st.sidebar.selectbox("Inference width (px)", options=[320, 480, 640, 960, 1280], index=2,
                             help="Smaller width = faster inference")
HEIGHT = int(WIDTH * 9 / 16)  # keep 16:9 aspect
st.sidebar.caption(f"Using inference resolution: {WIDTH}x{HEIGHT}")
RESET_STATS = st.sidebar.button("Reset session stats")

if RESET_STATS:
    student_stats.clear()
    st.sidebar.success("Student stats cleared")

tab1, tab2, tab3 = st.tabs(["📷 Upload / Live", "📊 Analytics", "🏆 Rankings"])

# -----------------------------
# Tab 1: Upload or Live Camera
# -----------------------------
with tab1:
    st.header("Upload image / video or provide webcam stream")
    uploaded_file = st.file_uploader("Upload an image (.jpg/.png) or video (.mp4)", type=["jpg", "png", "mp4"])

    col1, col2 = st.columns([1, 1])
    with col1:
        use_webcam = st.checkbox("Use webcam (OpenCV default camera)", value=False)

    with col2:
        show_fps = st.checkbox("Show processed-frame FPS", value=True)

    # Helper display area
    display_area = st.empty()

    # Helper: processing info
    info_area = st.empty()

    if use_webcam:
        # Webcam mode
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Webcam not available / accessible.")
        else:
            frame_count = 0
            last_time = cv2.getTickCount()
            fps_display = 0.0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1

                # Skip frames
                if frame_count % FRAME_SKIP != 0:
                    # show raw frame occasionally to keep UI responsive (optional)
                    if frame_count % (FRAME_SKIP * 10) == 0:
                        display_area.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)
                    continue

                annotated = annotate_frame(frame, frame_res=(WIDTH, HEIGHT))

                # compute a simple FPS for processed frames
                if show_fps:
                    now = cv2.getTickCount()
                    fps_display = cv2.getTickFrequency() / (now - last_time) if (now - last_time) != 0 else 0.0
                    last_time = now
                    info_area.markdown(f"**Processed frames FPS:** {fps_display:.1f}  |  **Frame skip:** {FRAME_SKIP}")

                display_area.image(annotated, use_container_width=True)

            cap.release()

    elif uploaded_file:
        # Save to temp and handle image or video
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        file_type = uploaded_file.type

        if file_type.startswith("video"):
            # Video processing with frame skipping + resizing for speed
            cap = cv2.VideoCapture(tfile.name)
            if not cap.isOpened():
                st.error("Could not open uploaded video.")
            else:
                frame_count = 0
                last_time = cv2.getTickCount()
                fps_display = 0.0

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_count += 1

                    if frame_count % FRAME_SKIP != 0:
                        continue

                    annotated = annotate_frame(frame, frame_res=(WIDTH, HEIGHT))

                    if show_fps:
                        now = cv2.getTickCount()
                        fps_display = cv2.getTickFrequency() / (now - last_time) if (now - last_time) != 0 else 0.0
                        last_time = now
                        info_area.markdown(f"**Processed frames FPS:** {fps_display:.1f}  |  **Frame skip:** {FRAME_SKIP}")

                    display_area.image(annotated, use_container_width=True)

                cap.release()
        else:
            # Image
            img_bgr = cv2.imread(tfile.name)
            if img_bgr is None:
                st.error("Uploaded image could not be read.")
            else:
                annotated = annotate_frame(img_bgr, frame_res=(WIDTH, HEIGHT))
                display_area.image(annotated, use_container_width=True)

    else:
        st.info("Upload a file or enable webcam to start. Adjust FRAME_SKIP and resolution from the sidebar for speed.")

# -----------------------------
# Tab 2: Analytics
# -----------------------------
with tab2:
    st.header("Analytics")
    if student_stats:
        df = pd.DataFrame(student_stats).T
        st.subheader("Per-student behaviour counts")
        st.dataframe(df, use_container_width=True)

        st.subheader("Behaviour counts bar chart")
        fig = px.bar(df, x=df.index, y=["Reading", "Writing", "Hand Raise"], title="Behaviour Counts")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Points distribution")
        fig2 = px.pie(df, values="Points", names=df.index, title="Points Distribution")
        st.plotly_chart(fig2, use_container_width=True)

        # quick insights
        best = df["Points"].idxmax()
        worst = df["Points"].idxmin()
        st.markdown(f"**Best performer:** Student {best} — {df.loc[best,'Points']} points")
        st.markdown(f"**Needs improvement:** Student {worst} — {df.loc[worst,'Points']} points")
    else:
        st.info("No detection stats yet. Process video/image to populate analytics.")

# -----------------------------
# Tab 3: Rankings
# -----------------------------
with tab3:
    st.header("Rankings")
    if student_stats:
        df = pd.DataFrame(student_stats).T
        df_sorted = df.sort_values("Points", ascending=False)
        st.table(df_sorted)
    else:
        st.info("No data to rank yet. Process video/image first.")
