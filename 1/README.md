# Folder `1/` – Multi-Camera Streamlit Dashboard

This module delivers a real-time classroom monitoring dashboard with:

- **Multi-camera ingestion:** Any mix of local webcam indices and remote MJPEG URLs.
- **YOLO-based detections:** Uses `best.pt` (fine-tuned weights) to classify behaviours such as hand raise, writing, and reading.
- **Interactive analytics:** Live tabs for per-camera feeds, aggregated charts, and student rankings.
- **Optional remote camera server:** `camera_server.py` exposes a remote laptop webcam over HTTP.

## Directory Contents

| File | Description |
| --- | --- |
| `app.py` | Streamlit dashboard for multi-camera monitoring. Round-robin inference across camera sources, frame skipping, analytics tabs, and rankings. |
| `streamlit_app.py` | Lightweight single-camera / upload-focused Streamlit app (frame skipping + image/video uploads). |
| `camera_server.py` | Flask MJPEG server to expose a webcam feed from a remote machine. |
| `best.pt` | Expected YOLO weight file (ignored by git, supply your own copy). |

## Environment Setup

```bash
cd 1
python -m venv .venv
.venv\\Scripts\\activate         # Windows
pip install streamlit ultralytics opencv-python pillow plotly pandas flask
```

> **Tip:** If you run into missing fonts for PIL annotations, install a TrueType font (e.g., `arial.ttf`) or adjust the code to use a bundled font.

## Running the Dashboard (`app.py`)

```bash
streamlit run app.py
```

1. Open the displayed local URL (default `http://localhost:8501`).
2. Enter comma-separated camera sources in the "Live / Multi-Cam" tab. Examples:
   - `0` (default webcam)
   - `0,1` (two local webcams)
   - `http://192.168.1.50:5000/video_feed` (remote MJPEG stream)
3. Adjust inference width and frame skipping from the sidebar to balance speed and accuracy.
4. Explore the **Analytics** and **Rankings** tabs to review per-student stats accumulated in-memory.

## Serving Remote Cameras (`camera_server.py`)

Run this script on the machine that hosts the camera:

```bash
python camera_server.py --camera 0 --port 5000
```

- Access the MJPEG feed at `http://<remote-ip>:5000/video_feed`.
- Use the URL as one of the sources inside the Streamlit app.
- For WAN access, tunnel via ngrok or configure router port-forwarding.

## Single-Camera / Upload Workflow (`streamlit_app.py`)

```bash
streamlit run streamlit_app.py
```

Features:
- Upload `.jpg/.png` images or `.mp4` videos for batch processing.
- Optional live webcam mode with frame skipping.
- Session-based behaviour counters and point calculations.

## Configuration Notes

- Update `CLASS_MAP` inside the scripts if your YOLO model uses different class indices.
- Replace `best.pt` with your trained weights. Keep the filename consistent or modify `MODEL_PATH`.
- Stats are stored in-memory; restart the Streamlit app to reset or use the "Reset session stats" button.

## Troubleshooting

- **No video feed:** Verify the camera index/URL and ensure the process has permission to access the device.
- **Slow inference:** Reduce `WIDTH`, increase `FRAME_SKIP`, or run on a machine with GPU acceleration.
- **Font errors on Windows:** Install the "Arial" font or switch to `ImageFont.load_default()`.
