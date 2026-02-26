# Folder `2/` – Modular Behaviour Monitoring Stack

This folder packages the detection pipeline into discrete, testable modules covering camera ingestion, YOLO inference, pose estimation, object tracking, behaviour heuristics, and SQLite logging.

## Directory Contents

| File | Role |
| --- | --- |
| `app.py` | Main Streamlit loop orchestrating multiple cameras, YOLO detector, MediaPipe pose estimator, centroid tracker, and database logging. |
| `camera.py` | Threaded `CameraReader` for smooth frame acquisition from webcams or RTSP/HTTP streams. |
| `detector.py` | `YOLODetector` wrapper around Ultralytics for object detection. |
| `pose.py` | MediaPipe Pose helper that returns keypoints inside person ROIs. |
| `tracker.py` | Simple centroid tracker to maintain IDs across frames. |
| `activity.py` | Heuristic rules (hand raise, head down, phone overlap) based on keypoints and detections. |
| `db.py` | SQLite helpers (`init_db`, `log_event`) storing events in `events.db`. |
| `models/best.pt` | Expected YOLO weights (ignored by git). Place your trained model here. |
| `requirements.txt` | Minimal dependency list.

## Environment Setup

```bash
cd 2
python -m venv .venv
.venv\\Scripts\\activate              # Windows
pip install -r requirements.txt
```

> Ensure you have a compatible `torch` build (CPU or CUDA). Install directly from https://pytorch.org/get-started/locally/ if necessary.

## Running the Streamlit App

1. Copy / symlink your YOLO weights into `models/best.pt`.
2. Configure camera sources inside `app.py`:
   ```python
   CAM_SOURCES = {
       "Camera 1": 0,
       "Camera 2": 1,
   }
   ```
   - Use webcam indices, RTSP URLs, or MJPEG URLs per entry.
3. Launch Streamlit:
   ```bash
   streamlit run app.py
   ```
4. The UI displays two columns with live feeds, overlays tracker IDs, and lists the most recent events from the SQLite database.

## Event Logging & Database

- Events are written to `events.db` (ignored by git) via `log_event`. Fields: `student_id`, `camera_id`, `activity`, timestamps, confidence.
- Use any SQLite viewer or pandas to inspect logs:
  ```python
  import pandas as pd
  import sqlite3
  conn = sqlite3.connect("events.db")
  df = pd.read_sql_query("SELECT * FROM events", conn)
  ```

## Behaviour Logic

- **Hand raise / head down:** Computed in `activity.py` using pose keypoints.
- **Phone use:** Derived from YOLO detections overlapping a tracked person bbox.
- **Tracker IDs:** `CentroidTracker` maintains `ID -> centroid`, ensuring behavioural changes are logged per (camera, tracker_id).

## Extending the Pipeline

- Swap in other detectors by editing `YOLODetector`.
- Tune `FPS_PROCESS`, detection confidence, and pose thresholds inside `app.py` / `activity.py`.
- Persist tracker state or push events to external systems by editing `log_event`.

## Troubleshooting

- **High latency:** Lower `FPS_PROCESS`, resize frames before detection, or ensure cameras run on stable networks.
- **Missing MediaPipe dependency:** Install the correct wheel (`pip install mediapipe==0.10.*`).
- **Database locking:** SQLite is opened with `check_same_thread=False`, but long-running queries can still interfere. Avoid manual writes while the app is running.
