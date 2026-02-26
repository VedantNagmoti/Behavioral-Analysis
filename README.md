# Classroom Behaviour Analysis Suite

This repository aggregates three complementary approaches for detecting and analysing classroom behaviours from video streams:

- **1/** – A Streamlit-based multi-camera dashboard geared toward live monitoring and quick analytics.
- **2/** – A modular surveillance stack that combines YOLO detection, MediaPipe pose estimation, object tracking, and SQLite logging.
- **normal way/** – Research / prototype scripts and notebooks featuring ensemble heuristics, Deep SORT tracking, and MediaPipe FaceMesh cues for richer behaviour labels.

In addition to the application folders, the workspace includes dataset splits (`train/`, `valid/`, `test/`), Roboflow metadata, and exported model weights (`best.pt`, `yolov8n.pt`).

## Prerequisites

- Python 3.10+
- Recommended: virtual environment per folder (`python -m venv .venv && .venv\\Scripts\\activate` on Windows).
- GPU acceleration (CUDA) is optional but improves YOLO inference speed.

## Folder Overview

| Folder | Purpose | Highlights |
| --- | --- | --- |
| [1](1) | Multi-camera Streamlit dashboard | Runs YOLO on incoming streams, displays per-camera overlays, camera FPS, and live analytics tabs (behaviour counts & rankings). Includes a lightweight Flask `camera_server.py` for remote MJPEG feeds. |
| [2](2) | Modular behaviour monitor | Breaks the pipeline into reusable modules (`camera.py`, `detector.py`, `pose.py`, `tracker.py`, `activity.py`, `db.py`). Supports multiple cameras, pose-aware heuristics (hand raise, head down, phone overlap), and logs events to SQLite for auditing. |
| [normal way](normal%20way) | Research / ensemble experiments | Provides notebook + CLI scripts (`classroom_misbehaviour_detector*.py`) that fuse YOLO detections, Deep SORT tracking, MediaPipe pose & face cues, and fallback contour detectors. Targets granular behaviours such as sleeping, chatting, phone use, studying, and writing. |

## Getting Started

1. **Clone & set up a remote repo**
   ```bash
   git init
   git remote add origin <your-repo-url>
   git add .
   git commit -m "Initial import"
   git push -u origin main
   ```

2. **Choose a folder to run**
   - Consult the dedicated READMEs inside each subfolder for environment setup, commands, and troubleshooting tips:
     - [1/README.md](1/README.md)
     - [2/README.md](2/README.md)
     - [normal way/README.md](normal%20way/README.md)

3. **Datasets & weights**
   - Place YOLO weight files (e.g., `best.pt`, `yolov8n.pt`) inside their respective folders. These files are ignored by git; store them in a model registry or release assets for collaboration.
   - The `train/`, `valid/`, and `test/` directories follow the standard YOLO data split layout and are referenced by `data.yaml` or the scripts inside `normal way/`.

## Project Structure (high-level)

```
├── 1/                    # Streamlit multi-cam UI + camera server
├── 2/                    # Modular detector, pose, tracker, DB logger
├── normal way/           # Notebooks & ensemble detector scripts
├── train|valid|test/     # Dataset splits (YOLO format)
├── data.yaml             # Dataset + class metadata
├── README.dataset.txt    # Dataset acquisition notes
├── README.roboflow.txt   # Roboflow export instructions
├── best.pt, yolov8n.pt   # Model weights (ignored in git)
└── README.md             # This document
```

## Contribution Tips

- Use feature branches and pull requests when extending detection heuristics or UI components.
- Keep large datasets/models out of git; leverage artifact storage or release attachments.
- Update the relevant folder README whenever you change startup instructions or add dependencies.

Happy hacking! 🎓📹
