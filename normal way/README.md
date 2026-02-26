# Folder `normal way/` – Ensemble Experiments & Notebooks

This folder hosts research-oriented experiments for behavioural analysis that combine YOLO detections, Deep SORT tracking, MediaPipe Pose + FaceMesh cues, and fallback contour heuristics.

## Directory Contents

| File | Description |
| --- | --- |
| `classroom_misbehaviour_detector.py` | Ensemble detector v2. Handles phones, books, pens, MediaPipe cues, and temporal buffers for actions (sleeping, phone, studying, hand raise, chatting). Designed for video streams. |
| `classroom_misbehaviour_detectorv2.py` | Newer v3 version with image batch support, relaxed thresholds, and contour-based fallbacks when YOLO misses pens/phones. |
| `behavioural_analysis.ipynb` | Notebook exploring tracking, pose estimation, head-pose math, and event buffering for classroom behaviour detection. |
| `yolov8n.pt` | Base YOLO weights (COCO). Replace with fine-tuned weights for best results. |
| `ensemble_outputs/`, `outputs/` | Sample CSVs and visual outputs produced by the notebook/scripts. |

## Dependencies

Use a dedicated environment; these scripts rely on extra packages beyond the core repo:

```bash
cd "normal way"
python -m venv .venv
.venv\\Scripts\\activate
pip install ultralytics mediapipe opencv-python numpy pandas deep-sort-realtime plotly tqdm norfair
```

> Some packages (e.g., `mediapipe`) require Python <= 3.11; ensure your interpreter matches.

## Running the CLI Scripts

### Video / Webcam Mode (v2 or v3)

```bash
python classroom_misbehaviour_detector.py --source 0
# or
python classroom_misbehaviour_detectorv2.py --source "path/to/video.mp4"
```

Common flags:
- `--source`: Webcam index or video path.
- `--confidence`: YOLO confidence threshold (default defined inside script).
- `--imgsz`: YOLO inference resolution.

The script launches a window with annotated frames and logs per-track actions using persistence buffers for robustness.

### Image / Directory Inference (v3)

```bash
python classroom_misbehaviour_detectorv2.py --image path/to/frame.jpg --save_out_dir outputs/
python classroom_misbehaviour_detectorv2.py --image_dir path/to/folder --save_out_dir outputs/
```

- In image mode, Deep SORT still yields consistent person IDs but persistence is limited; heuristics run per frame.
- Annotated results and CSV summaries are written to `--save_out_dir`.

## Notebook Workflow

1. Launch Jupyter or VS Code notebooks and open `behavioural_analysis.ipynb`.
2. Follow the cells sequentially: install dependencies, configure trackers, load YOLO (`yolov8n.pt`), and process frames.
3. Outputs (events, CSVs, annotated frames) are deposited into `ensemble_outputs/` by default.

## Configuration Tips

- Update thresholds (head pitch, eye aspect ratio, wrist-object distance) at the top of each script to match your camera geometry.
- Replace `yolov8n.pt` with your fine-tuned weights; edit `YOLO_MODEL` constants accordingly.
- For better phone/pen detection, train dedicated YOLO classes and adjust label matching inside the scripts.

## Troubleshooting

- **DeepSort dependency missing:** `pip install deep-sort-realtime`.
- **MediaPipe GPU errors:** Force CPU by leaving default constructor arguments; ensure no conflicting CUDA environment variables.
- **Slow inference:** Lower `imgsz`, reduce `BUFFER_SIZE`, or disable optional fallbacks (contour checks) when prototyping.
