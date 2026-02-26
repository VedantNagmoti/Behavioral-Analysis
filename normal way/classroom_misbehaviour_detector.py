#!/usr/bin/env python3
"""
classroom_misbehaviour_detector_v2.py
Improved prototype with multi-cue ensemble:
- phone, book, pen detection (via YOLO labels)
- MediaPipe Pose + FaceMesh (head pitch + eye-closed detection)
- geometric proximity checks (wrist -> object)
- stricter temporal persistence + priority rules
Usage:
  python classroom_misbehaviour_detector_v2.py --source 0
  python classroom_misbehaviour_detector_v2.py --source "E:\Behavioural analysis\1\video.mp4"
Notes:
 - For best accuracy fine-tune YOLO model with classes: cell_phone, book, pen (recommended).
 - Adjust thresholds per-camera.
"""

import argparse
import time
from collections import deque, defaultdict, Counter
from dataclasses import dataclass
from typing import Deque, Dict, Tuple, List

import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp

# Deep SORT realtime tracker
from deep_sort_realtime.deepsort_tracker import DeepSort

# ---------------------------
# Configuration (tune per camera)
# ---------------------------
CONFIDENCE_THRESHOLD = 0.35
NMS_IOU = 0.45

# Temporal buffer length (frames) and persistence
BUFFER_SIZE = 48      # ~2-3 seconds at 15-24 fps
PERSISTENCE_FRAMES = 10

# Head pitch thresholds (radians)
HEAD_PITCH_READING = 0.28   # mild downward
HEAD_PITCH_SLEEP = 0.55     # large downward angle

# Eye aspect ratio threshold for closed eyes (MediaPipe landmarks normalized)
EYE_CLOSED_RATIO = 0.20

# Hand raise margin (relative wrist - shoulder normalized y)
HAND_RAISE_MARGIN = -0.12

# Distances (fractions of ROI width) for wrist->object proximity
WRIST_TO_OBJ_MAX_FRAC = 0.18

# Model
YOLO_MODEL = "yolov8n.pt"  # replace with fine-tuned model (recommended)

# ---------------------------
# MediaPipe init
# ---------------------------
mp_pose = mp.solutions.pose
mp_face = mp.solutions.face_mesh

pose_detector = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.4, min_tracking_confidence=0.4)
face_mesh = mp_face.FaceMesh(static_image_mode=False, refine_landmarks=True, min_detection_confidence=0.4, min_tracking_confidence=0.4)

# ---------------------------
# Utilities & dataclasses
# ---------------------------
@dataclass
class TrackBuffer:
    features: Deque[dict]

    def push(self, feat: dict):
        if len(self.features) >= BUFFER_SIZE:
            self.features.popleft()
        self.features.append(feat)

    def majority_action(self, min_frames: int = PERSISTENCE_FRAMES):
        actions = [f["action"] for f in self.features if f.get("action")]
        if not actions:
            return "normal"
        cnt = Counter(actions)
        action, count = cnt.most_common(1)[0]
        if action == "normal":
            return "normal"
        if count >= min_frames:
            return action
        return "normal"

# ---------------------------
# Face utility functions
# ---------------------------
def compute_head_pitch(landmarks, image_h, image_w):
    """Use forehead-ish to chin vector for an approximate pitch (positive = looking down)."""
    try:
        fore = landmarks[10]
        chin = landmarks[152]
        fx, fy = fore.x * image_w, fore.y * image_h
        cx, cy = chin.x * image_w, chin.y * image_h
        dy = cy - fy
        dx = cx - fx
        pitch = np.arctan2(dy, np.hypot(dx, 1e-6))
        return float(pitch)
    except Exception:
        return 0.0

def mouth_open_ratio(landmarks, image_h, image_w):
    try:
        up = landmarks[13]
        low = landmarks[14]
        uy, ly = up.y * image_h, low.y * image_h
        fore = landmarks[10]
        chin = landmarks[152]
        face_h = abs((chin.y - fore.y) * image_h) + 1e-6
        ratio = abs(ly - uy) / face_h
        return float(ratio)
    except Exception:
        return 0.0

def eye_closed_ratio(landmarks, image_h, image_w):
    """
    Approximate 'eye closed' using vertical distance between upper and lower eyelid landmarks
    divided by horizontal eye width. Using MediaPipe FaceMesh indices commonly used:
    - left eye top: 159, bottom: 145, left corner 33, right corner 133
    - right eye top: 386, bottom: 374, left corner 362, right corner 263
    These indices are standard in many references for Mediapipe FaceMesh.
    """
    try:
        # left eye
        top_l = landmarks[159]
        bot_l = landmarks[145]
        left_corner_l = landmarks[33]
        right_corner_l = landmarks[133]
        # right eye
        top_r = landmarks[386]
        bot_r = landmarks[374]
        left_corner_r = landmarks[362]
        right_corner_r = landmarks[263]

        def eye_ratio(top, bot, left_c, right_c):
            v = abs((bot.y - top.y) * image_h)
            h = max(abs((right_c.x - left_c.x) * image_w), 1e-6)
            return v / h

        r_l = eye_ratio(top_l, bot_l, left_corner_l, right_corner_l)
        r_r = eye_ratio(top_r, bot_r, left_corner_r, right_corner_r)
        return float((r_l + r_r) / 2.0)
    except Exception:
        return 1.0  # conservative default (open)

# ---------------------------
# Helper = robust extraction of ultralytics boxes
# ---------------------------
def extract_boxes_from_result(r, model):
    boxes = []
    # r.boxes may be empty
    if not hasattr(r, "boxes") or r.boxes is None:
        return boxes
    for box in r.boxes:
        # class
        try:
            cls_id = int(box.cls.cpu().item())
        except Exception:
            cls_id = int(box.cls.cpu().numpy().reshape(-1)[0])
        label = model.model.names.get(cls_id, str(cls_id)) if hasattr(model, "model") else str(cls_id)
        # xyxy
        xy = box.xyxy.cpu().numpy().reshape(-1)
        x1, y1, x2, y2 = float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3])
        # conf
        try:
            conf = float(box.conf.cpu().item())
        except Exception:
            conf = float(box.conf.cpu().numpy().reshape(-1)[0])
        boxes.append({"label": label, "xy": (x1, y1, x2, y2), "conf": conf})
    return boxes

# ---------------------------
# Main Detector class
# ---------------------------
class ClassroomDetector:
    def __init__(self, yolo_model_path=YOLO_MODEL):
        print("Loading YOLO model:", yolo_model_path)
        self.yolo = YOLO(yolo_model_path)
        self.tracker = DeepSort(max_age=30)
        self.buffers: Dict[int, TrackBuffer] = defaultdict(lambda: TrackBuffer(deque()))
        print("Initialized tracker and buffers")

    @staticmethod
    def box_center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def iou(a, b):
        # a, b = (x1,y1,x2,y2)
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter + 1e-6
        return inter / union

    def detect(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        results = self.yolo.predict(frame, imgsz=640, conf=CONFIDENCE_THRESHOLD, iou=NMS_IOU, verbose=False)
        r = results[0]
        boxes = extract_boxes_from_result(r, self.yolo)

        # separate object lists by label keywords
        person_dets = []
        phone_boxes = []
        book_boxes = []
        pen_boxes = []
        other_boxes = []

        for b in boxes:
            lab = b["label"].lower()
            xy = b["xy"]
            conf = b["conf"]
            if "person" in lab:
                person_dets.append(((int(xy[0]), int(xy[1]), int(xy[2] - xy[0]), int(xy[3] - xy[1])), conf, "person"))
            elif "phone" in lab or "cell" in lab:
                phone_boxes.append((xy, conf))
            elif "book" in lab:
                book_boxes.append((xy, conf))
            elif "pen" in lab:
                pen_boxes.append((xy, conf))
            else:
                other_boxes.append((xy, lab, conf))

        # tracker update
        tracks = self.tracker.update_tracks(person_dets, frame=frame)

        for t in tracks:
            if not t.is_confirmed():
                continue
            track_id = t.track_id
            l, t0, r0, b0 = map(int, t.to_ltrb())
            x1, y1, x2, y2 = l, t0, r0, b0
            # roi expand for pose/face
            pad = 0.12
            bw = x2 - x1
            bh = y2 - y1
            px1 = max(0, int(x1 - bw * pad))
            py1 = max(0, int(y1 - bh * pad))
            px2 = min(w, int(x2 + bw * pad))
            py2 = min(h, int(y2 + bh * pad))
            person_roi = frame[py1:py2, px1:px2].copy()
            roi_h, roi_w = (person_roi.shape[0], person_roi.shape[1]) if person_roi.size else (0, 0)

            # default features
            has_phone = False; phone_conf = 0.0; phone_xy = None
            has_book = False; book_conf = 0.0; book_xy = None
            has_pen = False; pen_conf = 0.0; pen_xy = None

            # check phones/books/pens inside person bbox (center-based)
            for (xy, conf) in phone_boxes:
                cx, cy = self.box_center(xy)
                if cx >= x1 and cx <= x2 and cy >= y1 and cy <= y2:
                    has_phone = True; phone_conf = max(phone_conf, conf); phone_xy = xy
            for (xy, conf) in book_boxes:
                cx, cy = self.box_center(xy)
                if cx >= x1 and cx <= x2 and cy >= y1 and cy <= y2:
                    has_book = True; book_conf = max(book_conf, conf); book_xy = xy
            for (xy, conf) in pen_boxes:
                cx, cy = self.box_center(xy)
                if cx >= x1 and cx <= x2 and cy >= y1 and cy <= y2:
                    has_pen = True; pen_conf = max(pen_conf, conf); pen_xy = xy

            # MediaPipe on ROI (pose + face)
            head_pitch = 0.0; mouth_ratio = 0.0; ear_ratio = 1.0
            left_wrist_y = None; right_wrist_y = None
            left_wrist_xy = None; right_wrist_xy = None
            left_shoulder_y = None; right_shoulder_y = None

            if person_roi.size > 0:
                img_rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
                res_pose = pose_detector.process(img_rgb)
                res_face = face_mesh.process(img_rgb)

                # pose landmarks (MediaPipe Pose indices)
                if res_pose.pose_landmarks:
                    lm = res_pose.pose_landmarks.landmark
                    try:
                        lw = lm[15]; rw = lm[16]; ls = lm[11]; rs = lm[12]
                        left_wrist_y = float(lw.y); right_wrist_y = float(rw.y)
                        left_wrist_xy = (float(lw.x) * roi_w, float(lw.y) * roi_h)
                        right_wrist_xy = (float(rw.x) * roi_w, float(rw.y) * roi_h)
                        left_shoulder_y = float(ls.y); right_shoulder_y = float(rs.y)
                    except Exception:
                        pass

                # face mesh
                if res_face and res_face.multi_face_landmarks:
                    f = res_face.multi_face_landmarks[0].landmark
                    head_pitch = compute_head_pitch(f, roi_h, roi_w)
                    mouth_ratio = mouth_open_ratio(f, roi_h, roi_w)
                    ear_ratio = eye_closed_ratio(f, roi_h, roi_w)  # smaller => closed

            # geometric measures for closest wrist to phone/book/pen
            def wrist_to_obj_frac(wrist_xy, obj_xy):
                # returns normalized distance / roi_w
                if wrist_xy is None or obj_xy is None:
                    return 9.9
                obj_cx, obj_cy = ((obj_xy[0] + obj_xy[2]) / 2.0, (obj_xy[1] + obj_xy[3]) / 2.0)
                dx = abs(wrist_xy[0] - (obj_cx - px1))  # obj coord relative to roi: subtract px1,py1
                dy = abs(wrist_xy[1] - (obj_cy - py1))
                dist = np.hypot(dx, dy)
                return dist / max(roi_w, 1e-6)

            # adjust wrist xy coords from roi to global if needed:
            # wrist_to_obj_frac expects wrist xy in ROI coords and obj_xy in global coords
            # we already have wrist xy in roi coords (left_wrist_xy), and obj_xy is global -> will subtract px1,py1 above

            # Decide action (frame-level heuristic)
            action = "normal"
            reasons = []

            # 1) Sleeping check: strong priority
            # conditions: head pitch > sleep threshold AND EAR (eye ratio) small AND chin near bottom of person bbox
            chin_near_bottom = False
            try:
                # approximate chin y: landmark 152 normalized in ROI
                if person_roi.size > 0 and res_face and res_face.multi_face_landmarks:
                    chin = res_face.multi_face_landmarks[0].landmark[152]
                    chin_y_global = chin.y * roi_h + py1
                    # distance from chin to bbox bottom
                    if (y2 - chin_y_global) < (0.08 * h):  # chin close to bbox bottom in pixels (tune)
                        chin_near_bottom = True
            except Exception:
                pass

            if head_pitch > HEAD_PITCH_SLEEP and ear_ratio < EYE_CLOSED_RATIO and chin_near_bottom:
                action = "sleeping"
                reasons.append(f"head_pitch={head_pitch:.2f},ear={ear_ratio:.2f},chin_near_bottom")
            else:
                # 2) Phone in hand: phone present + wrist close to phone + head gaze toward phone (pitch or turn)
                phone_near_wrist = False
                if has_phone and (left_wrist_xy or right_wrist_xy):
                    lw_dist = wrist_to_obj_frac(left_wrist_xy, phone_xy) if left_wrist_xy else 9.9
                    rw_dist = wrist_to_obj_frac(right_wrist_xy, phone_xy) if right_wrist_xy else 9.9
                    if min(lw_dist, rw_dist) < WRIST_TO_OBJ_MAX_FRAC:
                        phone_near_wrist = True
                if has_phone and phone_near_wrist and head_pitch > HEAD_PITCH_READING*0.5:
                    action = "phone"
                    reasons.append(f"phone_conf={phone_conf:.2f},near_wrist")

                # 3) Pen/writing: pen present near wrist OR pen absent but wrist down and head down and mouth closed (writing heuristic)
                pen_near_wrist = False
                if has_pen:
                    if (left_wrist_xy or right_wrist_xy):
                        lw = wrist_to_obj_frac(left_wrist_xy, pen_xy) if left_wrist_xy else 9.9
                        rw = wrist_to_obj_frac(right_wrist_xy, pen_xy) if right_wrist_xy else 9.9
                        if min(lw, rw) < WRIST_TO_OBJ_MAX_FRAC:
                            pen_near_wrist = True
                if pen_near_wrist:
                    action = "writing"
                    reasons.append("pen_near_wrist")
                else:
                    # 4) Studying/reading: book present + head pitched down + eyes open
                    if has_book and head_pitch > HEAD_PITCH_READING and ear_ratio >= EYE_CLOSED_RATIO:
                        action = "studying"
                        reasons.append("book+head_down+eyes_open")

                    # 5) Hand raise (lower priority)
                    if action == "normal":
                        try:
                            if left_wrist_y is not None and left_shoulder_y is not None:
                                if (left_wrist_y - left_shoulder_y) < HAND_RAISE_MARGIN:
                                    action = "hand_raise"; reasons.append("left_high")
                            if right_wrist_y is not None and right_shoulder_y is not None:
                                if (right_wrist_y - right_shoulder_y) < HAND_RAISE_MARGIN:
                                    action = "hand_raise"; reasons.append("right_high")
                        except Exception:
                            pass

                    # 6) Chatting (approx): mouth open frequently + head turned (we use mouth_ratio)
                    if action == "normal":
                        if mouth_ratio > 0.05 and ear_ratio > EYE_CLOSED_RATIO:
                            action = "chatting"
                            reasons.append(f"mouth={mouth_ratio:.3f}")

            # Push features
            feat = {
                "timestamp": time.time(),
                "has_phone": has_phone,
                "phone_conf": phone_conf,
                "has_book": has_book,
                "has_pen": has_pen,
                "head_pitch": float(head_pitch),
                "ear": float(ear_ratio),
                "mouth_ratio": float(mouth_ratio),
                "left_wrist_y": left_wrist_y,
                "right_wrist_y": right_wrist_y,
                "action": action
            }
            self.buffers[track_id].push(feat)

            majority = self.buffers[track_id].majority_action(min_frames=PERSISTENCE_FRAMES)
            display_label = majority

            # draw bounding box and label
            color = (0, 255, 0)
            if display_label == "phone": color = (0, 165, 255)
            elif display_label == "sleeping": color = (0, 0, 255)
            elif display_label == "writing": color = (255, 0, 0)
            elif display_label == "studying": color = (0, 200, 200)
            elif display_label == "hand_raise": color = (255, 255, 0)
            elif display_label == "chatting": color = (128, 0, 128)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID:{track_id} {display_label}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if reasons:
                cv2.putText(frame, ",".join(reasons)[:60], (x1, y2 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

            # Debug prints (only when non-normal)
            if majority != "normal":
                print(f"[ALERT] ID={track_id} action={majority} reasons={reasons} head_pitch={head_pitch:.2f} ear={ear_ratio:.3f}")

        return frame

# ---------------------------
# CLI + main loop
# ---------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", nargs="+", default=["0"], help="0 for webcam or path to video (quote if path has spaces)")
    parser.add_argument("--model", type=str, default=YOLO_MODEL, help="YOLO model path")
    args = parser.parse_args()
    args.source = " ".join(args.source)
    return args

def main():
    args = parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("Failed to open source:", args.source)
        return

    detector = ClassroomDetector(yolo_model_path=args.model)
    fps_smooth = 0.0
    prev = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        now = time.time()
        dt = now - prev
        prev = now
        if dt > 0:
            fps = 1.0 / dt
            fps_smooth = fps_smooth * 0.85 + fps * 0.15
        out = detector.detect(frame)
        cv2.putText(out, f"FPS: {fps_smooth:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Classroom Misbehavior Detector v2", out)
        k = cv2.waitKey(1) & 0xFF
        if k == 27 or k == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
