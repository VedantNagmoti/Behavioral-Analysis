# app.py
import streamlit as st
import cv2
import time
from camera import CameraReader
from detector import YOLODetector
from pose import PoseEstimator
from tracker import CentroidTracker
from activity import is_hand_raise, is_head_down
from db import init_db, log_event
import numpy as np
from PIL import Image

st.set_page_config(layout="wide", page_title="Classroom Behavior Monitor")

# --- CONFIG ---
CAM_SOURCES = {
    "Camera 1": 0,              # 0 for local webcam or "rtsp://..."
    "Camera 2": 1
}
MODEL_PATH = "models/best.pt"
FPS_PROCESS = 5  # inference fps per camera

# init
db_conn = init_db()
detector = YOLODetector(MODEL_PATH)
pose = PoseEstimator()
trackers = {name: CentroidTracker() for name in CAM_SOURCES}
cams = {name: CameraReader(src, name) for name, src in CAM_SOURCES.items()}

st.title("Classroom Behavior - 2 Camera Demo")
col1, col2 = st.columns(2)
feed_widgets = {name: (col1 if i==0 else col2).image(np.zeros((480,640,3), dtype=np.uint8), channels="BGR", caption=name) for i,name in enumerate(CAM_SOURCES)}
events_table = st.empty()

last_process_time = {name: 0 for name in CAM_SOURCES}

# simple in-memory mapping: tracker_id -> last activity
last_activity = {}

def draw_detections(frame, dets, kp_dict, tracker_map):
    for d in dets:
        x1,y1,x2,y2 = d['xyxy']
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    for tid, centroid in tracker_map.items():
        cx,cy = centroid
        cv2.circle(frame, (cx,cy), 4, (0,0,255), -1)
        label = f"ID:{tid}"
        cv2.putText(frame, label, (cx+5, cy-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)
    # draw keypoints if any
    if kp_dict:
        for kp in kp_dict.values():
            for k in kp.values():
                cv2.circle(frame, (k[0], k[1]), 3, (255,0,0), -1)
    return frame

while True:
    for name, cam in cams.items():
        frame = cam.read()
        if frame is None:
            continue
        now = time.time()
        if now - last_process_time[name] < 1.0 / FPS_PROCESS:
            # just update UI image quickly
            feed_widgets[name].image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            continue
        last_process_time[name] = now

        # 1) detect people/objects
        dets = detector.detect(frame, conf=0.4)
        # filter person class and specific object classes (you must map indices in your model)
        # For demo assume person class index == 0, phone==1, book==2 (change as per your model)
        person_boxes = []
        phone_boxes = []
        for d in dets:
            if d['cls'] == 0:
                person_boxes.append(d['xyxy'])
            elif d['cls'] == 1:
                phone_boxes.append(d['xyxy'])

        # 2) pose per person
        kp_per_person = {}
        for i,box in enumerate(person_boxes):
            kps = pose.get_keypoints(frame, bbox=box)
            if kps: kp_per_person[i] = kps

        # 3) tracker update
        tracker_map = trackers[name].update(person_boxes)  # id -> centroid

        # 4) activity rules per tracked person
        # map tracker id to nearest person box index
        # build list of person-centroid with box indexes
        person_centroids = []
        for idx,box in enumerate(person_boxes):
            x1,y1,x2,y2 = box
            person_centroids.append(((int((x1+x2)/2), int((y1+y2)/2)), idx))

        # assign tracker ids to person idx by nearest centroid
        tid_to_idx = {}
        for tid, centroid in tracker_map.items():
            # find nearest person idx
            dists = [ (np.hypot(centroid[0]-pc[0][0], centroid[1]-pc[0][1]), pc[1]) for pc in person_centroids ]
            if not dists: continue
            dists.sort(key=lambda x:x[0])
            tid_to_idx[tid] = dists[0][1]

        # inspect activities
        for tid, idx in tid_to_idx.items():
            kps = kp_per_person.get(idx)
            activity = "idle"
            if kps and is_hand_raise(kps):
                activity = "hand_raise"
            elif kps and is_head_down(kps):
                activity = "reading_writing"
            else:
                # check phone overlap
                if phone_boxes:
                    # if any phone bbox inside person box -> phone use
                    px1,py1,px2,py2 = person_boxes[idx]
                    for pb in phone_boxes:
                        x1,y1,x2,y2 = pb
                        # simple IoU-ish test: center of phone inside person box
                        cx = (x1+x2)/2; cy = (y1+y2)/2
                        if px1 <= cx <= px2 and py1 <= cy <= py2:
                            activity = "phone_use"
                            break

            # if activity changed -> log event
            prev = last_activity.get((name,tid))
            if prev != activity:
                last_activity[(name,tid)] = activity
                log_event(db_conn, student_id=f"{name}_{tid}", camera_id=name, activity=activity)
        # draw visuals and update UI
        vis = draw_detections(frame.copy(), dets, kp_per_person, tracker_map)
        feed_widgets[name].image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    # update events table every loop
    import pandas as pd
    df = pd.read_sql_query("SELECT * FROM events ORDER BY id DESC LIMIT 200;", db_conn)
    events_table.dataframe(df)
    # small sleep to yield
    time.sleep(0.01)
