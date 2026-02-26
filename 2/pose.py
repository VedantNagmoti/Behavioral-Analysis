# pose.py
import mediapipe as mp
import cv2
import numpy as np

mp_pose = mp.solutions.pose

class PoseEstimator:
    def __init__(self, static_image_mode=False, model_complexity=1):
        self.pose = mp_pose.Pose(static_image_mode=static_image_mode, model_complexity=model_complexity, min_detection_confidence=0.5)

    def get_keypoints(self, frame, bbox=None):
        # if bbox provided, crop and rescale keypoints
        h, w = frame.shape[:2]
        img = frame
        if bbox is not None:
            x1,y1,x2,y2 = bbox
            x1,x2 = max(0,x1), min(w,x2)
            y1,y2 = max(0,y1), min(h,y2)
            img = frame[y1:y2, x1:x2]
            if img.size == 0:
                return None
            mult_x, mult_y = x1, y1
        else:
            mult_x, mult_y = 0, 0

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.pose.process(img_rgb)
        if not res.pose_landmarks:
            return None
        kps = {}
        for i, lm in enumerate(res.pose_landmarks.landmark):
            kps[i] = (int(lm.x * img.shape[1]) + mult_x, int(lm.y * img.shape[0]) + mult_y, float(lm.z))
        return kps
