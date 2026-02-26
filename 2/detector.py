# detector.py
from ultralytics import YOLO
import torch

class YOLODetector:
    def __init__(self, model_path="models/best.pt", device=None):
        # device None -> auto
        self.model = YOLO(model_path)  # ultralytics object
        if device:
            self.model.to(device)

    def detect(self, frame, conf=0.35, imgsz=640):
        # returns list of detections: [ { 'xyxy':[x1,y1,x2,y2], 'conf':, 'cls':, 'label': } ... ]
        res = self.model.predict(source=[frame], imgsz=imgsz, conf=conf, verbose=False)
        # ultralytics returns a list
        out = []
        for r in res:
            boxes = r.boxes
            for b in boxes:
                x1,y1,x2,y2 = b.xyxy[0].tolist()
                conf_score = float(b.conf[0])
                cls = int(b.cls[0])
                out.append({'xyxy':[int(x1),int(y1),int(x2),int(y2)], 'conf':conf_score, 'cls':cls})
        return out
