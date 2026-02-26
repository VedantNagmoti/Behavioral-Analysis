# camera.py
import cv2
import threading
import time

class CameraReader:
    def __init__(self, src, name="cam"):
        self.src = src
        self.name = name
        self.cap = cv2.VideoCapture(src)
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()
        t = threading.Thread(target=self.update, daemon=True)
        t.start()

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                # retry after small delay
                time.sleep(0.5)
                continue
            with self.lock:
                self.frame = frame
            time.sleep(0.01)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True
        try:
            self.cap.release()
        except:
            pass
