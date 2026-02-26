# camera_server.py
# Run on each remote laptop to expose local webcam as an MJPEG stream.
# Usage: python camera_server.py --port 5000 --camera 0

import cv2
from flask import Flask, Response, request
import argparse

app = Flask(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
parser.add_argument("--host", type=str, default="0.0.0.0", help="Flask host")
parser.add_argument("--port", type=int, default=5000, help="Flask port")
args = parser.parse_args()

cap = cv2.VideoCapture(args.camera)

def gen_frames():
    # yields JPEG frames as MJPEG stream
    while True:
        success, frame = cap.read()
        if not success:
            continue
        # optional: resize for bandwidth
        frame_small = cv2.resize(frame, (640, 360))
        ret, buffer = cv2.imencode('.jpg', frame_small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        # multipart response format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return ("Simple camera server. MJPEG stream available at /video_feed\n"
            "If behind NAT and you want remote access, use ngrok or port-forwarding.")

if __name__ == '__main__':
    # To test locally: http://<laptop_ip>:5000/video_feed
    app.run(host=args.host, port=args.port, threaded=True)
