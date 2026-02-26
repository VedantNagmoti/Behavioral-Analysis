# activity.py
import numpy as np

def is_hand_raise(keypoints):
    # use landmarks: 11 (left shoulder), 12 (right shoulder), 15/16 wrists
    # MediaPipe mapping: 11 left_shoulder, 12 right_shoulder, 15 left_wrist, 16 right_wrist
    try:
        l_sh = keypoints[11]
        r_sh = keypoints[12]
        l_wr = keypoints[15]
        r_wr = keypoints[16]
    except:
        return False
    # wrist y < shoulder y (higher on image -> smaller y)
    if l_wr[1] < l_sh[1] - 10 or r_wr[1] < r_sh[1] - 10:
        return True
    return False

def is_head_down(keypoints, thresh=20):
    # nose (0) y compared to shoulders average
    try:
        nose = keypoints[0]
        l_sh = keypoints[11]
        r_sh = keypoints[12]
    except:
        return False
    sh_y = (l_sh[1] + r_sh[1]) / 2
    # if nose y is significantly greater (lower) than shoulders => head down
    return (nose[1] - sh_y) > thresh
