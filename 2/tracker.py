# tracker.py
import numpy as np
from scipy.spatial import distance

class CentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=80):
        self.next_id = 1
        self.objects = {}  # id -> centroid (tuple)
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, boxes):
        """
        boxes: list of [x1,y1,x2,y2]
        returns: dict of object_id -> centroid (x,y)
        """
        # build centroids from input boxes
        centroids = []
        for b in boxes:
            x1,y1,x2,y2 = b
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            centroids.append((cx, cy))

        # if there are no input boxes, increment disappeared counters and remove stale objects
        if len(centroids) == 0:
            remove_ids = []
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    remove_ids.append(oid)
            for rid in remove_ids:
                del self.objects[rid]
                del self.disappeared[rid]
            return dict(self.objects)

        # if we currently have no tracked objects, register all input centroids
        if len(self.objects) == 0:
            for c in centroids:
                self.objects[self.next_id] = c
                self.disappeared[self.next_id] = 0
                self.next_id += 1
            return dict(self.objects)

        # Otherwise, try to match existing object centroids to input centroids
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # Ensure both arrays are 2D (n,2) even if n==1
        A = np.array(object_centroids, dtype=float).reshape(-1, 2)
        B = np.array(centroids, dtype=float).reshape(-1, 2)

        # Compute distance matrix
        D = distance.cdist(A, B)  # shape (len(object_centroids), len(centroids))

        # match: for each existing object pick nearest centroid greedily
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] > self.max_distance:
                continue
            oid = object_ids[r]
            # update object centroid and reset disappeared counter
            self.objects[oid] = (int(B[c][0]), int(B[c][1]))
            self.disappeared[oid] = 0
            used_rows.add(r)
            used_cols.add(c)

        # Mark unmatched existing objects as disappeared
        for r in range(A.shape[0]):
            if r not in used_rows:
                oid = object_ids[r]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    # delete stale object
                    del self.objects[oid]
                    del self.disappeared[oid]

        # Register any new centroids that were not matched to existing objects
        for c in range(B.shape[0]):
            if c not in used_cols:
                self.objects[self.next_id] = (int(B[c][0]), int(B[c][1]))
                self.disappeared[self.next_id] = 0
                self.next_id += 1

        return dict(self.objects)
