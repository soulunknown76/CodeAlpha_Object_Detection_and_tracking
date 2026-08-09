"""
SORT: Simple Online and Realtime Tracking
Clean, robust implementation with zero external tracking dependencies (uses standard NumPy & SciPy).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def bbox_to_z(bbox):
    """
    Takes a bounding box in the form [x1, y1, x2, y2] and returns z in the form
    [u, v, s, r] where u, v is the center, s is scale/area, and r is aspect ratio.
    """
    w = max(0.0, bbox[2] - bbox[0])
    h = max(0.0, bbox[3] - bbox[1])
    u = bbox[0] + w / 2.0
    v = bbox[1] + h / 2.0
    s = w * h
    r = w / float(h) if h > 0 else 1.0
    return np.array([u, v, s, r]).reshape((4, 1))


def z_to_bbox(x, score=None):
    """
    Takes a bounding box state vector x=[u, v, s, r] and returns [x1, y1, x2, y2].
    """
    u, v, s, r = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
    w = np.sqrt(max(0.0, s * r))
    h = s / w if w > 0 else 0.0
    x1 = u - w / 2.0
    y1 = v - h / 2.0
    x2 = u + w / 2.0
    y2 = v + h / 2.0
    if score is None:
        return np.array([x1, y1, x2, y2]).reshape((1, 4))
    else:
        return np.array([x1, y1, x2, y2, score]).reshape((1, 5))


def calculate_iou(bboxes1, bboxes2):
    """
    Calculates Intersection over Union (IoU) matrix between two sets of bboxes.
    bboxes1: (N, 4), bboxes2: (M, 4)
    Returns matrix of shape (N, M).
    """
    if len(bboxes1) == 0 or len(bboxes2) == 0:
        return np.empty((len(bboxes1), len(bboxes2)))

    b1 = np.expand_dims(bboxes1, 1)  # (N, 1, 4)
    b2 = np.expand_dims(bboxes2, 0)  # (1, M, 4)

    xx1 = np.maximum(b1[..., 0], b2[..., 0])
    yy1 = np.maximum(b1[..., 1], b2[..., 1])
    xx2 = np.minimum(b1[..., 2], b2[..., 2])
    yy2 = np.minimum(b1[..., 3], b2[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)

    intersection = w * h
    area1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    area2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])

    union = area1 + area2 - intersection
    return np.where(union > 0, intersection / union, 0.0)


class PureKalmanFilter:
    """
    7-state linear Kalman Filter for bounding box tracking:
    State x: [u, v, s, r, u_dot, v_dot, s_dot]^T
    Measurement z: [u, v, s, r]^T
    """

    def __init__(self):
        self.dim_x = 7
        self.dim_z = 4

        # State transition matrix F
        self.F = np.eye(7)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        # Measurement function matrix H
        self.H = np.zeros((4, 7))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        # Covariance matrices P, R, Q
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 100.0

        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0

        self.Q = np.eye(7)
        self.Q[4:, 4:] *= 0.01

        # State vector
        self.x = np.zeros((7, 1))

    def predict(self):
        """Advance filter state."""
        if (self.x[6, 0] + self.x[2, 0]) <= 0:
            self.x[6, 0] = 0.0

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        """Update filter state with measurement z (4, 1)."""
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.dim_x)
        self.P = (I - K @ self.H) @ self.P


class KalmanBoxTracker:
    """
    Track instance managing individual tracked target.
    """

    count = 0

    def __init__(self, bbox, cls_id=0, conf=1.0):
        self.kf = PureKalmanFilter()
        self.kf.x[:4] = bbox_to_z(bbox)
        
        self.time_since_update = 0
        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.cls_id = int(cls_id)
        self.conf = float(conf)

    def update(self, bbox, cls_id=None, conf=None):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(bbox_to_z(bbox))
        if cls_id is not None:
            self.cls_id = int(cls_id)
        if conf is not None:
            self.conf = float(conf)

    def predict(self):
        pos = z_to_bbox(self.kf.predict())
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(pos)
        return self.history[-1]

    def get_state(self):
        return z_to_bbox(self.kf.x)[0]


class Sort:
    """
    SORT Tracker Manager.
    """

    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets=np.empty((0, 6))):
        self.frame_count += 1

        trks = np.zeros((len(self.trackers), 5))
        to_del = []

        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            trks[t, :4] = pos
            trks[t, 4] = 0
            if np.any(np.isnan(pos)):
                to_del.append(t)

        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)

        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, self.iou_threshold
        )

        for m in matched:
            det_idx, trk_idx = m[0], m[1]
            bbox = dets[det_idx, :4]
            conf = dets[det_idx, 4] if dets.shape[1] > 4 else 1.0
            cls_id = dets[det_idx, 5] if dets.shape[1] > 5 else 0
            self.trackers[trk_idx].update(bbox, cls_id=cls_id, conf=conf)

        for i in unmatched_dets:
            bbox = dets[i, :4]
            conf = dets[i, 4] if dets.shape[1] > 4 else 1.0
            cls_id = dets[i, 5] if dets.shape[1] > 5 else 0
            trk = KalmanBoxTracker(bbox, cls_id=cls_id, conf=conf)
            self.trackers.append(trk)

        ret = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1) and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                ret.append(
                    np.concatenate(
                        (d, [trk.id, trk.cls_id, trk.conf])
                    ).reshape(1, 7)
                )
            i -= 1

            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 7))


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections)),
            np.empty((0), dtype=int),
        )

    iou_matrix = calculate_iou(
        detections[:, :4] if len(detections) > 0 else np.empty((0, 4)),
        trackers[:, :4],
    )

    if min(iou_matrix.shape) > 0:
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matched_indices = np.array(list(zip(row_ind, col_ind)))
    else:
        matched_indices = np.empty((0, 2), dtype=int)

    unmatched_detections = []
    for d, det in enumerate(detections):
        if len(matched_indices) == 0 or d not in matched_indices[:, 0]:
            unmatched_detections.append(d)

    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if len(matched_indices) == 0 or t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)

    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)
