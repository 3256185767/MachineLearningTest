"""Conservative single-person tracking for frame-wise detections."""

from dataclasses import dataclass

import numpy as np


def box_iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb - inter > 0 else 0.0


@dataclass
class Choice:
    index: int | None
    track_id: int
    reason: str


class SinglePersonTracker:
    def __init__(self, min_iou=0.2, max_center_distance=0.35, ambiguity_margin=0.1):
        self.min_iou = min_iou
        self.max_center_distance = max_center_distance
        self.ambiguity_margin = ambiguity_margin
        self.next_id = 0
        self.last_box = None
        self.last_keypoints = None
        self.last_mask = None
        self.active_id = -1

    def _start(self, index, boxes, points, masks, reason):
        self.active_id = self.next_id
        self.next_id += 1
        self._remember(index, boxes, points, masks)
        return Choice(index, self.active_id, reason)

    def _remember(self, index, boxes, points, masks):
        self.last_box = boxes[index].copy()
        self.last_keypoints = points[index].copy()
        self.last_mask = masks[index].copy()

    def choose(self, boxes, points, masks):
        if len(boxes) == 0:
            self.last_box = None
            self.active_id = -1
            return Choice(None, -1, "no_detection")
        if self.last_box is None:
            areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
            return self._start(int(np.argmax(areas)), boxes, points, masks, "new_track")
        candidates = []
        diagonal = max(float(np.linalg.norm(self.last_box[2:] - self.last_box[:2])), 1.0)
        for i, box in enumerate(boxes):
            iou = box_iou(self.last_box, box)
            common = self.last_mask & masks[i]
            if np.count_nonzero(common) >= 3:
                distance = float(np.median(np.linalg.norm(self.last_keypoints[common] - points[i][common], axis=1))) / diagonal
            else:
                distance = float(np.linalg.norm((self.last_box[:2] + self.last_box[2:]) / 2 - (box[:2] + box[2:]) / 2)) / diagonal
            if iou >= self.min_iou and distance <= self.max_center_distance:
                candidates.append((0.6 * iou + 0.4 * (1.0 - min(distance, 1.0)), i))
        if not candidates:
            self.last_box = None
            self.active_id = -1
            return Choice(None, -1, "association_failed")
        candidates.sort(reverse=True)
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < self.ambiguity_margin:
            self.last_box = None
            self.active_id = -1
            return Choice(None, -1, "ambiguous_association")
        index = candidates[0][1]
        self._remember(index, boxes, points, masks)
        return Choice(index, self.active_id, "matched")
