import unittest

import numpy as np

from motion_prediction.joints import COCO_TO_COMMON, COCO_COMMON_TO_PENN, COMMON_JOINTS, PENN_TO_COMMON
from motion_prediction.tracking import SinglePersonTracker


class MappingTests(unittest.TestCase):
    def test_same_order(self):
        self.assertEqual(len(COMMON_JOINTS), 12)
        self.assertEqual(PENN_TO_COMMON, tuple(range(1, 13)))
        self.assertEqual(COCO_TO_COMMON, tuple(range(5, 17)))
        penn = np.arange(13)
        coco = np.arange(17)
        np.testing.assert_array_equal(penn[list(PENN_TO_COMMON)], np.arange(1, 13))
        np.testing.assert_array_equal(coco[list(COCO_TO_COMMON)], np.arange(5, 17))
        self.assertEqual(COCO_COMMON_TO_PENN, (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10))
        np.testing.assert_array_equal(np.array(COCO_COMMON_TO_PENN)[list(COCO_COMMON_TO_PENN)], np.arange(12))


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SinglePersonTracker()
        self.points = np.zeros((1, 17, 2), np.float32)
        self.mask = np.ones((1, 17), bool)

    def test_missing_starts_new_id(self):
        a = self.tracker.choose(np.array([[0, 0, 100, 100]], np.float32), self.points, self.mask)
        missing = self.tracker.choose(np.empty((0, 4), np.float32), self.points[:0], self.mask[:0])
        b = self.tracker.choose(np.array([[0, 0, 100, 100]], np.float32), self.points, self.mask)
        self.assertEqual((a.track_id, missing.track_id, b.track_id), (0, -1, 1))

    def test_person_switch_never_reuses_id(self):
        self.tracker.choose(np.array([[0, 0, 100, 100]], np.float32), self.points, self.mask)
        far = self.tracker.choose(np.array([[500, 0, 600, 100]], np.float32), self.points, self.mask)
        new = self.tracker.choose(np.array([[500, 0, 600, 100]], np.float32), self.points, self.mask)
        self.assertEqual((far.reason, far.track_id, new.track_id), ("association_failed", -1, 1))

    def test_ambiguous_match_is_missing(self):
        box = np.array([[0, 0, 100, 100]], np.float32)
        self.tracker.choose(box, self.points, self.mask)
        boxes = np.repeat(box, 2, axis=0)
        choice = self.tracker.choose(boxes, np.repeat(self.points, 2, axis=0), np.repeat(self.mask, 2, axis=0))
        self.assertEqual((choice.reason, choice.track_id), ("ambiguous_association", -1))


if __name__ == "__main__":
    unittest.main()
