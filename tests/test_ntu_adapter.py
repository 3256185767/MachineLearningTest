from io import BytesIO
import unittest
from zipfile import ZipFile

import numpy as np

from motion_prediction.forecast_data import WindowSpec, _anchor_scale
from motion_prediction.joints import COCO_COMMON_TO_PENN, COCO_JOINTS
from motion_prediction.ntu_adapter import make_window, read_sequence


SEQUENCE_ID = "S001C002P001R001A001"


def load_fixture(keypoints, *, min_score=1.0, **overrides):
    fields = dict(keypoints=keypoints, keypoint_names=np.array(COCO_JOINTS),
                  num_frames=len(keypoints), origin=np.array([101., 57.], np.float32),
                  scale=np.float32(77.), body_index=1)
    fields.update(overrides)
    payload, archive = BytesIO(), BytesIO()
    np.savez(payload, **fields)
    with ZipFile(archive, "w") as outer:
        outer.writestr(f"ntu_coco17_2d/sequences/{SEQUENCE_ID}.npz", payload.getvalue())
    with ZipFile(archive) as outer:
        return read_sequence(outer, SEQUENCE_ID, min_score=min_score)


class NTUAdapterTests(unittest.TestCase):
    def setUp(self):
        frames = np.arange(23)[:, None]
        joints = np.arange(17)[None, :]
        self.kp = np.ones((23, 17, 3), np.float32)
        self.kp[..., 0] = joints * .04 + frames * .02
        self.kp[..., 1] = joints * -.01 + frames * .005

    def test_read_coco_body_and_mask_with_explicit_cutoff(self):
        self.kp[0, 5, 2] = .5
        self.kp[0, 6, 2] = 0
        self.kp[0, 7, 0] = np.nan
        self.kp[0, 8, 2] = np.inf
        seq = load_fixture(self.kp)
        np.testing.assert_equal(seq.points, self.kp[:, 5:17, :2])
        np.testing.assert_equal(seq.scores, self.kp[:, 5:17, 2])
        self.assertFalse(seq.valid[0, :4].any())
        relaxed = load_fixture(self.kp, min_score=.5)
        self.assertTrue(relaxed.valid[0, 0])
        self.assertFalse(relaxed.valid[0, 1:4].any())
        self.assertEqual(seq.body_index, 1)
        np.testing.assert_equal(seq.origin, [101, 57])
        self.assertEqual(seq.source_scale, 77)
        window = make_window(seq, 0, joint_order="coco")
        np.testing.assert_equal(window.history[0, :4], np.zeros((4, 3)))

    def test_reject_unexpected_joint_order_or_frame_count(self):
        reversed_names = np.array(COCO_JOINTS[::-1])
        for overrides in ({"keypoint_names": reversed_names}, {"num_frames": len(self.kp) + 1}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                load_fixture(self.kp, **overrides)

    def test_penn_order_and_targets_round_trip(self):
        seq = load_fixture(self.kp)
        coco = make_window(seq, 2, joint_order="coco")
        penn = make_window(seq, 2)
        self.assertEqual(penn.history.shape, (10, 12, 3))
        self.assertEqual(penn.history.dtype, np.float32)
        self.assertEqual(penn.target.shape, (10, 12, 2))
        np.testing.assert_equal(penn.history, coco.history[:, COCO_COMMON_TO_PENN])
        np.testing.assert_equal(penn.target, coco.target[:, COCO_COMMON_TO_PENN])
        np.testing.assert_equal(penn.target_valid, coco.target_valid[:, COCO_COMMON_TO_PENN])
        np.testing.assert_allclose(penn.anchor, seq.points[11, 6:8].mean(axis=0))
        np.testing.assert_allclose(coco.target * coco.scale + coco.anchor, seq.points[12:22], atol=1e-6)
        # The established Penn pixel rule and window coordinates agree after
        # an arbitrary positive scale and translation into pixel-sized units.
        large_xy = seq.points[:, COCO_COMMON_TO_PENN] * 100 + 300
        large_valid = seq.valid[:, COCO_COMMON_TO_PENN]
        anchor, scale = _anchor_scale(large_xy, large_valid, 11)
        np.testing.assert_allclose(penn.history[..., :2], (large_xy[2:12] - anchor) / scale, atol=2e-6)

    def test_future_visibility_and_clip_transform_cannot_change_history(self):
        first = make_window(load_fixture(self.kp), 0)
        changed = self.kp.copy()
        changed[..., :2] = changed[..., :2] * 3 + np.array([1., -1.], np.float32)
        changed[10:, :, :2] = np.nan
        second = make_window(load_fixture(changed, origin=np.array([33., 88.]), scale=.25), 0)
        np.testing.assert_allclose(second.history, first.history, atol=1e-6)
        self.assertFalse(second.target_valid.any())
        self.assertTrue(np.all(second.target == 0))

    def test_missing_hips_history_coverage_and_degenerate_scale(self):
        # Positive spans below four archive units are ordinary in this data.
        self.assertLess(make_window(load_fixture(self.kp), 0).scale, 4.0)
        missing_hip = self.kp.copy()
        missing_hip[9, 11, 2] = 0
        self.assertIsNone(make_window(load_fixture(missing_hip), 0))
        sparse_history = self.kp.copy()
        sparse_history[3, 5:12, 2] = 0
        self.assertIsNone(make_window(load_fixture(sparse_history), 0, WindowSpec(min_visible=6)))
        self.kp[9, :, :2] = 1
        self.assertIsNone(make_window(load_fixture(self.kp), 0))


if __name__ == "__main__":
    unittest.main()

