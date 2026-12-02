import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from motion_prediction.forecast import PoseGRU, baseline, masked_mse
from motion_prediction.forecast_data import PennWindowDataset, WindowSpec, make_split, valid_starts
from motion_prediction.predict_video import eligible_histories


class ForecastDataTests(unittest.TestCase):
    def setUp(self):
        self.points = np.zeros((25, 12, 2), np.float32)
        self.points[:, :, 0] = np.arange(12)[None] * 10 + np.arange(25)[:, None]
        self.points[:, :, 1] = np.arange(12)[None] * 5
        self.valid = np.ones((25, 12), bool)
        self.spec = WindowSpec(10, 10, 1, 8)

    def test_window_count_and_missing_frame(self):
        self.assertEqual(valid_starts(self.points, self.valid, self.spec), list(range(6)))
        self.valid[12] = False
        self.assertEqual(valid_starts(self.points, self.valid, self.spec), [])

    def test_split_by_video_and_history_only_normalization(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            for sid, train in (("a", True), ("b", True), ("c", True), ("d", False)):
                np.savez(root / f"{sid}.npz", keypoints=self.points, valid=self.valid, official_train=np.array(train))
            split = make_split(root, 42, 0.25)
            self.assertEqual(set(split["test_ids"]), {"d"})
            self.assertFalse(set(split["train_ids"]) & set(split["val_ids"]))
            data = PennWindowDataset(root, ["a"], self.spec)
            self.assertEqual(len(data), 6)
            history, target, mask, scale, anchor, sid, start = data[0]
            self.assertEqual((history.shape, target.shape, mask.shape), ((10, 12, 3), (10, 12, 2), (10, 12)))
            self.assertEqual((sid, start), ("a", 0))
            np.testing.assert_allclose(anchor.numpy(), self.points[9, [6, 7]].mean(axis=0))
            np.testing.assert_allclose(target[0].numpy() * scale.numpy() + anchor.numpy(), self.points[10], atol=1e-4)


class ForecastModelTests(unittest.TestCase):
    def test_video_eligibility_uses_history_and_track(self):
        points = np.zeros((25, 12, 2), np.float32)
        points[:, :, 0] = np.arange(12) * 10
        valid = np.ones((25, 12), bool)
        ids = np.zeros(25, np.int32)
        spec = WindowSpec(10, 10, 1, 6)
        self.assertEqual([x[0] for x in eligible_histories(points, valid, ids, spec, 1)], list(range(6)))
        valid[19:] = False  # Future visibility must not control window selection.
        self.assertEqual([x[0] for x in eligible_histories(points, valid, ids, spec, 1)], list(range(6)))
        ids[5] = 1
        self.assertEqual(eligible_histories(points, valid, ids, spec, 1), [])

    def test_baselines_and_model_shape(self):
        history = torch.zeros(2, 10, 12, 3)
        history[:, :, :, 2] = 1
        history[:, -2, :, 0] = 2
        history[:, -1, :, 0] = 3
        last = baseline(history, 4, "last_pose")
        velocity = baseline(history, 4, "constant_velocity")
        self.assertEqual(last.shape, (2, 4, 12, 2))
        self.assertTrue(torch.all(last[..., 0] == 3))
        self.assertTrue(torch.all(velocity[:, -1, :, 0] == 7))
        self.assertEqual(PoseGRU(4, 16)(history).shape, (2, 4, 12, 2))
        self.assertEqual(float(masked_mse(last, last, torch.ones(2, 4, 12, dtype=torch.bool))), 0.0)


if __name__ == "__main__":
    unittest.main()
