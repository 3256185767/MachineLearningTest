import unittest

import numpy as np
import torch

from motion_prediction.forecast_data import WindowSpec
from motion_prediction.ntu_adapter import NTUSequence
from motion_prediction.ntu_preview import score_sequence, select_validation_ids, summarize


class NTUPreviewTests(unittest.TestCase):
    def test_sampling_uses_only_provided_ids_and_is_stable_per_action(self):
        ids = [f"S001C001P{p:03d}R001A{a:03d}" for p in range(1, 12) for a in (1, 9, 23)]
        chosen = select_validation_ids(ids, [1, 9, 23], 3, 42)
        self.assertEqual(len(chosen), 9)
        self.assertEqual(select_validation_ids(list(reversed(ids)), [9], 3, 42),
                         [row for row in chosen if row[0] == 9])
        self.assertTrue(all(sid in ids for _, sid in chosen))

    def test_all_methods_share_the_future_mask_and_use_joint_weighted_errors(self):
        spec = WindowSpec(history=2, future=2)
        points = np.zeros((8, 12, 2), dtype=np.float32)
        points[:, :, 0] = np.arange(12)
        points[:, :, 1] = np.arange(8)[:, None]
        valid = np.ones((8, 12), dtype=bool)
        valid[3, 1:] = False
        valid[6:] = False  # A history can be usable even when all its targets are missing.
        seq = NTUSequence("synthetic", points, valid.astype(np.float32), valid, 0,
                          np.zeros(2, np.float32), 1.0)

        def repeat_last(x):
            return x[:, -1:, :, :2].expand(-1, 2, -1, -1)

        row, example = score_sequence(seq, "synthetic", 9, spec, 4, repeat_last,
                                      torch.device("cpu"), True)
        result = summarize([row])
        self.assertEqual(row["eligible_starts"], [0, 4])
        self.assertEqual(result["windows_with_scored_targets"], 1)
        self.assertEqual(result["valid_joint_targets"], 13)
        self.assertEqual(result["joint_target_slots_in_eligible_windows"], 48)
        self.assertAlmostEqual(result["mpjpe_normalized"]["last_pose"], 14 / (11 * 13))
        self.assertEqual(result["mpjpe_normalized"]["penn_gru"], result["mpjpe_normalized"]["last_pose"])
        self.assertAlmostEqual(result["mpjpe_normalized"]["constant_velocity"], 0.0)
        self.assertEqual(example.start, 0)


if __name__ == "__main__":
    unittest.main()
