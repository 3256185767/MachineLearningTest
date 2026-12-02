from io import BytesIO
import unittest
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from motion_prediction.forecast_data import WindowSpec
from motion_prediction.joints import COCO_JOINTS
from motion_prediction.ntu_adapter import make_window, read_sequence
from motion_prediction.ntu_train_data import NTUWindowDataset


def write_sequence(archive, sid, points, *, scale=72.0):
    data = BytesIO()
    np.savez(data, keypoints=points, keypoint_names=COCO_JOINTS, num_frames=len(points),
             body_index=0, origin=[100., 50.], scale=scale)
    archive.writestr(f"ntu_coco17_2d/sequences/{sid}.npz", data.getvalue())


class NTUTrainDataTests(unittest.TestCase):
    def test_stride_offsets_match_scoring_windows_and_load_without_open_archive(self):
        ids = [f"S001C002P00{n}R001A001" for n in range(1, 5)]
        points = np.ones((25, 17, 3), dtype=np.float32)
        points[..., 0] = np.arange(17)[None, :] + np.arange(25)[:, None] * 0.1
        points[..., 1] = np.arange(25)[:, None] * -0.2
        gaps = points.copy()
        gaps[20:, :, 2] = 0.5  # Start 10 has a valid history but no usable target.
        degenerate = points.copy()
        degenerate[..., :2] = 0  # No historical frame has a positive body span.
        archive_bytes = BytesIO()
        with ZipFile(archive_bytes, "w") as archive:
            write_sequence(archive, ids[0], degenerate)
            write_sequence(archive, ids[1], gaps)
            write_sequence(archive, ids[2], points)
            write_sequence(archive, ids[3], points, scale=np.nan)
        spec = WindowSpec(history=10, future=5, stride=2)
        with ZipFile(archive_bytes) as archive:
            dataset = NTUWindowDataset(archive, ids, spec, frame_counts=dict.fromkeys(ids, 25))
            expected = []
            eligible = 0
            for sid in ids[:3]:
                sequence = read_sequence(archive, sid)
                for start in range(0, 11, 2):
                    window = make_window(sequence, start, spec, joint_order="penn")
                    if window is not None:
                        eligible += 1
                        if window.target_valid.any():
                            expected.append(window)

        self.assertEqual(len(dataset), len(expected))
        self.assertEqual(dataset.stats["candidate_windows"], 24)
        self.assertEqual(dataset.stats["history_eligible_windows"], eligible)
        self.assertGreater(eligible, len(dataset))
        self.assertEqual(dataset.stats["indexed_sequences"], 2)
        self.assertEqual(dataset.stats["unscored_ids"], [ids[0], ids[3]])
        self.assertEqual(set(dataset.stats["read_errors"]), {ids[3]})
        self.assertEqual(dataset.stats["valid_joint_targets"], sum(int(w.target_valid.sum()) for w in expected))
        for position, window in enumerate(expected):
            for actual, reference in zip(dataset[position], (window.history, window.target, window.target_valid)):
                np.testing.assert_array_equal(actual.numpy(), reference)
        torch.testing.assert_close(dataset[-1][0], dataset[len(dataset) - 1][0])
        with self.assertRaises(IndexError):
            dataset[len(dataset)]
        _, _, mask = next(iter(DataLoader(dataset, batch_size=len(dataset), num_workers=0)))
        self.assertEqual(int(mask.sum()), dataset.stats["valid_joint_targets"])


if __name__ == "__main__":
    unittest.main()
