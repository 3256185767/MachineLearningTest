import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from motion_prediction import visual_inference
from motion_prediction.forecast import PoseGRU
from motion_prediction.forecast_data import WindowSpec
from motion_prediction.joints import COMMON_JOINTS


class VideoCheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        root_patch = patch.object(visual_inference, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        results = self.root / "results/motion_prediction"
        (results / "ntu120").mkdir(parents=True)

        self.spec = WindowSpec()
        self.archive_sha = "a" * 64
        penn_sha = self.write_manifest(results / "split_seed42.json", {
            "window_spec": asdict(self.spec),
            "joint_order": COMMON_JOINTS,
        })
        ntu_sha = self.write_manifest(results / "ntu120/split.json", {
            "archive_sha256": self.archive_sha,
            "history": self.spec.history,
            "future": self.spec.future,
        })
        self.model = PoseGRU(self.spec.future, hidden=8).eval()
        self.penn = {
            "future": self.spec.future,
            "hidden": 8,
            "model": self.model.state_dict(),
            "split_sha256": penn_sha,
        }
        self.ntu = {
            **self.penn,
            "training_dataset": "ntu120",
            "model_name": "gru",
            "archive_sha256": self.archive_sha,
            "split_sha256": ntu_sha,
            "window_spec": asdict(self.spec),
            "joint_order": "penn",
            "min_score": 1.0,
        }

    @staticmethod
    def write_manifest(path, manifest):
        raw = json.dumps(manifest).encode("utf-8")
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, checkpoint):
        path = self.root / "best.pt"
        torch.save(checkpoint, path)
        return visual_inference.load_video_forecaster(path, torch.device("cpu"))

    def test_legacy_penn_and_ntu_checkpoints(self):
        for checkpoint, dataset in ((self.penn, "penn_action"), (self.ntu, "ntu120")):
            with self.subTest(dataset=dataset):
                model, spec, training_dataset, digest = self.load(checkpoint)
                self.assertEqual((spec, training_dataset), (self.spec, dataset))
                self.assertEqual(digest, hashlib.sha256((self.root / "best.pt").read_bytes()).hexdigest())
                self.assertFalse(model.training)
                inputs = torch.zeros(2, spec.history, 12, 3)
                with torch.inference_mode():
                    predicted = model(inputs)
                    self.assertEqual(tuple(predicted.shape), (2, spec.future, 12, 2))
                    torch.testing.assert_close(predicted, self.model(inputs))

    def test_rejects_mismatched_metadata(self):
        for checkpoint, change in (
            (self.penn, {"training_dataset": "unknown"}),
            (self.penn, {"split_sha256": self.ntu["split_sha256"]}),
            (self.penn, {"future": self.spec.future + 1}),
            (self.ntu, {"split_sha256": self.penn["split_sha256"]}),
            (self.ntu, {"archive_sha256": "b" * 64}),
            (self.ntu, {"model_name": "lstm"}),
            (self.ntu, {"joint_order": "coco"}),
            (self.ntu, {"window_spec": {**asdict(self.spec), "history": self.spec.history - 1}}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load({**checkpoint, **change})

    def test_rejects_incompatible_gru_weights(self):
        other_model = PoseGRU(self.spec.future, hidden=16)
        with self.assertRaises((RuntimeError, ValueError)):
            self.load({**self.ntu, "model": other_model.state_dict()})


if __name__ == "__main__":
    unittest.main()
