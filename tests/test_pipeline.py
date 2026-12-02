"""Regression checks only: no training, backward pass or pretrained download."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src.dataset import WillowDataset, build_transform, check_disjoint, person_crop_box, SquarePad
from src.evaluate import evaluate, existing_evaluation
from src.metrics import compute_metrics, voc11_ap
from src.runtime import file_hash, make_loader, select_device


class DataTests(unittest.TestCase):
    def test_person_index_and_context_box(self):
        data = WillowDataset("train")
        row = next(r for r in data.records if r["sample_id"] == "action0222#1")
        self.assertEqual(row["xml_object_index"], 2)
        self.assertEqual(row["bbox_voc"], [150, 51, 264, 208])
        self.assertEqual(list(person_crop_box(row["bbox_voc"], row["width"], row["height"])), row["context_crop_xyxy"])

    def test_multilabel_and_split_integrity(self):
        datasets = [WillowDataset(s) for s in ("train", "val", "test")]
        self.assertEqual([len(d) for d in datasets], [280, 210, 632])
        for a, b in ((0, 1), (0, 2), (1, 2)):
            check_disjoint(datasets[a], datasets[b])
        row = next(r for r in datasets[2].records if r["sample_id"] == "action0934#1")
        self.assertEqual(row["labels"], ["Photographing", "Walking"])
        self.assertEqual(sum(row["target"]), 2)
        with self.assertRaises(ValueError):
            WillowDataset("test", augment=True)

    def test_padding_preserves_entire_region(self):
        source = Image.new("RGB", (10, 20), (255, 0, 0))
        padded = SquarePad()(source)
        self.assertEqual(padded.size, (20, 20))
        self.assertEqual(padded.getpixel((5, 0)), (255, 0, 0))
        self.assertEqual(padded.getpixel((14, 19)), (255, 0, 0))
        transform = build_transform()
        self.assertTrue(torch.equal(transform(source), transform(source)))
        self.assertEqual(tuple(transform(source).shape), (3, 224, 224))
        self.assertEqual(person_crop_box([1, 1, 10, 20], 10, 20), (0, 0, 10, 20))
        with self.assertRaises(ValueError):
            person_crop_box([0, 1, 10, 20], 10, 20)

    def test_zero_worker_loader_and_batch(self):
        data = WillowDataset("train")
        loader = make_loader(data, 2, 0, torch.device("cpu"))
        images, targets, ids = next(iter(loader))
        self.assertEqual(tuple(images.shape), (2, 3, 224, 224))
        self.assertEqual(tuple(targets.shape), (2, 7))
        self.assertEqual(len(ids), 2)
        self.assertIsNone(loader.prefetch_factor)


class MetricTests(unittest.TestCase):
    def test_ap_definitions_differ(self):
        y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
        p = np.array([[.9, .1], [.8, .2], [.7, .3], [.6, .4]])
        metrics = compute_metrics(y, p, ["a", "b"])
        self.assertAlmostEqual(metrics["per_class"]["a"]["ap"], 5/6)
        self.assertAlmostEqual(metrics["per_class"]["a"]["ap_voc11"], (6+5*2/3)/11)

    def test_multilabel_is_not_argmax_ground_truth(self):
        y = np.array([[1, 0], [0, 1], [1, 1]])
        p = np.array([[.9, .1], [.1, .9], [.8, .9]])
        metrics = compute_metrics(y, p, ["a", "b"])
        self.assertEqual(metrics["samples"], 3)
        self.assertEqual(metrics["single_label_subset"]["samples"], 2)
        self.assertEqual(metrics["single_label_subset"]["excluded_multilabel_or_empty"], 1)
        self.assertEqual(metrics["micro_f1"], 1.)
        self.assertEqual(metrics["exact_match_accuracy"], 1.)
        self.assertEqual(metrics["top1_hits_any_true_label"], 1.)

    def test_absent_class_and_nonfinite(self):
        metrics = compute_metrics([[1, 0], [1, 0]], [[.8, .2], [.7, .3]], ["a", "b"])
        self.assertIsNone(metrics["per_class"]["b"]["ap"])
        self.assertEqual(metrics["ap_valid_classes"], 1)
        self.assertAlmostEqual(voc11_ap([1, 0], [.5, .5]), 1.)
        with self.assertRaises(ValueError):
            compute_metrics([[1, 0]], [[np.nan, .2]], ["a", "b"])


class GuardTests(unittest.TestCase):
    def test_cuda_required_by_default(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                select_device()
            self.assertEqual(select_device(allow_cpu=True).type, "cpu")

    def test_finished_test_is_reused_without_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)/"best.pt"
            checkpoint.write_bytes(b"fixture only")
            output = Path(temp)/"test"
            output.mkdir()
            (output/"evaluation_state.json").write_text(json.dumps(dict(status="complete", checkpoint_sha256=file_hash(checkpoint))))
            (output/"metrics.json").write_text('{"fixture":true}')
            with patch("src.evaluate.select_device", side_effect=AssertionError("must not run inference")):
                evaluate(SimpleNamespace(checkpoint=checkpoint))
            with self.assertRaises(RuntimeError):
                existing_evaluation(output, "different hash")
            (output/"evaluation_state.json").write_text(json.dumps(dict(status="failed", checkpoint_sha256=file_hash(checkpoint))))
            with self.assertRaises(RuntimeError):
                existing_evaluation(output, file_hash(checkpoint))


if __name__ == "__main__":
    unittest.main()
