from concurrent.futures import Future
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from motion_prediction.forecast_data import WindowSpec
from motion_prediction.tracking import Choice
from motion_prediction.visual_inference import LivePoseForecaster, display_horizon, render_overlay
from motion_visual_test import App, forecast_description


class LivePreviewTests(unittest.TestCase):
    def setUp(self):
        self.spec = WindowSpec()
        self.inputs = []

        def model(features):
            self.inputs.append(features.clone())
            steps = torch.arange(1, 11, dtype=torch.float32).reshape(1, 10, 1, 1)
            return features[:, -1:, :, :2] + steps * .01

        self.live = LivePoseForecaster(model, self.spec, torch.device("cpu"))
        self.person = Choice(0, 4, "matched")
        x = np.arange(12, dtype=np.float32) * 5 + 50
        self.points = np.stack((x, x + 20), axis=1)
        self.full = np.ones(12, bool)
        self.sparse = np.arange(12) < 4

    def observe(self, frame, mask=None):
        return self.live.update(frame, self.person, self.points + frame,
                                self.full if mask is None else mask)[0]

    def warm_up(self):
        for t in range(9):
            self.assertIsNone(self.observe(t))
        return self.observe(9)

    def test_recent_gru_is_aligned_to_current_frame_and_new_observations_restore_full_horizon(self):
        original = self.warm_up()
        self.assertEqual(original.method, "gru")
        previous = self.observe(10, self.sparse)
        np.testing.assert_array_equal(previous.remaining(10), original.keypoints[1:])
        self.assertEqual(len(self.inputs), 1)
        self.observe(11, self.sparse)
        fresh = self.observe(12)
        self.assertEqual((fresh.method, fresh.origin, len(fresh.remaining(12))), ("gru_masked_history", 12, 10))
        np.testing.assert_array_equal(self.inputs[-1][0, -3:-1, :, 2], np.tile(self.sparse, (2, 1)))
        self.assertTrue((self.inputs[-1][0, -3:-1, ~self.sparse, :2] == 0).all())

    def test_stale_forecast_expires_and_persistence_contains_only_measured_joints(self):
        original = self.warm_up()
        for t in range(10, 19):
            older = self.observe(t, self.sparse)
            np.testing.assert_array_equal(older.remaining(t), original.keypoints[t - 9:])
        held = self.observe(19, self.sparse)
        self.assertEqual((held.method, held.origin, held.track_id), ("last_pose", 19, 4))
        np.testing.assert_array_equal(held.valid, self.sparse)
        np.testing.assert_array_equal(held.keypoints[-1, self.sparse], (self.points + 19)[self.sparse])
        result = {"current_keypoints": [None] * 12, "forecast_keypoints": held.keypoints.tolist(),
                  "forecast_method": held.method, "forecast_valid": held.valid.tolist()}
        overlay = np.asarray(render_overlay(Image.new("RGB", (240, 220)), result, 10))
        self.assertTrue(np.any(np.all(overlay == (255, 150, 0), axis=2)))
        self.assertFalse(overlay[:4, :4].any())  # The masked placeholder at (0, 0) is never drawn.
        self.assertIsNone(self.observe(20, np.zeros(12, bool)))
        self.assertEqual(len(self.inputs), 1)
        # One good frame following a long outage cannot by itself authorize a new GRU window.
        self.assertEqual(self.observe(21).method, "last_pose")
        for t in range(22, 30):
            self.observe(t)
        self.assertEqual(self.observe(30).method, "gru")

    def test_missing_ambiguous_and_new_tracks_do_not_inherit_an_older_persons_history(self):
        missing = Choice(None, -1, "no_detection")
        uncertain = Choice(None, -1, "ambiguous_association")
        empty = np.zeros(12, bool)
        for reason in (uncertain, Choice(None, -1, "association_failed")):
            self.live.reset()
            self.warm_up()
            self.assertIsNone(self.live.update(10, reason, self.points, empty)[0])
            self.assertIsNone(self.live.update(11, missing, self.points, empty)[0])
        self.live.reset()
        prior = self.warm_up()
        cached = self.live.update(10, missing, self.points, empty)[0]
        self.assertEqual((cached.origin, cached.track_id), (prior.origin, prior.track_id))
        self.assertIsNone(self.live.update(11, Choice(0, 5, "new_track"), self.points, self.full)[0])
        self.live.reset()
        self.warm_up()
        for t in range(10, 19):
            self.assertEqual(len(self.live.update(t, missing, self.points, empty)[0].remaining(t)), 19 - t)
        self.assertIsNone(self.live.update(19, missing, self.points, empty)[0])
        self.live.reset()
        self.assertIsNone(self.observe(0))  # Same numeric ID in a newly opened video.
        for t in range(1, 15):
            self.assertIsNone(self.observe(t, self.sparse))

    def test_saved_and_displayed_horizon_agree_after_eof(self):
        self.warm_up()
        forecast = self.observe(10, self.sparse)
        frame = Image.new("RGB", (240, 220))
        result = {"frame_index": 10, "video_frames": 11, "forecast_keypoints": forecast.remaining(10).tolist(),
                  "forecast_method": forecast.method, "forecast_origin_frame_index": forecast.origin,
                  "forecast_track_id": forecast.track_id, "forecast_valid": forecast.valid.tolist(),
                  "current_keypoints": [None] * 12, "valid_joints": 0, "track_id": -1,
                  "history_frames": 0, "history_required": 10, "future_frames": 10, "device": "cpu", "status": "test"}
        self.assertEqual(display_horizon(result, 10), 9)
        self.assertIn("+9", forecast_description(result, 10))
        rgb = np.asarray(render_overlay(frame, result, 10))
        self.assertTrue(((rgb[..., 0] == 255) & (rgb[..., 2] == 255)).any())
        app = App.__new__(App)
        app.closed, app.running = False, True
        app.result, app.frame, app.kind = result, frame, "step"
        app.root, app.status, app.horizon = Mock(), Mock(), Mock()
        app.horizon.get.return_value = 10
        app.future = Future()
        app.future.set_result(None)
        app.tick()
        self.assertFalse(app.running)
        self.assertIs(app.result, result)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            png = Path(temp) / "tail.png"
            with patch("motion_visual_test.filedialog.asksaveasfilename", return_value=str(png)):
                app.save_result()
            saved = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual((saved["requested_future_offset"], saved["display_future_offset"],
                              saved["display_target_frame_index"]), (10, 9, 19))
            self.assertTrue(png.is_file())
