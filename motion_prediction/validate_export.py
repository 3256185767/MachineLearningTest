"""Validate a saved NPZ and sample its overlay for visual inspection."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_prediction.export_video import draw_overlay


def validate(prefix):
    meta = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(prefix.with_suffix(".npz")) as data:
        n = meta["frames_processed"]
        assert data["keypoints"].shape == (n, 17, 2)
        assert data["keypoint_scores"].shape == data["valid"].shape == (n, 17)
        assert data["common12_keypoints"].shape == (n, 12, 2)
        assert data["common12_valid"].shape == (n, 12)
        assert data["boxes"].shape == (n, 4)
        np.testing.assert_array_equal(data["frame_indices"], np.arange(n))
        assert np.all(np.diff(data["timestamps_s"]) > 0)
        np.testing.assert_allclose(data["timestamps_s"], np.arange(n) / meta["fps_reported_by_video"])
        np.testing.assert_array_equal(data["common12_keypoints"], data["keypoints"][:, 5:17])
        np.testing.assert_array_equal(data["common12_valid"], data["valid"][:, 5:17])
        np.testing.assert_array_equal(data["observed"], data["track_ids"] >= 0)
        missing = ~data["observed"]
        assert np.isnan(data["keypoints"][missing]).all()
        assert np.all(data["keypoint_scores"][missing] == 0)
        assert not data["valid"][missing].any()
        assert np.all(data["track_ids"][missing] == -1)
        points = data["keypoints"]
        valid = data["valid"]
        assert np.isfinite(points[valid]).all()
        assert np.all((points[:, :, 0][valid] >= 0) & (points[:, :, 0][valid] < meta["width"]))
        assert np.all((points[:, :, 1][valid] >= 0) & (points[:, :, 1][valid] < meta["height"]))
        tracks = sorted(set(data["track_ids"].tolist()) - {-1})
        observed_count = int(data["observed"].sum())
        saved_points = data["keypoints"].copy()
        saved_valid = data["valid"].copy()
        saved_boxes = data["boxes"].copy()
        saved_ids = data["track_ids"].copy()
    overlay = prefix.with_name(prefix.name + "_overlay.mp4")
    cap = cv2.VideoCapture(str(overlay))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n
    sample_ids = sorted(set([0, n // 3, 2 * n // 3, n - 1]))
    frames = []
    source = cv2.VideoCapture(meta["input_video"])
    assert source.isOpened()
    skeleton = __import__("姿态识别.main", fromlist=["SKELETON"]).SKELETON
    reconstruction_errors = []
    for index in sample_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        assert ok
        source.set(cv2.CAP_PROP_POS_FRAMES, index)
        source_ok, original = source.read()
        assert source_ok
        reason = "matched" if saved_ids[index] >= 0 else "no_detection"
        reconstructed = draw_overlay(original, saved_points[index], saved_valid[index],
                                     saved_boxes[index], int(saved_ids[index]), reason, skeleton)
        error = float(np.mean(np.abs(reconstructed.astype(np.int16) - frame.astype(np.int16))))
        reconstruction_errors.append(round(error, 3))
        assert error < 15, f"Frame {index} does not reconstruct from saved skeleton: MAE={error}"
        scale = 480 / frame.shape[1]
        frames.append(cv2.resize(frame, (480, round(frame.shape[0] * scale))))
    cap.release()
    source.release()
    contact_sheet = np.vstack(frames)
    sheet_path = prefix.with_name(prefix.name + "_review.jpg")
    cv2.imencode(".jpg", contact_sheet)[1].tofile(str(sheet_path))
    result = {"frames": n, "observed": observed_count, "missing": n - observed_count,
              "track_ids": tracks, "timestamps_monotonic": True, "coordinates_in_bounds": True,
              "common12_matches_coco17": True, "overlay_frames": n,
              "reconstruction_sample_frames": sample_ids, "reconstruction_mae": reconstruction_errors,
              "review_sheet": str(sheet_path)}
    output = prefix.with_name(prefix.name + "_validation.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", type=Path)
    validate(parser.parse_args().prefix)
