"""Export a temporal COCO-17 pose track from an RGB video."""

import argparse
import importlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motion_prediction.joints import COCO_JOINTS, COCO_TO_COMMON, COMMON_JOINTS  # noqa: E402
from motion_prediction.tracking import SinglePersonTracker  # noqa: E402


def draw_overlay(frame, points, mask, box, track_id, reason, skeleton):
    frame = frame.copy()
    if track_id < 0:
        cv2.putText(frame, f"missing: {reason}", (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return frame
    x1, y1, x2, y2 = np.rint(box).astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(frame, f"track {track_id}", (max(x1, 0), max(y1 - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for a, b in skeleton:
        if mask[a] and mask[b]:
            cv2.line(frame, tuple(np.rint(points[a]).astype(int)), tuple(np.rint(points[b]).astype(int)), (255, 0, 255), 2)
    for xy, valid in zip(points, mask):
        if valid:
            cv2.circle(frame, tuple(np.rint(xy).astype(int)), 3, (0, 255, 255), -1)
    return frame


def export(args):
    pose = importlib.import_module("姿态识别.main")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable; use --allow-cpu only for debugging")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    weights = args.weights or Path(pose.default_weights_path())
    model, transform = pose.load_model(device, args.box_threshold, str(weights))
    capture, temp_source = pose.open_video(str(args.video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not np.isfinite(fps) or fps <= 0:
        raise RuntimeError("Video FPS is unavailable; cannot construct timestamps")
    if width <= 0 or height <= 0:
        raise RuntimeError("Video frame dimensions are unavailable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    temp_video.close()
    writer = cv2.VideoWriter(temp_video.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Cannot create overlay video")
    tracker = SinglePersonTracker(args.min_iou, args.max_distance, args.ambiguity_margin)
    records = []
    events = []
    try:
        for frame_index in range(args.max_frames):
            ok, frame = capture.read()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            prediction = pose.detect_poses(model, transform, image, device)
            prediction, _ = pose.suppress_overlaps(prediction, args.overlap_threshold)
            keep = prediction["scores"].numpy() >= args.box_threshold
            boxes = prediction["boxes"].numpy()[keep].astype(np.float32)
            points_all = prediction["keypoints"].numpy()[keep, :, :2].astype(np.float32)
            scores_all = prediction["keypoints_scores"].numpy()[keep].astype(np.float32)
            masks_all = (scores_all >= args.keypoint_threshold) & np.isfinite(points_all).all(axis=2)
            masks_all &= (points_all[:, :, 0] >= 0) & (points_all[:, :, 0] < width)
            masks_all &= (points_all[:, :, 1] >= 0) & (points_all[:, :, 1] < height)
            choice = tracker.choose(boxes, points_all, masks_all)
            if choice.index is None:
                points = np.full((17, 2), np.nan, np.float32)
                scores = np.zeros(17, np.float32)
                mask = np.zeros(17, bool)
                box = np.full(4, np.nan, np.float32)
                events.append({"frame": frame_index, "reason": choice.reason})
            else:
                points = points_all[choice.index].copy()
                scores = scores_all[choice.index].copy()
                mask = masks_all[choice.index].copy()
                points[~mask] = np.nan
                box = boxes[choice.index].copy()
                if choice.reason != "matched":
                    events.append({"frame": frame_index, "reason": choice.reason, "track_id": choice.track_id})
            records.append((points, scores, mask, box, choice.track_id, choice.index is not None))
            writer.write(draw_overlay(frame, points, mask, box, choice.track_id, choice.reason, pose.SKELETON))
            if frame_index == 0 or (frame_index + 1) % 10 == 0:
                print(f"frame {frame_index + 1}/{args.max_frames}: {choice.reason}, track {choice.track_id}", flush=True)
    finally:
        capture.release()
        writer.release()
        if temp_source:
            Path(temp_source).unlink(missing_ok=True)
    if not records:
        Path(temp_video.name).unlink(missing_ok=True)
        raise RuntimeError("No frames could be read")
    n = len(records)
    keypoints = np.stack([r[0] for r in records])
    keypoint_scores = np.stack([r[1] for r in records])
    valid = np.stack([r[2] for r in records])
    boxes = np.stack([r[3] for r in records])
    track_ids = np.array([r[4] for r in records], dtype=np.int32)
    observed = np.array([r[5] for r in records], dtype=bool)
    common_idx = np.array(COCO_TO_COMMON)
    np.savez_compressed(
        args.output.with_suffix(".npz"), keypoints=keypoints, keypoint_scores=keypoint_scores,
        valid=valid, boxes=boxes, track_ids=track_ids, frame_indices=np.arange(n, dtype=np.int32),
        timestamps_s=np.arange(n, dtype=np.float64) / fps, observed=observed,
        common12_keypoints=keypoints[:, common_idx],
        common12_scores=keypoint_scores[:, common_idx], common12_valid=valid[:, common_idx],
    )
    overlay = args.output.with_name(args.output.name + "_overlay.mp4")
    shutil.copyfile(temp_video.name, overlay)
    Path(temp_video.name).unlink(missing_ok=True)
    metadata = {
        "input_video": str(args.video.resolve()),
        "source_note": ("Input demo already contains pose drawings; used for pipeline QA only."
                        if args.video.name == "2026-11-02 12-57-17_pose.mp4" else "Pose coordinates require independent accuracy assessment."),
        "frames_processed": n, "fps_reported_by_video": fps, "timestamp_rule": "frame_index / video FPS",
        "width": width, "height": height, "coordinate_unit": "original video pixels, top-left origin",
        "joint_order_coco17": COCO_JOINTS, "joint_order_common12": COMMON_JOINTS,
        "common12_indices_from_coco17": COCO_TO_COMMON,
        "thresholds": {"box_score": args.box_threshold, "keypoint_score": args.keypoint_threshold,
                       "overlap_suppression": args.overlap_threshold, "min_iou": args.min_iou,
                       "max_keypoint_distance_relative_to_box_diagonal": args.max_distance,
                       "ambiguity_margin": args.ambiguity_margin},
        "missing_rule": "On no detection or uncertain association, write NaN coordinates, zero scores, false masks, and track ID -1; next observation gets a new ID.",
        "events": events,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {n} frames to {args.output.with_suffix('.npz')} and {overlay}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/motion_prediction/demo120"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--box-threshold", type=float, default=0.7)
    parser.add_argument("--keypoint-threshold", type=float, default=0.5)
    parser.add_argument("--overlap-threshold", type=float, default=0.8)
    parser.add_argument("--min-iou", type=float, default=0.2)
    parser.add_argument("--max-distance", type=float, default=0.35)
    parser.add_argument("--ambiguity-margin", type=float, default=0.1)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    export(args)


if __name__ == "__main__":
    main()
