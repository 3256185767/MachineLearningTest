"""Run the trained future-pose model on a tracked RGB-video pose export."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from motion_prediction.forecast import PoseGRU
from motion_prediction.forecast_data import WindowSpec, _anchor_scale
from motion_prediction.joints import COMMON_JOINTS, COCO_COMMON_TO_PENN

SKELETON12 = ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6),
              (1, 7), (6, 7), (6, 8), (8, 10), (7, 9), (9, 11))


def eligible_histories(points, valid, track_ids, spec, stride):
    """Choose windows from history only; never inspect future pose for eligibility."""
    spec.validate()
    if points.shape != (len(track_ids), 12, 2) or valid.shape != (len(track_ids), 12):
        raise ValueError("Invalid video pose array shapes")
    windows = []
    for start in range(0, len(points) - spec.history - spec.future + 1, stride):
        end = start + spec.history
        ids = track_ids[start:end]
        if ids[0] < 0 or not np.all(ids == ids[0]):
            continue
        if not np.all(valid[start:end].sum(axis=1) >= spec.min_visible):
            continue
        anchor_scale = _anchor_scale(points, valid, end - 1)
        if anchor_scale is None:
            continue
        windows.append((start, int(ids[0]), *anchor_scale))
    return windows


def draw_skeleton(frame, points, valid, color, thickness=2):
    height, width = frame.shape[:2]
    in_frame = valid & np.isfinite(points).all(axis=1)
    in_frame &= (points[:, 0] >= 0) & (points[:, 0] < width)
    in_frame &= (points[:, 1] >= 0) & (points[:, 1] < height)
    for a, b in SKELETON12:
        if in_frame[a] and in_frame[b]:
            cv2.line(frame, tuple(np.rint(points[a]).astype(int)),
                     tuple(np.rint(points[b]).astype(int)), color, thickness)
    for xy in points[in_frame]:
        cv2.circle(frame, tuple(np.rint(xy).astype(int)), 2, color, -1)


def run(args):
    split = json.loads(args.split.read_text(encoding="utf-8"))
    spec = WindowSpec(**split["window_spec"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["split_sha256"] != hashlib.sha256(args.split.read_bytes()).hexdigest():
        raise ValueError("Checkpoint and split manifest do not match")
    if checkpoint["future"] != spec.future:
        raise ValueError("Checkpoint future length does not match split")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA unavailable; use --allow-cpu for debugging only")
    model = PoseGRU(spec.future, checkpoint["hidden"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with np.load(args.pose_prefix.with_suffix(".npz")) as pose:
        points = pose["common12_keypoints"][:, COCO_COMMON_TO_PENN].astype(np.float32)
        valid = pose["common12_valid"][:, COCO_COMMON_TO_PENN].astype(bool)
        track_ids = pose["track_ids"].astype(np.int32)
        frame_indices = pose["frame_indices"].astype(np.int32)
    pose_meta = json.loads(args.pose_prefix.with_suffix(".json").read_text(encoding="utf-8"))
    if tuple(pose_meta["joint_order_common12"]) != COMMON_JOINTS:
        raise ValueError("Pose joint order differs from training")
    if not np.array_equal(frame_indices, np.arange(len(points))):
        raise ValueError("Pose export frames must start at zero and be contiguous")
    video = Path(pose_meta["input_video"])
    windows = eligible_histories(points, valid, track_ids, spec, args.stride)
    if not windows:
        raise RuntimeError(f"No eligible history windows: need {spec.history} consecutive frames with >= {spec.min_visible} valid joints and visible hips at the last frame. No output written.")
    forecasts = []
    for start, _, anchor, scale in windows:
        history = points[start:start + spec.history]
        mask = valid[start:start + spec.history]
        normalized = (history - anchor) / scale
        normalized[~mask] = 0.0
        feature = np.concatenate((normalized, mask[:, :, None].astype(np.float32)), axis=2)
        tensor = torch.from_numpy(feature[None]).to(device)
        with torch.no_grad():
            predicted = model(tensor)[0].cpu().numpy()
        forecasts.append(predicted * scale + anchor)
    forecasts = np.stack(forecasts).astype(np.float32)
    starts = np.array([row[0] for row in windows], dtype=np.int32)
    ids = np.array([row[1] for row in windows], dtype=np.int32)
    future_indices = starts[:, None] + spec.history + np.arange(spec.future)[None]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"), forecast_keypoints=forecasts,
                        history_start_frames=starts, history_end_frames=starts + spec.history - 1,
                        future_frame_indices=future_indices, track_ids=ids)

    if args.ground_truth:
        with np.load(args.ground_truth) as gt:
            comparison_points = gt["keypoints"].astype(np.float32)
            comparison_valid = gt["valid"].astype(bool)
        if comparison_points.shape[0] < len(points):
            raise ValueError("Ground truth is shorter than the exported pose video")
        comparison_kind = "Penn Action manual annotations"
        input_mask = valid & comparison_valid[:len(points)]
        input_error = np.linalg.norm(points - comparison_points[:len(points)], axis=-1)
        input_detector_mpjpe = float(input_error[input_mask].mean()) if input_mask.any() else None
    else:
        comparison_points, comparison_valid = points, valid
        comparison_kind = "future detector output (not ground truth)"
        input_detector_mpjpe = None
    errors = []
    count = 0
    for i, (_, track_id, _, _) in enumerate(windows):
        targets = future_indices[i]
        mask = comparison_valid[targets].copy()
        if not args.ground_truth:
            mask &= (track_ids[targets] == track_id)[:, None]
        distance = np.linalg.norm(forecasts[i] - comparison_points[targets], axis=-1)
        errors.append(float(distance[mask].sum()))
        count += int(mask.sum())

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source video {video}")
    fps = float(pose_meta["fps_reported_by_video"])
    width, height = int(pose_meta["width"]), int(pose_meta["height"])
    movie = args.output.with_name(args.output.name + "_comparison.mp4")
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create comparison video {movie}")
    first_start, track_id, _, _ = windows[0]
    try:
        for step, frame_index in enumerate(future_indices[0]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read video frame {frame_index}")
            draw_skeleton(frame, comparison_points[frame_index], comparison_valid[frame_index], (0, 220, 0))
            draw_skeleton(frame, forecasts[0, step], np.ones(12, bool), (255, 0, 255))
            cv2.putText(frame, f"pred magenta / reference green  frame {frame_index}  track {track_id}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    result = {"pose_export": str(args.pose_prefix.resolve()), "checkpoint": str(args.checkpoint.resolve()),
              "source_video": str(video), "history_frames": spec.history, "future_frames": spec.future,
              "stride": args.stride, "eligible_windows": len(windows), "first_history_start": int(first_start),
              "first_history_end": int(first_start + spec.history - 1),
              "first_future_frames": future_indices[0].tolist(),
              "comparison_kind": comparison_kind, "comparison_mpjpe_px": sum(errors) / count if count else None,
              "coco_common12_to_penn_indices": COCO_COMMON_TO_PENN,
              "input_detector_mpjpe_px": input_detector_mpjpe,
              "comparison_valid_joint_targets": count,
              "note": "Predictions use only past detector poses. Comparison targets are never used for model input or window selection."
              " Penn image sequence playback FPS does not establish original temporal rate."}
    args.output.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pose_prefix", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/motion_prediction/forecast_gru_seed42/best.pt"))
    parser.add_argument("--split", type=Path, default=Path("results/motion_prediction/split_seed42.json"))
    parser.add_argument("--output", type=Path, default=Path("results/motion_prediction/video_forecast"))
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    run(args)


if __name__ == "__main__":
    main()
