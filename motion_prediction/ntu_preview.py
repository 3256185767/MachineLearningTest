"""Compare the frozen Penn GRU and two baselines on a small, fixed NTU validation sample."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from motion_prediction.forecast import PoseGRU, baseline
from motion_prediction.forecast_data import WindowSpec, load_split
from motion_prediction.joints import COMMON_JOINTS, COCO_COMMON_TO_PENN
from motion_prediction.ntu_adapter import make_window, read_sequence
from motion_prediction.ntu_manifest import default_archive_path, stream_sha256
from motion_prediction.ntu_replay import ReplayExample, write_replay


RESULTS = Path("results/motion_prediction")
MODELS = ("penn_gru", "last_pose", "constant_velocity")


def select_validation_ids(val_ids, actions, per_action, seed):
    """Sample before looking at coordinates, target visibility or prediction error."""
    selected = []
    for action in actions:
        pool = sorted(sid for sid in val_ids if sid.endswith(f"A{action:03d}"))
        if not pool:
            raise ValueError(f"Validation split has no sequences for A{action:03d}")
        # Each action has a stable draw even if the other requested actions change.
        rng = random.Random(f"ntu120:{seed}:{action}")
        selected.extend((action, sid) for sid in rng.sample(pool, min(per_action, len(pool))))
    return selected


def load_penn_model(checkpoint_path, training_split, device):
    raw_split = training_split.read_bytes()
    training = json.loads(raw_split)
    spec = WindowSpec(**training["window_spec"])
    spec.validate()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["split_sha256"] != hashlib.sha256(raw_split).hexdigest():
        raise ValueError("Penn checkpoint does not match its training manifest")
    if checkpoint["future"] != spec.future or tuple(training["joint_order"]) != COMMON_JOINTS:
        raise ValueError("Penn checkpoint horizon or joint order differs from its training protocol")
    model = PoseGRU(spec.future, checkpoint["hidden"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), spec, checkpoint["split_sha256"]


def summarize(rows):
    targets = sum(row["valid_joint_targets"] for row in rows)
    slots = sum(row["joint_target_slots"] for row in rows)
    return {
        "selected_sequences": len(rows),
        "sequences_with_scored_targets": sum(row["valid_joint_targets"] > 0 for row in rows),
        "candidate_windows": sum(row["candidate_windows"] for row in rows),
        "history_eligible_windows": sum(len(row["eligible_starts"]) for row in rows),
        "windows_with_scored_targets": sum(row["windows_with_scored_targets"] for row in rows),
        "valid_joint_targets": targets, "joint_target_slots_in_eligible_windows": slots,
        "valid_target_fraction_in_eligible_windows": targets / slots if slots else None,
        "mpjpe_normalized": {
            name: sum(row["sum_joint_distances"][name] for row in rows) / targets if targets else None
            for name in MODELS
        },
    }


@torch.inference_mode()
def score_sequence(sequence, sid, action, spec, stride, model, device, take_example):
    starts = range(0, len(sequence.points) - spec.history - spec.future + 1, stride)
    windows, eligible = [], []
    for start in starts:
        window = make_window(sequence, start, spec, joint_order="penn")
        if window is not None:
            windows.append(window)
            eligible.append(start)
    stats = {"sequence_id": sid, "action": action, "body_index": int(sequence.body_index),
             "frames": len(sequence.points), "candidate_windows": len(starts),
             "eligible_starts": eligible, "windows_with_scored_targets": 0,
             "valid_joint_targets": 0, "joint_target_slots": len(windows) * spec.future * 12,
             "sum_joint_distances": dict.fromkeys(MODELS, 0.0)}
    if not windows:
        return stats, None
    inputs = torch.from_numpy(np.stack([w.history for w in windows]))
    if device.type == "cuda":
        inputs = inputs.pin_memory()
    inputs = inputs.to(device, non_blocking=True)
    targets = np.stack([w.target for w in windows])
    valid = np.stack([w.target_valid for w in windows])
    has_target = valid.any(axis=(1, 2))
    stats["valid_joint_targets"] = int(valid.sum())
    stats["windows_with_scored_targets"] = int(has_target.sum())
    gru = model(inputs).cpu().numpy()
    for name in MODELS:
        pred = gru if name == "penn_gru" else baseline(inputs, spec.future, name).cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite {name} forecast for {sid}")
        distances = np.linalg.norm(pred - targets, axis=-1)
        stats["sum_joint_distances"][name] = float(distances[valid].sum(dtype=np.float64))
    example = None
    if take_example and has_target.any():
        candidates = (ReplayExample(sid, action, eligible[i], windows[i].history, targets[i], valid[i], gru[i])
                      for i in np.flatnonzero(has_target))
        example = max(candidates, key=ReplayExample.visibility_and_motion)
    return stats, example


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA unavailable; use --allow-cpu for debugging only")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model, spec, penn_split_hash = load_penn_model(args.checkpoint, args.penn_split, device)
    split = load_split(args.split)
    if (split["history"], split["future"]) != (spec.history, spec.future):
        raise ValueError("NTU manifest and Penn model use different forecast horizons")
    selected = select_validation_ids(split["val_ids"], args.actions, args.per_action, args.seed)
    rows, examples = [], {}
    with args.archive.open("rb") as source:
        archive_hash = stream_sha256(source)
        if archive_hash != split["archive_sha256"]:
            raise ValueError("NTU archive contents differ from the archive used for the validation split")
        source.seek(0)
        with ZipFile(source) as archive:
            for action, sid in selected:
                sequence = read_sequence(archive, sid, min_score=args.min_score)
                stats, example = score_sequence(sequence, sid, action, spec, args.stride, model,
                                                device, action in args.actions[:3])
                rows.append(stats)
                if example is not None and (action not in examples or
                                            example.visibility_and_motion() > examples[action].visibility_and_motion()):
                    examples[action] = example
    report = {
        "set": "NTU120 cross-subject validation sample", "sampling_seed": args.seed,
        "actions": args.actions, "requested_sequences_per_action": args.per_action,
        "archive": str(args.archive.resolve()), "archive_sha256": archive_hash, "index_sha256": split["index_sha256"],
        "validation_manifest": str(args.split), "validation_manifest_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "penn_training_manifest_sha256": penn_split_hash, "device": str(device),
        "history_frames": spec.history, "future_frames": spec.future, "stride": args.stride,
        "min_visible_history_joints_per_frame": spec.min_visible,
        "min_archive_score_inclusive": args.min_score, "joint_order": "penn",
        "coco_common12_to_penn_indices": list(COCO_COMMON_TO_PENN), "start_frame_base": 0,
        "error_units": "fraction of maximum visible body span in last history frame",
        "reference": "future 2D joint coordinates from the converted NTU archive",
        "overall": summarize(rows),
        "by_action": {f"A{a:03d}": summarize([r for r in rows if r["action"] == a]) for a in args.actions},
        "sequences": rows, "replay": None,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Publish the metrics last so a decoder or drawing failure cannot commit a partial run.
    with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
        staging = Path(tmp)
        if examples:
            replay = write_replay(list(examples.values()), staging)
            replay["selection"] = ("One illustration per action, up to three actions. Prefer visible reference wrists "
                                   "at the final frame, then frames with both forearms visible, then wrist motion "
                                   "in the history. This ranking does not affect scoring.")
            replay["examples"] = [{"sequence_id": ex.sequence_id, "action": ex.action,
                                    "history_start_zero_based": ex.start} for ex in examples.values()]
            report["replay"] = replay
        (staging / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in ("replay.mp4", "replay.png"):
            if examples:
                (staging / name).replace(args.output_dir / name)
            else:
                (args.output_dir / name).unlink(missing_ok=True)
        (staging / "metrics.json").replace(args.output_dir / "metrics.json")
    print(json.dumps(report["overall"], indent=2))
    print(f"Saved {args.output_dir / 'metrics.json'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=default_archive_path())
    parser.add_argument("--split", type=Path, default=RESULTS / "ntu120/split.json")
    parser.add_argument("--checkpoint", type=Path, default=RESULTS / "forecast_gru_seed42/best.pt")
    parser.add_argument("--penn-split", type=Path, default=RESULTS / "split_seed42.json")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "ntu120/preview")
    parser.add_argument("--actions", nargs="+", type=int, default=[1, 9, 23])
    parser.add_argument("--per-action", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=1.0)
    parser.add_argument("--allow-cpu", action="store_true", help="allow CPU debugging when CUDA is unavailable")
    args = parser.parse_args()
    if args.per_action < 1 or args.stride < 1 or not 0 <= args.min_score <= 1:
        parser.error("per-action and stride must be positive and min-score must be in [0, 1]")
    if len(set(args.actions)) != len(args.actions) or any(not 1 <= a <= 120 for a in args.actions):
        parser.error("actions must be unique NTU120 IDs from 1 to 120")
    run(args)


if __name__ == "__main__":
    main()
