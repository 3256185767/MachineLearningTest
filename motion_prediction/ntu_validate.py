"""Score the frozen Penn checkpoint on every sequence in the NTU validation manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from matplotlib.figure import Figure
from tqdm import tqdm

from motion_prediction.forecast import baseline
from motion_prediction.forecast_data import load_split
from motion_prediction.ntu_adapter import make_window, read_sequence
from motion_prediction.ntu_manifest import default_archive_path, read_archive_index, stream_sha256
from motion_prediction.ntu_preview import MODELS, RESULTS, load_penn_model


def eligible_windows(sequence, spec):
    starts, windows = [], []
    for start in range(len(sequence.points) - spec.history - spec.future + 1):
        window = make_window(sequence, start, spec, joint_order="penn")
        if window is not None:
            starts.append(start)
            windows.append(window)
    return np.asarray(starts), windows


def score_windows(windows, spec, model, device, extra_models):
    inputs = torch.from_numpy(np.stack([w.history for w in windows]))
    if device.type == "cuda":
        inputs = inputs.pin_memory()
    inputs = inputs.to(device, non_blocking=True)
    target = np.stack([w.target for w in windows])
    valid = np.stack([w.target_valid for w in windows])
    distances = []
    learned = {"penn_gru": model, **(extra_models or {})}
    for name in (*MODELS, *(extra_models or {})):
        pred = learned[name](inputs) if name in learned else baseline(inputs, spec.future, name)
        xy = pred.cpu().numpy()
        if not np.isfinite(xy).all():
            raise ValueError(f"Non-finite {name} prediction")
        distances.append(np.where(valid, np.linalg.norm(xy - target, axis=-1), 0))
    return valid, np.stack(distances)


def summarize_windows(starts, valid, errors):
    results = {}
    for stride in (1, 20):
        kept = starts % stride == 0
        mask = valid[kept]
        results[stride] = {
            "eligible_windows": int(kept.sum()), "scored_windows": int(mask.any(axis=(1, 2)).sum()),
            "targets_per_horizon": mask.sum(axis=(0, 2)),
            "error_sums": errors[:, kept].sum(axis=(1, 3), dtype=np.float64),
        }
    return results


def sequence_scores(sequence, spec, model, device, *, extra_models=None):
    starts, windows = eligible_windows(sequence, spec)
    if not windows:
        return {}
    valid, errors = score_windows(windows, spec, model, device, extra_models)
    return summarize_windows(starts, valid, errors)


def mean_error(totals, count, model_names=MODELS):
    return {name: float(total / count) if count else None for name, total in zip(model_names, totals)}


def plot_horizon(steps, path, *, title="NTU validation | All eligible sliding windows"):
    figure = Figure(figsize=(8, 4.6), layout="constrained")
    ax = figure.subplots()
    offsets = [s["offset"] for s in steps]
    styles = (("ntu_gru", "NTU GRU", "#1765a1"), ("penn_gru", "Penn GRU", "#93451e"),
              ("last_pose", "Last pose", "#075b68"), ("constant_velocity", "Constant velocity", "#474085"))
    for key, label, color in styles:
        if key not in steps[0]["mpjpe_normalized"]:
            continue
        values = [s["mpjpe_normalized"][key] for s in steps]
        ax.plot(offsets, [v * 100 if v is not None else np.nan for v in values],
                marker="o", markersize=4, label=label, color=color)
    ax.set(title=title, xlabel="Frames ahead",
           ylabel="Mean joint error (% of visible body span)", xticks=offsets, ylim=(0, None))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    figure.savefig(path, dpi=150)


def aggregate(rows, stride, spec, model_names=MODELS):
    counts = np.zeros(spec.future, dtype=np.int64)
    sums = np.zeros((len(model_names), spec.future), dtype=np.float64)
    candidates = eligible = scored = contributing = 0
    for row in rows:
        candidates += len(range(0, row["frames"] - spec.history - spec.future + 1, stride))
        stats = row["scores"].get(stride)
        if stats is None:
            continue
        counts += stats["targets_per_horizon"]
        sums += stats["error_sums"]
        eligible += stats["eligible_windows"]
        scored += stats["scored_windows"]
        contributing += int(stats["scored_windows"] > 0)
    return {"listed_sequences": len(rows), "scored_sequences": contributing, "candidate_windows": candidates,
            "eligible_windows": eligible, "scored_windows": scored, "valid_joint_targets": int(counts.sum()),
            "mpjpe_normalized": mean_error(sums.sum(axis=1), counts.sum(), model_names),
            "by_horizon": [{"offset": i + 1, "valid_joint_targets": int(n),
                            "mpjpe_normalized": mean_error(sums[:, i], n, model_names)} for i, n in enumerate(counts)]}


@torch.inference_mode()
def collect_validation(archive_path, split, spec, model, device, *, extra_models=None, partition="val",
                       batch_sequences=1):
    ids = split[f"{partition}_ids"]
    if len(set(ids)) != len(ids) or (split["history"], split["future"]) != (spec.history, spec.future):
        raise ValueError(f"Invalid NTU {partition} IDs or incompatible horizon")
    rows, excluded = [], {}
    with archive_path.open("rb") as raw:
        if stream_sha256(raw) != split["archive_sha256"]:
            raise ValueError("NTU archive checksum mismatch")
        raw.seek(0)
        with ZipFile(raw) as archive:
            index, index_hash = read_archive_index(archive)
            if index_hash != split["index_sha256"]:
                raise ValueError("NTU index checksum mismatch")
            metadata = {r["name"]: r for r in index["samples"]}
            subjects = set(split[f"{partition}_subjects"])
            with tqdm(total=len(ids), desc=f"NTU {partition}", mininterval=10) as progress:
                for first in range(0, len(ids), batch_sequences):
                    members = ids[first:first + batch_sequences]
                    pending, all_windows = [], []
                    for sid in members:
                        meta = metadata[sid]
                        if meta["performer"] not in subjects:
                            raise ValueError(f"Unexpected subject in NTU {partition}: {sid}")
                        row = {"id": sid, "action": meta["action"], "subject": meta["performer"],
                               "frames": meta["num_frames"], "scores": {}}
                        rows.append(row)
                        try:
                            sequence = read_sequence(archive, sid, min_score=1.0)
                        except ValueError as exc:
                            excluded[sid] = str(exc)
                            continue
                        if len(sequence.points) != meta["num_frames"]:
                            raise ValueError(f"Index frame count mismatch: {sid}")
                        starts, windows = eligible_windows(sequence, spec)
                        if windows:
                            begin = len(all_windows)
                            all_windows.extend(windows)
                            pending.append((row, starts, slice(begin, len(all_windows))))
                    if all_windows:
                        valid, errors = score_windows(all_windows, spec, model, device, extra_models)
                        for row, starts, span in pending:
                            row["scores"] = summarize_windows(starts, valid[span], errors[:, span])
                    progress.update(len(members))
    return rows, excluded


def validation_breakdown(rows, split, spec, model_names=MODELS, *, partition="val"):
    actions = sorted({r["action"] for r in rows})
    return {
        stride: {
            "overall": aggregate(rows, stride, spec, model_names),
            "by_action": {a: aggregate([r for r in rows if r["action"] == a], stride, spec, model_names)
                          for a in actions},
            "by_subject": {s: aggregate([r for r in rows if r["subject"] == s], stride, spec, model_names)
                           for s in sorted(split[f"{partition}_subjects"])},
            "unscored_ids": [r["id"] for r in rows if not r["scores"].get(stride, {}).get("scored_windows", 0)],
        }
        for stride in (20, 1)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=default_archive_path())
    parser.add_argument("--split", type=Path, default=RESULTS / "ntu120/split.json")
    parser.add_argument("--checkpoint", type=Path, default=RESULTS / "forecast_gru_seed42/best.pt")
    parser.add_argument("--penn-split", type=Path, default=RESULTS / "split_seed42.json")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "ntu120/penn_gru_all_validation")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full validation")
    device = torch.device("cuda")
    model, spec, training_hash = load_penn_model(args.checkpoint, args.penn_split, device)
    split = load_split(args.split)
    rows, excluded = collect_validation(args.archive, split, spec, model, device)
    report = {"set": "NTU120 cross-subject validation", "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "penn_split_sha256": training_hash, "ntu_split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
              "archive_sha256": split["archive_sha256"], "history": spec.history, "future": spec.future,
              "min_visible_history_joints": spec.min_visible, "min_score": 1.0, "joint_order": "penn",
              "metric": "Euclidean distance / last historical visible body span, pooled over valid target joints",
              "read_errors": excluded, "strides": validation_breakdown(rows, split, spec)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as tmp:
        path = Path(tmp) / "metrics.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        chart = Path(tmp) / "horizon_errors.png"
        plot_horizon(report["strides"][1]["overall"]["by_horizon"], chart)
        chart.replace(args.output_dir / chart.name)
        path.replace(args.output_dir / path.name)
    for stride, result in report["strides"].items():
        print("stride", stride, result["overall"]["mpjpe_normalized"])


if __name__ == "__main__":
    main()
