"""Explain validation-video errors by forecast horizon and detected joint quality."""

import json
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from motion_prediction.analyze_validation import mean_error, oracle_forecast
from motion_prediction.forecast import PoseGRU
from motion_prediction.forecast_data import WindowSpec
from motion_prediction.joints import COCO_COMMON_TO_PENN

ROOT = Path("results/motion_prediction/validation_diagnostics")
IDS = ("1763", "1010", "0065", "0708", "2218", "1158")


def analyze(sid, model, spec, device):
    folder = ROOT / sid
    with np.load(folder / "pose.npz") as p:
        detected = p["common12_keypoints"][:, COCO_COMMON_TO_PENN].astype(np.float32)
        valid = p["common12_valid"][:, COCO_COMMON_TO_PENN].astype(bool)
        scores = p["common12_scores"][:, COCO_COMMON_TO_PENN].astype(np.float32)
    with np.load(Path("dataset/Penn_Action/common12") / f"{sid}.npz") as g:
        truth = g["keypoints"][:len(detected)].astype(np.float32)
        gt_valid = g["valid"][:len(detected)].astype(bool)
    with np.load(folder / "forecast.npz") as f:
        pred = f["forecast_keypoints"].astype(np.float32)
        starts = f["history_start_frames"].astype(int)
        ends = f["history_end_frames"].astype(int)
        future = f["future_frame_indices"].astype(int)
    oracle, usable = oracle_forecast(model, truth, gt_valid, starts, spec, device)
    last = np.broadcast_to(detected[ends][:, None], pred.shape)
    target = truth[future]
    paired = gt_valid[future] & valid[ends][:, None] & usable[:, None, None]
    horizons = []
    for step in range(spec.future):
        mask = paired[:, step]
        horizons.append({"step": step + 1, "n": int(mask.sum()),
                         "gru_px": mean_error(pred[:, step], target[:, step], mask),
                         "last_px": mean_error(last[:, step], target[:, step], mask),
                         "oracle_px": mean_error(oracle[:, step], target[:, step], mask)})
    comparable = valid & gt_valid
    error = np.linalg.norm(detected - truth, axis=-1)
    confidence_groups = {}
    for label, score_mask in (("0.5_to_0.7", (scores >= .5) & (scores < .7)),
                              ("0.7_to_0.9", (scores >= .7) & (scores < .9)),
                              ("0.9_to_1.0", scores >= .9)):
        mask = comparable & score_mask
        confidence_groups[label] = {"count": int(mask.sum()),
                                    "mpjpe_px": float(error[mask].mean()) if mask.any() else None}
    hip_mask = comparable[:, 6] & comparable[:, 7]
    hip_offset = (detected[:, [6, 7]].mean(axis=1) - truth[:, [6, 7]].mean(axis=1))[hip_mask]
    hip_y = hip_offset[:, 1]
    paired_count = int(paired.sum())
    pred_displacement = np.linalg.norm(pred - last, axis=-1)
    gt_last = truth[ends][:, None]
    gt_displacement = np.linalg.norm(target - gt_last, axis=-1)
    motion_mask = paired & gt_valid[ends][:, None]
    return {"video_id": sid, "usable_oracle_windows": int(usable.sum()), "forecast_windows": len(pred),
            "paired_targets": paired_count, "horizons": horizons,
            "confidence_groups": confidence_groups,
            "hip_y_offset_mean_px": float(hip_y.mean()) if len(hip_y) else None,
            "hip_y_offset_std_px": float(hip_y.std()) if len(hip_y) else None,
            "predicted_displacement_from_last_detected_px": float(pred_displacement[paired].mean()) if paired_count else None,
            "actual_displacement_from_last_gt_px": float(gt_displacement[motion_mask].mean()) if motion_mask.any() else None}


def main():
    split_path = Path("results/motion_prediction/split_seed42.json")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    spec = WindowSpec(**split["window_spec"])
    checkpoint = torch.load("results/motion_prediction/forecast_gru_seed42/best.pt", map_location="cpu", weights_only=True)
    if checkpoint["split_sha256"] != hashlib.sha256(split_path.read_bytes()).hexdigest():
        raise ValueError("Checkpoint and validation split do not match")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PoseGRU(spec.future, checkpoint["hidden"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    results = [analyze(sid, model, spec, device) for sid in IDS]
    (ROOT / "failure_modes.json").write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, sid, title in zip(axes, ("1010", "2218"), ("Jump rope", "Tennis serve")):
        result = next(row for row in results if row["video_id"] == sid)
        steps = [row["step"] for row in result["horizons"]]
        for key, label in (("gru_px", "GRU detector input"), ("last_px", "Last detected pose"),
                           ("oracle_px", "GRU manual input")):
            ax.plot(steps, [row[key] for row in result["horizons"]], marker="o", label=label)
        ax.set(title=f"{title} ({sid})", xlabel="Future frame offset", ylabel="MPJPE (pixels)")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(ROOT / "failure_horizon_curves.png", dpi=160)
    plt.close(fig)
    print(ROOT / "failure_modes.json")


if __name__ == "__main__":
    main()
