"""Compare detection, oracle-input GRU, and noisy-input GRU on validation clips."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import loadmat

from motion_prediction.forecast import PoseGRU
from motion_prediction.forecast_data import WindowSpec, _anchor_scale
from motion_prediction.joints import COMMON_JOINTS, COCO_COMMON_TO_PENN
from motion_prediction.predict_video import draw_skeleton


def mean_error(pred, truth, mask):
    distances = np.linalg.norm(pred - truth, axis=-1)
    return float(distances[mask].mean()) if mask.any() else None


def oracle_forecast(model, gt_points, gt_valid, starts, spec, device):
    outputs = []
    usable = []
    for start in starts:
        end = int(start) + spec.history
        anchor_scale = _anchor_scale(gt_points, gt_valid, end - 1)
        if anchor_scale is None:
            outputs.append(np.full((spec.future, 12, 2), np.nan, np.float32))
            usable.append(False)
            continue
        anchor, scale = anchor_scale
        history = gt_points[start:end].copy()
        valid = gt_valid[start:end]
        normalized = (history - anchor) / scale
        normalized[~valid] = 0.0
        features = np.concatenate((normalized, valid[:, :, None].astype(np.float32)), axis=2)
        with torch.no_grad():
            result = model(torch.from_numpy(features[None]).to(device))[0].cpu().numpy()
        outputs.append(result * scale + anchor)
        usable.append(True)
    return np.stack(outputs), np.array(usable, bool)


def analyze_one(sid, folder, gt_dir, model, spec, device):
    pose_file = folder / "pose.npz"
    if not pose_file.exists():
        return {"id": sid, "status": "pose_export_missing"}
    with np.load(pose_file) as pose:
        raw_detected = pose["common12_keypoints"].astype(np.float32)
        raw_valid = pose["common12_valid"].astype(bool)
        detected = raw_detected[:, COCO_COMMON_TO_PENN]
        detected_valid = raw_valid[:, COCO_COMMON_TO_PENN]
        track_ids = pose["track_ids"].astype(int)
    with np.load(gt_dir / f"{sid}.npz") as gt:
        truth = gt["keypoints"][:len(detected)].astype(np.float32)
        truth_valid = gt["valid"][:len(detected)].astype(bool)
    common = detected_valid & truth_valid
    distances = np.linalg.norm(detected - truth, axis=-1)
    detector_error = mean_error(detected, truth, common)
    raw_error = mean_error(raw_detected, truth, raw_valid & truth_valid)
    label_path = gt_dir.parent / "Penn_Action" / "labels" / f"{sid}.mat"
    action = str(loadmat(label_path)["action"].squeeze())
    per_joint = {name: {"mpjpe_px": mean_error(detected[:, j], truth[:, j], common[:, j]),
                        "count": int(common[:, j].sum())}
                 for j, name in enumerate(COMMON_JOINTS)}
    hip_mask = common[:, 6] & common[:, 7]
    hip_offset = (detected[:, [6, 7]].mean(axis=1) - truth[:, [6, 7]].mean(axis=1))[hip_mask]
    hip_bias = hip_offset.mean(axis=0).tolist() if len(hip_offset) else None
    result = {"id": sid, "action": action, "status": "pose_only", "frames": len(detected),
              "observed_frames": int((track_ids >= 0).sum()),
              "track_ids": sorted(set(track_ids.tolist()) - {-1}),
              "mean_valid_joints_per_frame": float(detected_valid.sum(axis=1).mean()),
              "detector_mpjpe_px": detector_error, "detector_valid_joint_pairs": int(common.sum()),
              "unaligned_detector_mpjpe_px": raw_error,
              "unaligned_detector_valid_joint_pairs": int((raw_valid & truth_valid).sum()),
              "detector_hip_bias_xy_px": hip_bias, "per_joint": per_joint}
    frame_error = np.divide(np.where(common, distances, 0.0).sum(axis=1), common.sum(axis=1),
                            out=np.zeros(len(detected), np.float32), where=common.sum(axis=1) > 0)
    worst = int(np.argmax(frame_error))
    result["worst_detector_frame"] = worst
    result["worst_detector_frame_mpjpe_px"] = float(frame_error[worst])
    cap = cv2.VideoCapture(str(folder / "rgb.mp4"))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_FRAMES, worst)
        ok, frame = cap.read()
        if ok:
            draw_skeleton(frame, truth[worst], truth_valid[worst], (0, 220, 0))
            draw_skeleton(frame, detected[worst], detected_valid[worst], (255, 255, 0))
            cv2.putText(frame, f"GT green / detector cyan  frame {worst}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imencode(".jpg", frame)[1].tofile(str(folder / "worst_detection.jpg"))
    cap.release()
    forecast_file = folder / "forecast.npz"
    if not forecast_file.exists():
        return result
    with np.load(forecast_file) as saved:
        pred = saved["forecast_keypoints"].astype(np.float32)
        starts = saved["history_start_frames"].astype(int)
        ends = saved["history_end_frames"].astype(int)
        future = saved["future_frame_indices"].astype(int)
    target = truth[future]
    target_valid = truth_valid[future]
    last = detected[ends][:, None, :, :]
    paired = target_valid & detected_valid[ends][:, None, :]
    oracle, usable = oracle_forecast(model, truth, truth_valid, starts, spec, device)
    paired &= usable[:, None, None]
    result.update({"status": "complete", "forecast_windows": len(pred),
                   "gru_all_mpjpe_px": mean_error(pred, target, target_valid),
                   "forecast_valid_joint_targets": int(target_valid.sum()),
                   "paired_joint_targets": int(paired.sum()),
                   "noisy_gru_paired_mpjpe_px": mean_error(pred, target, paired),
                   "last_detected_pose_paired_mpjpe_px": mean_error(np.broadcast_to(last, pred.shape), target, paired),
                   "oracle_gt_input_paired_mpjpe_px": mean_error(oracle, target, paired),
                   "oracle_usable_windows": int(usable.sum())})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/motion_prediction/validation_diagnostics"))
    parser.add_argument("--ids", nargs="+", default=["1763", "1010", "0065", "0708", "2218", "1158"])
    parser.add_argument("--checkpoint", type=Path, default=Path("results/motion_prediction/forecast_gru_seed42/best.pt"))
    parser.add_argument("--gt-dir", type=Path, default=Path("dataset/Penn_Action/common12"))
    args = parser.parse_args()
    split_path = Path("results/motion_prediction/split_seed42.json")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if any(sid not in split["val_ids"] for sid in args.ids):
        raise ValueError("Diagnosis is restricted to fixed validation IDs")
    spec = WindowSpec(**split["window_spec"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["split_sha256"] != hashlib.sha256(split_path.read_bytes()).hexdigest():
        raise ValueError("Checkpoint and validation split do not match")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PoseGRU(spec.future, checkpoint["hidden"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    results = []
    for sid in args.ids:
        folder = args.output_dir / sid
        results.append(analyze_one(sid, folder, args.gt_dir, model, spec, device))
        print(sid, results[-1]["status"], flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "summary.json"
    output.write_text(json.dumps({"selection": "Purposively selected validation clips across six actions; not a representative sample.",
                                  "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    complete = [r for r in results if r["status"] == "complete"]
    if complete:
        labels = [r["id"] for r in complete]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
        axes[0].bar(x - .2, [r["unaligned_detector_mpjpe_px"] for r in complete], width=.4, label="Raw COCO order")
        axes[0].bar(x + .2, [r["detector_mpjpe_px"] for r in complete], width=.4, label="Penn-aligned order")
        axes[0].set(title="Detector vs manual annotation", ylabel="MPJPE (pixels)")
        axes[0].legend(fontsize=8)
        axes[1].plot(x, [r["last_detected_pose_paired_mpjpe_px"] for r in complete], marker="o", label="Last detected pose")
        axes[1].plot(x, [r["noisy_gru_paired_mpjpe_px"] for r in complete], marker="o", label="GRU with detector input")
        axes[1].plot(x, [r["oracle_gt_input_paired_mpjpe_px"] for r in complete], marker="o", label="GRU with manual input")
        axes[1].set(title="Same future joints and windows", ylabel="MPJPE (pixels)")
        axes[1].legend(fontsize=8)
        for ax in axes:
            ax.set(xticks=x, xticklabels=labels, xlabel="Validation video ID")
            ax.grid(axis="y", alpha=.25)
        fig.savefig(args.output_dir / "errors_by_video.png", dpi=160)
        plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
