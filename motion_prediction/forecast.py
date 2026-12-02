"""Train or evaluate a GRU future-pose model and simple no-training baselines."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from motion_prediction.forecast_data import PennWindowDataset, WindowSpec, load_split


class PoseGRU(nn.Module):
    def __init__(self, future: int, hidden: int = 128):
        super().__init__()
        self.future = future
        self.gru = nn.GRU(input_size=36, hidden_size=hidden, num_layers=2,
                          batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, future * 24))

    def forward(self, history):
        _, state = self.gru(history.flatten(2))
        return self.head(state[-1]).reshape(-1, self.future, 12, 2)


def baseline(history, future, kind):
    last = history[:, -1, :, :2]
    if kind == "last_pose":
        velocity = torch.zeros_like(last)
    elif kind == "constant_velocity":
        previous = history[:, -2, :, :2]
        both = (history[:, -1, :, 2] > 0) & (history[:, -2, :, 2] > 0)
        velocity = torch.where(both[..., None], last - previous, torch.zeros_like(last))
    else:
        raise ValueError(kind)
    steps = torch.arange(1, future + 1, device=history.device, dtype=history.dtype)[None, :, None, None]
    return last[:, None] + steps * velocity[:, None]


def masked_mse(pred, target, mask):
    return (((pred - target) ** 2).sum(dim=-1) * mask).sum() / mask.sum().clamp_min(1)


class MetricTotals:
    def __init__(self):
        self.joint_error_px = 0.0
        self.joint_error_norm = 0.0
        self.joint_count = 0
        self.hip_error_px = 0.0
        self.hip_count = 0
        self.final_hip_error_px = 0.0
        self.final_hip_count = 0

    def add(self, pred, target, mask, scale):
        with torch.no_grad():
            error = torch.linalg.vector_norm(pred - target, dim=-1)
            self.joint_error_norm += float((error * mask).sum())
            self.joint_error_px += float((error * mask * scale[:, None, None]).sum())
            self.joint_count += int(mask.sum())
            hips_valid = mask[:, :, 6] & mask[:, :, 7]
            hip_error = torch.linalg.vector_norm(pred[:, :, [6, 7]].mean(dim=2) - target[:, :, [6, 7]].mean(dim=2), dim=-1)
            self.hip_error_px += float((hip_error * hips_valid * scale[:, None]).sum())
            self.hip_count += int(hips_valid.sum())
            self.final_hip_error_px += float((hip_error[:, -1] * hips_valid[:, -1] * scale).sum())
            self.final_hip_count += int(hips_valid[:, -1].sum())

    def result(self):
        return {"mpjpe_px": self.joint_error_px / self.joint_count if self.joint_count else None,
                "mpjpe_normalized": self.joint_error_norm / self.joint_count if self.joint_count else None,
                "hip_ade_px": self.hip_error_px / self.hip_count if self.hip_count else None,
                "hip_fde_px": self.final_hip_error_px / self.final_hip_count if self.final_hip_count else None,
                "valid_joint_targets": self.joint_count, "valid_hip_frames": self.hip_count,
                "valid_final_hip_frames": self.final_hip_count}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(args, split, name, shuffle=False):
    spec = WindowSpec(**split["window_spec"])
    dataset = PennWindowDataset(args.data_dir, split[f"{name}_ids"], spec)
    if not dataset:
        raise RuntimeError(f"No eligible {name} windows")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=0,
                        pin_memory=torch.cuda.is_available())
    return loader, spec


def evaluate(model, loader, device, kind=None, label="validation"):
    totals = MetricTotals()
    if model is not None:
        model.eval()
    with torch.no_grad():
        for history, target, mask, scale, _, _, _ in tqdm(loader, desc=label, leave=False):
            history = history.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            scale = scale.to(device, non_blocking=True)
            pred = baseline(history, target.shape[1], kind) if kind else model(history)
            totals.add(pred, target, mask, scale)
    return totals.result()


def train(args, split, device):
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA unavailable; --allow-cpu is for debugging only")
    set_seed(args.seed)
    train_loader, spec = make_loader(args, split, "train", shuffle=True)
    val_loader, _ = make_loader(args, split, "val")
    model = PoseGRU(spec.future, args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = float("inf")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_log = []
    for epoch in tqdm(range(1, args.epochs + 1), desc="epochs"):
        model.train()
        loss_sum = 0.0
        count = 0
        batch_bar = tqdm(train_loader, desc=f"epoch {epoch}", leave=False)
        for sample in batch_bar:
            history, target, mask, _, _, _, _ = sample
            history = history.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                pred = model(history)
                loss = masked_mse(pred, target, mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * int(mask.sum())
            count += int(mask.sum())
            batch_bar.set_postfix(loss=f"{float(loss.detach()):.4f}")
        metrics = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_mse_normalized": loss_sum / max(count, 1), **metrics}
        history_log.append(row)
        (args.output_dir / "history.json").write_text(json.dumps(history_log, indent=2) + "\n", encoding="utf-8")
        if metrics["mpjpe_normalized"] < best:
            best = metrics["mpjpe_normalized"]
            torch.save({"model": model.state_dict(), "future": spec.future, "hidden": args.hidden,
                        "split_path": str(args.split.resolve()), "seed": args.seed,
                        "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
                        "best_val_mpjpe_normalized": best}, args.output_dir / "best.pt")
        tqdm.write(f"epoch {epoch}: train MSE {row['train_mse_normalized']:.5f}, val MPJPE {metrics['mpjpe_px']:.2f}px")
    print(f"Saved best validation checkpoint: {args.output_dir / 'best.pt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("baseline", "train", "evaluate"))
    parser.add_argument("--split", type=Path, default=Path("results/motion_prediction/split_seed42.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/Penn_Action/common12"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/motion_prediction/forecast_gru_seed42"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--set", choices=("val", "test"), default="val")
    parser.add_argument("--baseline", choices=("last_pose", "constant_velocity"), default="last_pose")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.hidden < 1:
        parser.error("batch-size, epochs, and hidden must be positive")
    split = load_split(args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA unavailable; --allow-cpu is for debugging only")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    if args.command == "train":
        train(args, split, device)
        return
    if args.command == "evaluate" and args.checkpoint is None:
        parser.error("evaluate requires --checkpoint")
    if args.set == "test" and args.command == "baseline":
        parser.error("Official test evaluation is reserved for the final trained model")
    loader, spec = make_loader(args, split, args.set)
    model = None
    if args.command == "evaluate":
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["split_sha256"] != hashlib.sha256(args.split.read_bytes()).hexdigest():
            raise ValueError("Checkpoint was trained with a different split manifest")
        if checkpoint["future"] != spec.future:
            raise ValueError("Checkpoint future length does not match split")
        model = PoseGRU(spec.future, checkpoint["hidden"]).to(device)
        model.load_state_dict(checkpoint["model"])
    metrics = evaluate(model, loader, device, args.baseline if args.command == "baseline" else None, args.set)
    record = {"command": args.command, "dataset": args.set, "baseline": args.baseline if args.command == "baseline" else None,
              "checkpoint": str(args.checkpoint) if args.checkpoint else None, "windows": len(loader.dataset), **metrics}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / (f"{args.set}_{args.baseline}.json" if args.command == "baseline" else f"{args.set}_metrics.json")
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
