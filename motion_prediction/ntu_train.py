"""Train the original pose GRU on the NTU cross-subject training partition."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from motion_prediction.forecast import PoseGRU, masked_mse, set_seed
from motion_prediction.forecast_data import WindowSpec, load_split
from motion_prediction.ntu_manifest import default_archive_path, read_archive_index, stream_sha256, subject_groups, write_json
from motion_prediction.ntu_train_data import NTUWindowDataset


RESULTS = Path("results/motion_prediction/ntu120")
MIN_SCORE = 1.0


def load_datasets(args, split, spec):
    groups = subject_groups(split["seed"], split["val_fraction_of_official_train_subjects"])
    with args.archive.open("rb") as stream:
        if stream_sha256(stream) != split["archive_sha256"]:
            raise ValueError("NTU archive checksum differs from the split manifest")
        stream.seek(0)
        with ZipFile(stream) as archive:
            index, index_hash = read_archive_index(archive)
            if index_hash != split["index_sha256"]:
                raise ValueError("NTU index checksum differs from the split manifest")
            subjects = {row["name"]: row["performer"] for row in index["samples"]}
            frame_counts = {row["name"]: row["num_frames"] for row in index["samples"]}
            for name, allowed in groups.items():
                ids = split[f"{name}_ids"]
                if (split[f"{name}_subjects"] != allowed or len(ids) != len(set(ids))
                        or any(subjects.get(sid) not in allowed for sid in ids)):
                    raise ValueError(f"NTU {name} recordings do not match the cross-subject protocol")
            train_spec = replace(spec, stride=args.train_stride)
            train_set = NTUWindowDataset(archive, split["train_ids"], train_spec, min_score=MIN_SCORE,
                                         frame_counts=frame_counts, progress="index train")
            val_set = NTUWindowDataset(archive, split["val_ids"], spec, min_score=MIN_SCORE,
                                       frame_counts=frame_counts, progress="index validation")
    if not train_set or not val_set:
        raise ValueError("Both training and validation must have usable NTU windows")
    return train_set, val_set


def training_epoch(model, loader, optimizer, scaler, device, epoch):
    model.train()
    weighted_loss = torch.zeros((), device=device, dtype=torch.float64)
    targets = torch.zeros((), device=device, dtype=torch.int64)
    with tqdm(loader, desc=f"train epoch {epoch}", leave=False) as batches:
        for step, (history, target, mask) in enumerate(batches):
            history, target, mask = (tensor.to(device, non_blocking=True) for tensor in (history, target, mask))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                prediction = model(history)
            loss = masked_mse(prediction.float(), target, mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            count = mask.sum()
            weighted_loss += loss.detach() * count
            targets += count
            if step % 100 == 0:
                batches.set_postfix(loss=f"{float(loss.detach()):.5f}")
    return float(weighted_loss / targets.clamp_min(1))


@torch.inference_mode()
def validation_metrics(model, loader, device):
    model.eval()
    errors = torch.zeros((), device=device, dtype=torch.float64)
    targets = torch.zeros((), device=device, dtype=torch.int64)
    for history, target, mask in tqdm(loader, desc="validation", leave=False):
        history, target, mask = (tensor.to(device, non_blocking=True) for tensor in (history, target, mask))
        distance = torch.linalg.vector_norm(model(history) - target, dim=-1)
        errors += (distance * mask).sum(dtype=torch.float64)
        targets += mask.sum()
    count = int(targets)
    return {"mpjpe_normalized": float(errors / targets) if count else None, "valid_joint_targets": count}


def train(args, provenance, spec, train_set, val_set, device):
    set_seed(args.seed)
    model = PoseGRU(spec.future, hidden=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loader_options = {"batch_size": args.batch_size, "num_workers": 0, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    val_loader = DataLoader(val_set, shuffle=False, **loader_options)
    best = math.inf
    log = []
    for epoch in tqdm(range(1, args.epochs + 1), desc="epochs"):
        start = time.perf_counter()
        loss = training_epoch(model, train_loader, optimizer, scaler, device, epoch)
        metrics = validation_metrics(model, val_loader, device)
        score = metrics["mpjpe_normalized"]
        if (score is None or not math.isfinite(score) or not math.isfinite(loss)
                or metrics["valid_joint_targets"] != val_set.stats["valid_joint_targets"]):
            raise RuntimeError(f"Invalid training or validation metric at epoch {epoch}")
        log.append({"epoch": epoch, "train_mse_normalized": loss, **metrics,
                    "epoch_seconds": time.perf_counter() - start})
        if score < best:
            best = score
            with TemporaryDirectory(dir=args.output_dir) as tmp:
                checkpoint = Path(tmp) / "best.pt"
                torch.save({**provenance, "model": model.state_dict(), "best_epoch": epoch,
                            "best_val_mpjpe_normalized": best, "valid_joint_targets": metrics["valid_joint_targets"]},
                           checkpoint)
                checkpoint.replace(args.output_dir / checkpoint.name)
        write_json(args.output_dir / "history.json", log)
        tqdm.write(f"Epoch {epoch}: train MSE {loss:.6f}, validation MPJPE {score:.6f}")
    print(f"Saved best validation checkpoint to {args.output_dir / 'best.pt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=default_archive_path())
    parser.add_argument("--split", type=Path, default=RESULTS / "split.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-stride", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true", help="check data and a CPU batch without running the model")
    parser.add_argument("--allow-cpu", action="store_true", help="allow CPU training for debugging")
    args = parser.parse_args()
    if (min(args.batch_size, args.epochs, args.train_stride) < 1 or not 0 <= args.seed < 2**32
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("batch-size, epochs, train-stride and lr must be positive; seed must be a 32-bit unsigned integer")
    if args.output_dir is None:
        args.output_dir = RESULTS / (f"gru_data_check_seed{args.seed}" if args.prepare_only
                                     else f"forecast_gru_seed{args.seed}")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("Choose an empty output directory to preserve earlier results")
    device = torch.device("cpu" if args.prepare_only or not torch.cuda.is_available() else "cuda")
    if not (args.prepare_only or args.allow_cpu) and device.type != "cuda":
        raise RuntimeError("CUDA is required for training; --allow-cpu is for debugging")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    raw_split = args.split.read_bytes()
    split = load_split(args.split)
    if (split.get("dataset") != "ntu_coco17_2d" or split.get("history") != 10 or split.get("future") != 10):
        raise ValueError("An NTU split with 10 history and 10 future frames is required")
    spec = WindowSpec()
    provenance = {"model_name": "gru", "training_dataset": "ntu120", "hidden": 128, "future": spec.future,
                  "window_spec": asdict(spec), "train_stride": args.train_stride, "joint_order": "penn",
                  "min_score": MIN_SCORE, "archive_sha256": split["archive_sha256"],
                  "split_sha256": hashlib.sha256(raw_split).hexdigest(), "seed": args.seed}
    train_set, val_set = load_datasets(args, split, spec)
    coverage = {"protocol": provenance, "train": train_set.stats, "val": val_set.stats}
    if args.prepare_only:
        for name, dataset in (("train", train_set), ("val", val_set)):
            batch = next(iter(DataLoader(dataset, batch_size=args.batch_size, num_workers=0)))
            coverage[name]["first_batch_shapes"] = [list(tensor.shape) for tensor in batch]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.prepare_only:
        # Reserve this directory even when a second run finished indexing at the same time.
        with (args.output_dir / "training_config.json").open("x", encoding="utf-8") as run:
            json.dump({**provenance, "epochs": args.epochs, "batch_size": args.batch_size,
                       "optimizer": "AdamW", "learning_rate": args.lr, "weight_decay": 1e-4,
                       "amp": device.type == "cuda", "device": str(device)}, run, indent=2)
            run.write("\n")
    write_json(args.output_dir / "data_coverage.json", coverage)
    print(f"Train windows: {len(train_set):,}; validation windows: {len(val_set):,}")
    if not args.prepare_only:
        train(args, provenance, spec, train_set, val_set, device)


if __name__ == "__main__":
    main()
