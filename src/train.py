import csv
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from .dataset import WillowDataset, check_disjoint
from .metrics import compute_metrics
from .models import build_model
from .plots import plot_history
from .runtime import environment, make_loader, manifest_hashes, seed_everything, select_device, write_json


def run_epoch(model, loader, device, amp, description, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss, total, hits = 0., 0, 0
    targets, scores, ids = [], [], []
    progress = tqdm(loader, desc=description, leave=False)
    for images, truth, sample_ids in progress:
        images, truth = images.to(device, non_blocking=True), truth.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = loss_fn(logits, truth)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss; stop and inspect inputs/learning rate")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        # Keep float32 scores for stable metric computation, including under AMP.
        probabilities = logits.detach().float().sigmoid()
        batch = len(images)
        total += batch
        total_loss += loss.item() * batch
        hits += int(truth.gather(1, probabilities.argmax(dim=1, keepdim=True)).sum().item())
        targets.append(truth.detach().cpu().numpy())
        scores.append(probabilities.cpu().numpy())
        ids.extend(sample_ids)
        progress.set_postfix(loss=f"{total_loss/total:.4f}", top1_hit=f"{hits/total:.3f}")
    return dict(loss=total_loss/total, top1_hit=hits/total, targets=np.concatenate(targets),
                scores=np.concatenate(scores), sample_ids=ids)


def save_checkpoint(path, model, epoch, config, classes, val_metrics, hashes):
    temp = path.with_name(path.name + ".tmp")
    torch.save(dict(format_version=1, epoch=epoch, model_state=model.state_dict(), config=config,
                    classes=classes, val_metrics=val_metrics, manifest_hashes=hashes), temp)
    temp.replace(path)


def train(args):
    device = select_device(args.allow_cpu)
    seed_everything(args.seed, args.deterministic)
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}. Use a new --output-dir; no results overwritten.")
    common = dict(data_root=args.data_root, manifest_dir=args.manifest_dir, image_size=args.image_size,
                  crop_scale=args.crop_scale, view=args.view)
    training = WillowDataset("train", augment=not args.no_augment, **common)
    validation = WillowDataset("val", **common)
    check_disjoint(training, validation)
    # Training deliberately never loads test images, targets, or the test manifest.
    hashes = manifest_hashes(args.manifest_dir, ("train", "val"))
    train_loader = make_loader(training, args.batch_size, args.workers, device, True, args.seed)
    val_loader = make_loader(validation, args.batch_size, args.workers, device, False, args.seed)
    model = build_model(args.model, len(training.classes), pretrained=args.weights == "imagenet").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(amp_enabled=amp, device=str(device), selection_metric="val_map_noninterpolated",
                  loss="BCEWithLogitsLoss", optimizer="AdamW", scheduler="CosineAnnealingLR",
                  preprocessing="RGB -> person context crop or image -> square pad -> resize -> ImageNet normalize")
    write_json(output / "config.json", config)
    write_json(output / "environment.json", environment(device))
    write_json(output / "manifest_hashes.json", hashes)
    history, best, best_epoch = [], -math.inf, None
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        progress = tqdm(range(1, args.epochs + 1), desc="Epochs")
        for epoch in progress:
            tick = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            tr = run_epoch(model, train_loader, device, amp, f"Train {epoch}", optimizer, scaler)
            val = run_epoch(model, val_loader, device, amp, f"Val {epoch}")
            metrics = compute_metrics(val["targets"], val["scores"], training.classes, args.threshold)
            if metrics["map"] is None:
                raise ValueError("Validation has no positive labels")
            if device.type == "cuda":
                torch.cuda.synchronize()
            row = dict(epoch=epoch, lr=lr, train_loss=tr["loss"], val_loss=val["loss"],
                       train_top1_hit=tr["top1_hit"], val_top1_hit=val["top1_hit"],
                       val_map=metrics["map"], val_map_voc11=metrics["map_voc11"],
                       val_macro_f1=metrics["macro_f1"], epoch_seconds=time.perf_counter()-tick)
            history.append(row)
            if metrics["map"] > best:
                best, best_epoch = metrics["map"], epoch
                metrics.update(loss=val["loss"], split="val", epoch=epoch)
                save_checkpoint(output / "best.pt", model, epoch, config, training.classes, metrics, hashes)
                write_json(output / "metrics.json", metrics)
            write_json(output / "history.json", history)
            with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            scheduler.step()
            progress.set_postfix(val_map=f"{metrics['map']:.4f}", best=f"{best:.4f}")
        plot_history(history, output)
        write_json(output / "training_status.json", dict(status="complete", best_epoch=best_epoch,
            best_val_map=best, epochs_completed=len(history), wall_seconds=time.perf_counter()-started,
            peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if device.type == "cuda" else None,
            test_evaluated=False))
    except BaseException as exc:
        write_json(output / "training_status.json", dict(status="interrupted_or_failed", error=str(exc),
            epochs_completed=len(history), best_epoch=best_epoch, test_evaluated=False))
        raise
    print(f"Saved validation-best checkpoint: {output / 'best.pt'}\nTest has not been evaluated.")
