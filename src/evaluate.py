import csv
import json
from pathlib import Path
import time

import torch

from .dataset import WillowDataset, check_disjoint
from .metrics import compute_metrics
from .models import load_checkpoint
from .plots import save_evaluation_artifacts
from .runtime import (environment, file_hash, make_loader, manifest_hashes, seed_everything,
                      select_device, write_json)
from .train import run_epoch


def existing_evaluation(output, checkpoint_hash):
    marker = output / "evaluation_state.json"
    if not marker.exists():
        return None
    state = json.loads(marker.read_text(encoding="utf-8"))
    if state["checkpoint_sha256"] != checkpoint_hash:
        raise RuntimeError("This run already has a test evaluation for a different checkpoint.")
    if state["status"] == "complete":
        return json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    raise RuntimeError(f"Test evaluation is {state['status']}. Inspect {marker}; do not silently rerun test.")


def evaluate(args):
    checkpoint_path = Path(args.checkpoint).resolve()
    output = checkpoint_path.parent / "test"
    checkpoint_hash = file_hash(checkpoint_path)
    existing = existing_evaluation(output, checkpoint_hash)
    if existing is not None:
        print(f"Test already evaluated; reusing {output / 'metrics.json'} (no inference repeated).")
        return
    device = select_device(args.allow_cpu)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    seed_everything(config["seed"], config["deterministic"])
    hashes = manifest_hashes(args.manifest_dir, ("train", "val"))
    if hashes != checkpoint["manifest_hashes"]:
        raise ValueError("Training/validation manifests or class order changed since training")
    common = dict(data_root=args.data_root, manifest_dir=args.manifest_dir,
                  image_size=config["image_size"], crop_scale=config["crop_scale"], view=config["view"])
    test = WillowDataset("test", **common)
    if test.classes != checkpoint["classes"]:
        raise ValueError("Checkpoint and dataset class order differ")
    for split in ("train", "val"):
        check_disjoint(WillowDataset(split, **common), test)
    loader = make_loader(test, args.batch_size, args.workers, device, seed=config["seed"])
    output.mkdir(exist_ok=True)
    state = dict(status="running", checkpoint_sha256=checkpoint_hash,
                 test_manifest_sha256=file_hash(Path(args.manifest_dir)/"test_manifest.jsonl"))
    # Exclusive marker prevents accidental/concurrent repeated testing.
    with (output / "evaluation_state.json").open("x", encoding="utf-8") as stream:
        json.dump(state, stream, indent=2)
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        tick = time.perf_counter()
        result = run_epoch(model, loader, device, config["amp_enabled"] and device.type == "cuda", "Final test")
        if device.type == "cuda":
            torch.cuda.synchronize()
        duration = time.perf_counter()-tick
        metrics = compute_metrics(result["targets"], result["scores"], test.classes, config["threshold"])
        metrics.update(split="test", loss=result["loss"], checkpoint_epoch=checkpoint["epoch"],
            checkpoint_sha256=checkpoint_hash, test_manifest_sha256=state["test_manifest_sha256"],
            performance=dict(pipeline_seconds=duration, samples_per_second=len(test)/duration,
                definition="Includes image loading, transforms, transfers, forward, loss and progress; not isolated model latency",
                batch_size=args.batch_size, workers=args.workers,
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if device.type == "cuda" else None,
                parameters=sum(p.numel() for p in model.parameters()), checkpoint_mib=checkpoint_path.stat().st_size/1024**2),
            environment=environment(device))
        write_json(output / "metrics.json", metrics)
        with (output / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id"] + [f"target_{c}" for c in test.classes] + [f"score_{c}" for c in test.classes])
            for sid, truth, score in zip(result["sample_ids"], result["targets"], result["scores"]):
                writer.writerow([sid, *truth.astype(int).tolist(), *score.tolist()])
        save_evaluation_artifacts(output, metrics, test.classes, test, result["targets"], result["scores"])
        write_json(output / "evaluation_state.json", {**state, "status": "complete"})
    except BaseException as exc:
        write_json(output / "evaluation_state.json", {**state, "status": "failed", "error": str(exc)})
        raise
    print(f"Final test saved: {output / 'metrics.json'} | mAP={metrics['map']:.4f}")
