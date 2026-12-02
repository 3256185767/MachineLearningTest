"""Compare both GRUs and the baselines on identical NTU validation or final-test windows."""

import argparse
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import torch

from motion_prediction.forecast import PoseGRU
from motion_prediction.forecast_data import load_split
from motion_prediction.ntu_manifest import default_archive_path, subject_groups, write_json
from motion_prediction.ntu_preview import MODELS, RESULTS, load_penn_model
from motion_prediction.ntu_validate import collect_validation, validation_breakdown


def load_ntu_model(path, split_sha256, archive_sha256, spec, device):
    data = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    expected = {"training_dataset": "ntu120", "model_name": "gru", "joint_order": "penn",
                "future": spec.future, "window_spec": asdict(spec), "min_score": 1.0,
                "split_sha256": split_sha256, "archive_sha256": archive_sha256}
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"NTU checkpoint does not match the comparison protocol: {key}")
    model = PoseGRU(spec.future, checkpoint["hidden"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint, hashlib.sha256(data).hexdigest()


def compare(args, device, *, partition="val", frozen=None):
    split = load_split(args.split)
    split_hash = hashlib.sha256(args.split.read_bytes()).hexdigest()
    penn_hash = hashlib.sha256(args.penn_checkpoint.read_bytes()).hexdigest()
    penn_model, spec, penn_split_hash = load_penn_model(args.penn_checkpoint, args.penn_split, device)
    if hashlib.sha256(args.penn_checkpoint.read_bytes()).hexdigest() != penn_hash:
        raise ValueError("Penn checkpoint changed while it was being loaded")
    ntu_model, checkpoint, ntu_hash = load_ntu_model(
        args.checkpoint, split_hash, split["archive_sha256"], spec, device
    )
    if ntu_model.gru.hidden_size != penn_model.gru.hidden_size:
        raise ValueError("The Penn and NTU GRUs must use the same hidden size for this comparison")
    if frozen is not None and (split_hash, penn_hash, ntu_hash) != (
        frozen["split_sha256"], frozen["penn_checkpoint_sha256"], frozen["ntu_checkpoint_sha256"]
    ):
        raise ValueError("The inputs changed after the final-test checkpoint verification")
    rows, excluded = collect_validation(args.archive, split, spec, penn_model, device,
                                        extra_models={"ntu_gru": ntu_model}, partition=partition,
                                        batch_sequences=32 if partition == "test" else 1)
    strides = validation_breakdown(rows, split, spec, (*MODELS, "ntu_gru"), partition=partition)
    count = strides[1]["overall"]["valid_joint_targets"]
    if not count:
        raise ValueError(f"No scorable joint targets in NTU {partition}")
    if partition == "val" and count != checkpoint["valid_joint_targets"]:
        raise ValueError(f"Expected {checkpoint['valid_joint_targets']} validation target joints, scored {count}")
    return {
        "set": "NTU120 official cross-subject test" if partition == "test" else "NTU120 cross-subject validation",
        "device": str(device),
        "penn_gru": {"checkpoint": str(args.penn_checkpoint), "checkpoint_sha256": penn_hash,
                     "training_split_sha256": penn_split_hash},
        "ntu_gru": {"checkpoint": str(args.checkpoint), "checkpoint_sha256": ntu_hash,
                    "training_split_sha256": checkpoint["split_sha256"], "training_stride": checkpoint["train_stride"],
                    "best_epoch": checkpoint["best_epoch"], "seed": checkpoint["seed"],
                    "recorded_val_mpjpe_normalized": checkpoint["best_val_mpjpe_normalized"]},
        "ntu_split_sha256": split_hash, "archive_sha256": split["archive_sha256"],
        "window_spec": asdict(spec), "min_score": 1.0, "joint_order": "penn",
        "metric": "Euclidean distance / last historical visible body span, pooled over valid target joints",
        "read_errors": excluded, "strides": strides,
    }


def final_test(args, device):
    split = load_split(args.split)
    groups = subject_groups(split["seed"], split["val_fraction_of_official_train_subjects"])
    if any(sorted(split[f"{group}_subjects"]) != subjects for group, subjects in groups.items()):
        raise ValueError("NTU subject partitions differ from the recorded official protocol")

    validation_path = RESULTS / "ntu120/gru_comparison/comparison.json"
    validation_raw = validation_path.read_bytes()
    validation = json.loads(validation_raw)
    frozen = {
        "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
        "penn_checkpoint_sha256": hashlib.sha256(args.penn_checkpoint.read_bytes()).hexdigest(),
        "ntu_checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "validation_report_sha256": hashlib.sha256(validation_raw).hexdigest(),
    }
    if (validation["set"] != "NTU120 cross-subject validation"
            or validation["ntu_split_sha256"] != frozen["split_sha256"]
            or validation["archive_sha256"] != split["archive_sha256"]
            or validation["penn_gru"]["checkpoint_sha256"] != frozen["penn_checkpoint_sha256"]
            or validation["ntu_gru"]["checkpoint_sha256"] != frozen["ntu_checkpoint_sha256"]):
        raise ValueError("Final-test inputs must match the completed validation comparison")

    output = RESULTS / "ntu120/official_test"
    result = output / "comparison.json"
    if result.exists():
        saved = json.loads(result.read_bytes())
        if saved.get("frozen") != frozen:
            raise ValueError("The official test already has results for a different experiment")
        print(f"Reusing the frozen final test: {result}")
        return saved

    if not args.archive.is_file():
        raise FileNotFoundError(f"NTU archive missing: {args.archive}")
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "evaluation_state.json"
    # The exclusive marker prevents a second process starting the same final test.
    with marker.open("x", encoding="utf-8") as handle:
        json.dump({"status": "running", **frozen}, handle, indent=2)
    try:
        report = compare(args, device, partition="test", frozen=frozen)
        report["subjects"] = groups["test"]
        report["frozen"] = frozen
        write_json(result, report)
    except BaseException as exc:
        write_json(marker, {"status": "failed", "error": str(exc), **frozen})
        raise
    write_json(marker, {"status": "complete", **frozen})
    print(f"Saved the frozen final test to {result}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=default_archive_path())
    parser.add_argument("--split", type=Path, default=RESULTS / "ntu120/split.json")
    parser.add_argument("--checkpoint", type=Path, default=RESULTS / "ntu120/forecast_gru_seed42/best.pt")
    parser.add_argument("--penn-checkpoint", type=Path, default=RESULTS / "forecast_gru_seed42/best.pt")
    parser.add_argument("--penn-split", type=Path, default=RESULTS / "split_seed42.json")
    parser.add_argument("--set", choices=("val", "test"), default="val")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"NTU checkpoint is missing: {args.checkpoint}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the full comparison")
    device = torch.device("cuda")
    if args.set == "test":
        if args.output_dir is not None:
            parser.error("The final test uses its dedicated output directory")
        report = final_test(args, device)
    else:
        report = compare(args, device)
        output = args.output_dir if args.output_dir is not None else RESULTS / "ntu120/gru_comparison"
        output.mkdir(parents=True, exist_ok=True)
        path = output / "comparison.json"
        write_json(path, report)
        print(f"Saved comparison to {path}")
    strides = report["strides"]
    stride_one = strides[1] if 1 in strides else strides["1"]
    print(json.dumps(stride_one["overall"]["mpjpe_normalized"], indent=2))


if __name__ == "__main__":
    main()
