"""Safely extract and audit the official Penn Action archive."""

import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

PENN_NAMES = ("head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
              "right_knee", "left_ankle", "right_ankle")


def safe_extract(archive, output):
    output = output.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            target = (output / member.name).resolve()
            if not target.is_relative_to(output) or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsafe archive member: {member.name}")
        print(f"Extracting {len(members)} safe archive entries", flush=True)
        for i, member in enumerate(members, 1):
            tar.extract(member, output)
            if i % 10000 == 0:
                print(f"Extracted {i}/{len(members)} entries", flush=True)


def scalar(value):
    return int(np.asarray(value).reshape(-1)[0])


def audit(root):
    label_dirs = [p for p in root.rglob("labels") if p.is_dir() and any(p.glob("*.mat"))]
    if len(label_dirs) != 1:
        raise RuntimeError(f"Expected one labels directory, found {label_dirs}")
    labels = label_dirs[0]
    frames = labels.parent / "frames"
    if not frames.is_dir():
        raise RuntimeError(f"Missing frames directory beside {labels}")
    anomalies = []
    examples = []
    split = Counter()
    actions = Counter()
    frames_total = 0
    visible_total = 0
    n = 0
    mapped_dir = root / "common12"
    mapped_dir.mkdir(exist_ok=True)
    for mat_path in sorted(labels.glob("*.mat")):
        n += 1
        sid = mat_path.stem
        try:
            data = loadmat(mat_path)
            x, y, visibility = (np.asarray(data[key]) for key in ("x", "y", "visibility"))
            count = scalar(data["nframes"])
            train = scalar(data["train"])
            bbox = np.asarray(data["bbox"])
            # The downloaded official files use 1 for train and -1 for test.
            if train not in (-1, 1):
                anomalies.append({"id": sid, "issue": f"invalid train flag {train}"})
            if train in (-1, 1):
                split["train" if train == 1 else "test"] += 1
            action = str(np.asarray(data.get("action", "unknown")).squeeze())
            actions[action] += 1
            for name, array in (("x", x), ("y", y), ("visibility", visibility)):
                if array.shape != (count, 13):
                    anomalies.append({"id": sid, "issue": f"{name} shape {array.shape} versus ({count},13)"})
            if bbox.shape != (count, 4):
                anomalies.append({"id": sid, "issue": f"bbox shape {bbox.shape} versus ({count},4)"})
            if not np.isin(visibility, (0, 1)).all():
                anomalies.append({"id": sid, "issue": "visibility outside 0/1"})
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                anomalies.append({"id": sid, "issue": "nonfinite coordinates"})
            frame_files = sorted((frames / sid).glob("*.jpg"))
            if len(frame_files) != count:
                anomalies.append({"id": sid, "issue": f"{len(frame_files)} jpg files versus {count} labels"})
            if [p.stem for p in frame_files] != [f"{i:06d}" for i in range(1, count + 1)]:
                anomalies.append({"id": sid, "issue": "frame filenames are not consecutive 000001..n"})
            dimensions = np.asarray(data.get("dimensions", [])).reshape(-1)
            if dimensions.size == 3:
                if int(dimensions[2]) != count:
                    anomalies.append({"id": sid, "issue": f"dimensions frame count {dimensions[2]} versus {count}"})
                if frame_files:
                    with Image.open(frame_files[0]) as image:
                        if image.size != (int(dimensions[1]), int(dimensions[0])):
                            anomalies.append({"id": sid, "issue": f"first image size {image.size} versus dimensions {dimensions[:2].tolist()}"})
            else:
                anomalies.append({"id": sid, "issue": f"unexpected dimensions shape {dimensions.shape}"})
            frames_total += count
            visible_total += int(np.count_nonzero(visibility))
            if x.shape == y.shape == visibility.shape == (count, 13):
                np.savez_compressed(mapped_dir / f"{sid}.npz",
                                    keypoints=np.stack((x[:, 1:13], y[:, 1:13]), axis=-1).astype(np.float32),
                                    valid=visibility[:, 1:13].astype(bool),
                                    frame_indices=np.arange(count, dtype=np.int32),
                                    official_train=np.array(train == 1))
            if len(examples) < 3:
                examples.append({"id": sid, "nframes": count, "train": train,
                                 "x_shape": list(x.shape), "bbox_shape": list(bbox.shape),
                                 "visible_joints": int(np.count_nonzero(visibility))})
        except Exception as exc:
            anomalies.append({"id": sid, "issue": f"load error: {exc}"})
    frame_dirs = {p.name for p in frames.iterdir() if p.is_dir()}
    label_ids = {p.stem for p in labels.glob("*.mat")}
    for sid in sorted(frame_dirs - label_ids):
        anomalies.append({"id": sid, "issue": "frames without label"})
    for sid in sorted(label_ids - frame_dirs):
        anomalies.append({"id": sid, "issue": "label without frames"})
    return {"dataset_root": str(labels.parent), "sequences": n, "frames_labeled": frames_total,
            "visible_joint_annotations": visible_total, "split_counts": dict(split),
            "actions": dict(actions), "penn_joint_order": PENN_NAMES,
            "examples": examples, "mapped_common12_dir": str(mapped_dir),
            "mapped_common12_joint_order": PENN_NAMES[1:],
            "anomaly_count": len(anomalies), "anomalies": anomalies,
            "split_policy": "Keep official train/test flags. Future validation must split official training sequences by video ID with fixed seed before windowing."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset/Penn_Action"))
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    if args.extract:
        safe_extract(args.dataset_dir / "Penn_Action.tar.gz", args.dataset_dir)
    result = audit(args.dataset_dir)
    output = args.dataset_dir / "audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}: {result['sequences']} sequences, {result['anomaly_count']} anomalies", flush=True)


if __name__ == "__main__":
    main()
