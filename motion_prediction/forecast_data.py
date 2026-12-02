"""Leakage-safe Penn Action video windows for 12-joint future-pose prediction."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from motion_prediction.joints import COMMON_JOINTS


@dataclass(frozen=True)
class WindowSpec:
    history: int = 10
    future: int = 10
    stride: int = 1
    min_visible: int = 6

    def validate(self):
        if self.history < 2 or self.future < 1 or self.stride < 1:
            raise ValueError("history>=2, future>=1, stride>=1 are required")
        if not 1 <= self.min_visible <= 12:
            raise ValueError("min_visible must be in [1,12]")


def make_split(data_dir: Path, seed: int = 42, val_fraction: float = 0.1):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    train_ids, test_ids = [], []
    for path in sorted(data_dir.glob("*.npz")):
        with np.load(path) as data:
            (train_ids if bool(data["official_train"]) else test_ids).append(path.stem)
    if not train_ids or not test_ids:
        raise RuntimeError("Missing official train or test videos")
    rng = np.random.default_rng(seed)
    rng.shuffle(train_ids)
    val_count = max(1, round(len(train_ids) * val_fraction))
    val_ids = sorted(train_ids[:val_count])
    train_ids = sorted(train_ids[val_count:])
    return {"seed": seed, "validation_fraction_of_official_train": val_fraction,
            "train_ids": train_ids, "val_ids": val_ids, "test_ids": sorted(test_ids),
            "joint_order": COMMON_JOINTS,
            "policy": "Split official training videos by video ID before windowing; keep official test videos untouched."}


def save_split(split, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_split(path: Path):
    split = json.loads(path.read_text(encoding="utf-8"))
    sets = [set(split[f"{name}_ids"]) for name in ("train", "val", "test")]
    if not all(sets) or any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Split is empty or video IDs overlap")
    return split


def _anchor_scale(points, valid, last):
    # Body origin and scale use historical information only.
    if not (valid[last, 6] and valid[last, 7]):
        return None
    anchor = points[last, [6, 7]].mean(axis=0)
    visible = points[last, valid[last]]
    if len(visible) < 2:
        return None
    extent = np.ptp(visible, axis=0)
    scale = float(np.max(extent))
    if not np.isfinite(scale) or scale < 4.0:
        return None
    return anchor.astype(np.float32), np.float32(scale)


def valid_starts(points, valid, spec: WindowSpec):
    spec.validate()
    total = spec.history + spec.future
    if points.ndim != 3 or points.shape[1:] != (12, 2) or valid.shape != points.shape[:2]:
        raise ValueError("Expected keypoints [T,12,2] and valid [T,12]")
    if len(points) < total:
        return []
    enough = valid.sum(axis=1) >= spec.min_visible
    starts = []
    for start in range(0, len(points) - total + 1, spec.stride):
        stop = start + total
        last = start + spec.history - 1
        if not enough[start:stop].all():
            continue
        if _anchor_scale(points, valid, last) is None:
            continue
        starts.append(start)
    return starts


class PennWindowDataset(Dataset):
    def __init__(self, data_dir: Path, ids: list[str], spec: WindowSpec):
        self.spec = spec
        self.records = {}
        self.index = []
        for sid in ids:
            with np.load(data_dir / f"{sid}.npz") as data:
                points = data["keypoints"].astype(np.float32)
                valid = data["valid"].astype(bool)
            if not np.isfinite(points[valid]).all():
                raise ValueError(f"Nonfinite visible joint in video {sid}")
            starts = valid_starts(points, valid, spec)
            if starts:
                self.records[sid] = (points, valid)
                self.index.extend((sid, start) for start in starts)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        sid, start = self.index[index]
        points, valid = self.records[sid]
        h, f = self.spec.history, self.spec.future
        last = start + h - 1
        anchor, scale = _anchor_scale(points, valid, last)
        segment = points[start:start + h + f].copy()
        mask = valid[start:start + h + f].copy()
        normalized = (segment - anchor) / scale
        normalized[~mask] = 0.0
        history = np.concatenate((normalized[:h], mask[:h, :, None].astype(np.float32)), axis=2)
        return (torch.from_numpy(history), torch.from_numpy(normalized[h:]),
                torch.from_numpy(mask[h:]), torch.tensor(scale), torch.from_numpy(anchor),
                sid, start)
