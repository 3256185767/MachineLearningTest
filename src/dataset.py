"""Read audited person manifests; preserve multi-label targets and official splits."""
import json
import math
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset/Willow_Actions/willowactions"
DEFAULT_MANIFESTS = ROOT / "results/willow_audit"


def person_crop_box(box, width, height, scale=1.5):
    """VOC 1-based inclusive -> expanded, clipped Pillow half-open rectangle."""
    if scale <= 0:
        raise ValueError("crop scale must be positive")
    x0, y0, x1, y1 = box[0] - 1, box[1] - 1, box[2], box[3]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Invalid VOC box {box} for {width}x{height}")
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * scale, (y1 - y0) * scale
    return (max(0, math.floor(cx - w / 2)), max(0, math.floor(cy - h / 2)),
            min(width, math.ceil(cx + w / 2)), min(height, math.ceil(cy + h / 2)))


class SquarePad:
    """Keep the complete target region; pad before resizing rather than center-crop."""
    def __call__(self, image):
        w, h = image.size
        side = max(w, h)
        left, top = (side - w) // 2, (side - h) // 2
        return ImageOps.expand(image, (left, top, side-w-left, side-h-top), fill=(124, 116, 104))


def build_transform(image_size=224, training=False):
    steps = []
    if training:
        steps += [transforms.RandomHorizontalFlip(),
                  transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.1)]
    steps += [SquarePad(), transforms.Resize((image_size, image_size)), transforms.ToTensor(),
              transforms.Normalize((.485, .456, .406), (.229, .224, .225))]
    return transforms.Compose(steps)


class WillowDataset(Dataset):
    def __init__(self, split, data_root=DEFAULT_DATA, manifest_dir=DEFAULT_MANIFESTS,
                 image_size=224, crop_scale=1.5, view="person", augment=False):
        if split not in ("train", "val", "test"):
            raise ValueError("Only official train / val / test splits are supported")
        if augment and split != "train":
            raise ValueError("Augmentation is only permitted for train")
        if view not in ("person", "image") or crop_scale <= 0 or image_size < 64:
            raise ValueError("Invalid view, crop scale, or image size (minimum 64)")
        self.data_root = Path(data_root).resolve()
        self.manifest_dir = Path(manifest_dir).resolve()
        self.split, self.view, self.crop_scale = split, view, crop_scale
        self.classes = json.loads((self.manifest_dir / "class_names.json").read_text(encoding="utf-8"))
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("Invalid class names")
        self.records = [json.loads(line) for line in
                        (self.manifest_dir / f"{split}_manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.records:
            raise ValueError(f"Empty {split} manifest")
        self.transform = build_transform(image_size, augment)
        seen = set()
        for row in self.records:
            target = row["target"]
            if row["split"] != split or row["sample_id"] in seen:
                raise ValueError("Wrong split or duplicate sample ID in manifest")
            seen.add(row["sample_id"])
            if len(target) != len(self.classes) or not set(target) <= {0, 1} or not any(target):
                raise ValueError(f"Invalid target: {row['sample_id']}")
            if row["labels"] != [c for c, value in zip(self.classes, target) if value]:
                raise ValueError("Manifest target order does not match class_names.json")
            path = (self.data_root / row["image_path"]).resolve()
            if not path.is_relative_to(self.data_root) or not path.is_file():
                raise ValueError(f"Missing/out-of-root image: {path}")
            person_crop_box(row["bbox_voc"], row["width"], row["height"], crop_scale)

    def __len__(self):
        return len(self.records)

    def load_region(self, index):
        row = self.records[index]
        with Image.open(self.data_root / row["image_path"]) as source:
            image = source.convert("RGB")
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"Image changed since audit: {row['sample_id']}")
        if self.view == "person":
            image = image.crop(person_crop_box(row["bbox_voc"], *image.size, self.crop_scale))
        return image

    def __getitem__(self, index):
        row = self.records[index]
        return self.transform(self.load_region(index)), torch.tensor(row["target"], dtype=torch.float32), row["sample_id"]


def check_disjoint(first, second):
    if first.classes != second.classes:
        raise ValueError("Class order differs between splits")
    a = {r["image_id"] for r in first.records}
    b = {r["image_id"] for r in second.records}
    if a & b:
        raise ValueError(f"Images overlap between {first.split} and {second.split}: {sorted(a & b)[:5]}")
