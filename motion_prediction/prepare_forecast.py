"""Create the fixed video-level split and count usable forecasting windows."""

import argparse
import json
from pathlib import Path

from motion_prediction.forecast_data import PennWindowDataset, WindowSpec, make_split, save_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/Penn_Action/common12"))
    parser.add_argument("--output", type=Path, default=Path("results/motion_prediction/split_seed42.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--history", type=int, default=10)
    parser.add_argument("--future", type=int, default=10)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--min-visible", type=int, default=6)
    args = parser.parse_args()
    spec = WindowSpec(args.history, args.future, args.stride, args.min_visible)
    split = make_split(args.data_dir, args.seed, args.val_fraction)
    split["window_spec"] = vars(spec)
    counts = {}
    for name in ("train", "val", "test"):
        dataset = PennWindowDataset(args.data_dir, split[f"{name}_ids"], spec)
        counts[name] = {"videos": len(split[f"{name}_ids"]), "eligible_windows": len(dataset),
                        "videos_with_eligible_windows": len(dataset.records)}
    split["counts"] = counts
    save_split(split, args.output)
    print(json.dumps({"split": str(args.output), "counts": counts, "window_spec": vars(spec)}, indent=2))


if __name__ == "__main__":
    main()
