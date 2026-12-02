"""Package one Penn Action validation image sequence as an RGB integration video."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-id", default="1763")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--playback-fps", type=float, default=25.0)
    parser.add_argument("--split", type=Path, default=Path("results/motion_prediction/split_seed42.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset/Penn_Action/Penn_Action"))
    parser.add_argument("--output", type=Path, default=Path("results/motion_prediction/penn_val_1763.mp4"))
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if args.video_id not in split["val_ids"]:
        raise ValueError(f"Video {args.video_id} is not in the fixed validation split")
    files = sorted((args.dataset_dir / "frames" / args.video_id).glob("*.jpg"))[:args.frames]
    if len(files) < args.frames:
        raise ValueError(f"Only {len(files)} frames available")
    first = cv2.imdecode(np.fromfile(str(files[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Cannot decode {files[0]}")
    height, width = first.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.playback_fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {args.output}")
    try:
        for path in files:
            frame = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise RuntimeError(f"Bad or inconsistent frame: {path}")
            writer.write(frame)
    finally:
        writer.release()
    metadata = {"video_id": args.video_id, "source": str(files[0].parent.resolve()),
                "split": "validation", "frames": len(files), "playback_fps": args.playback_fps,
                "fps_note": "Playback FPS was chosen for rendering; Penn Action source FPS is not established.",
                "width": width, "height": height}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
