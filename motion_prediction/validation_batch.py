"""Run RGB-to-pose-to-forecast diagnostics on selected validation videos."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_IDS = ("1763", "1010", "0065", "0708", "2218", "1158")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+", default=list(DEFAULT_IDS))
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--forecast-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/motion_prediction/validation_diagnostics"))
    args = parser.parse_args()
    split = json.loads(Path("results/motion_prediction/split_seed42.json").read_text(encoding="utf-8"))
    if any(sid not in split["val_ids"] for sid in args.ids):
        raise ValueError("All IDs must belong to the fixed validation split")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for sid in args.ids:
        folder = args.output_dir / sid
        folder.mkdir(exist_ok=True)
        video = folder / "rgb.mp4"
        pose = folder / "pose"
        forecast = folder / "forecast"
        steps = [
            [sys.executable, "-m", "motion_prediction.make_validation_video", "--video-id", sid,
             "--frames", str(args.frames), "--output", str(video)],
            [sys.executable, "motion_prediction/export_video.py", str(video),
             "--max-frames", str(args.frames), "--output", str(pose)],
            [sys.executable, "-m", "motion_prediction.predict_video", str(pose),
             "--ground-truth", f"dataset/Penn_Action/common12/{sid}.npz", "--output", str(forecast)],
        ]
        if args.forecast_only:
            if not video.exists() or not pose.with_suffix(".npz").exists():
                raise FileNotFoundError(f"Missing RGB or pose export for {sid}")
            steps = steps[2:]
        with (folder / "pipeline.log").open("w", encoding="utf-8") as log:
            for number, command in enumerate(steps, 1):
                print(f"{sid}: step {number}/{len(steps)}", flush=True)
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
                log.flush()
                if result.returncode:
                    print(f"{sid}: step {number} failed (exit {result.returncode}); see {folder / 'pipeline.log'}", flush=True)
                    break
            else:
                print(f"{sid}: complete", flush=True)


if __name__ == "__main__":
    main()
