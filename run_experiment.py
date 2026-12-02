"""Manual CLI: train on train/val, then explicitly evaluate test once."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train with validation-only model selection")
    test = commands.add_parser("evaluate", help="One final test evaluation; repeat calls reuse results")
    predict = commands.add_parser("predict", help="Classify a specified person or explicit whole image")
    for p in (train, test):
        p.add_argument("--data-root", type=Path, default=ROOT/"dataset/Willow_Actions/willowactions")
        p.add_argument("--manifest-dir", type=Path, default=ROOT/"results/willow_audit")
        p.add_argument("--batch-size", "--batch", type=int, default=32)
        p.add_argument("--workers", type=int, default=0)
    for p in (train, test, predict):
        p.add_argument("--allow-cpu", action="store_true", help="Only permit CPU debugging if CUDA is unavailable")
    train.add_argument("--model", choices=["resnet18"], default="resnet18")
    train.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    train.add_argument("--epochs", "--epoch", type=int, default=20)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--image-size", type=int, default=224)
    train.add_argument("--crop-scale", type=float, default=1.5)
    train.add_argument("--view", choices=["person", "image"], default="person")
    train.add_argument("--threshold", type=float, default=.5)
    train.add_argument("--no-amp", action="store_true")
    train.add_argument("--no-augment", action="store_true")
    train.add_argument("--deterministic", action="store_true")
    train.add_argument("--output-dir", type=Path, default=ROOT/"results/willow_resnet18_seed42")
    for p in (test, predict):
        p.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--bbox", type=int, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    predict.add_argument("--whole-image", action="store_true", help="Explicitly treat whole input as the target region")
    predict.add_argument("--output", type=Path)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if hasattr(args, "batch_size") and (args.batch_size < 1 or args.workers < 0):
        cli.error("batch size must be positive and workers nonnegative")
    if args.command == "train":
        if (args.epochs < 1 or not 0 <= args.seed < 2**32 or args.lr <= 0 or args.weight_decay < 0
                or args.image_size < 64 or args.crop_scale <= 0 or not 0 < args.threshold < 1):
            cli.error("Invalid epochs, seed, learning rate, weight decay, input size, crop scale or threshold")
        if args.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        from src.train import train
        train(args)
    elif args.command == "evaluate":
        # Set before CUDA is initialized; determinism itself follows checkpoint settings.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        from src.evaluate import evaluate
        evaluate(args)
    else:
        from src.predict import predict
        predict(args)


if __name__ == "__main__":
    main()
