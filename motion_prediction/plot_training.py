"""Plot the GRU training history with validation-only reference baselines."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/motion_prediction/forecast_gru_seed42"))
    args = parser.parse_args()
    root = args.results_dir
    history = json.loads((root / "history.json").read_text(encoding="utf-8"))
    last = json.loads((root / "val_last_pose.json").read_text(encoding="utf-8"))
    velocity = json.loads((root / "val_constant_velocity.json").read_text(encoding="utf-8"))
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].plot(epochs, [row["train_mse_normalized"] for row in history], marker="o", markersize=3)
    axes[0].set(xlabel="Epoch", ylabel="Normalized masked MSE", title="Training loss")
    axes[1].plot(epochs, [row["mpjpe_px"] for row in history], marker="o", markersize=3, label="GRU validation")
    axes[1].axhline(last["mpjpe_px"], linestyle="--", label="Last pose validation")
    axes[1].axhline(velocity["mpjpe_px"], linestyle=":", label="Constant velocity validation")
    axes[1].set(xlabel="Epoch", ylabel="MPJPE (pixels)", title="Validation error")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    output = root / "training_curves.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
