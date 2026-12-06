"""Render NTU training and final-test figures from the saved experiment records."""

import json
from pathlib import Path

from matplotlib.figure import Figure

from motion_prediction.ntu_validate import plot_horizon


def read_json(path):
    return json.loads(path.read_bytes())


def main():
    root = Path("results/motion_prediction/ntu120")
    training = root / "forecast_gru_seed42"
    test = root / "official_test"
    history = read_json(training / "history.json")
    validation = read_json(root / "gru_comparison/comparison.json")
    comparison = read_json(test / "comparison.json")
    best_epoch = validation["ntu_gru"]["best_epoch"]
    epochs = [row["epoch"] for row in history]
    best = min(history, key=lambda row: row["mpjpe_normalized"])
    if best["epoch"] != best_epoch or abs(
        best["mpjpe_normalized"] - validation["ntu_gru"]["recorded_val_mpjpe_normalized"]
    ) > 1e-8:
        raise ValueError("Training history disagrees with the checkpoint in the validation report")
    if comparison["ntu_gru"]["checkpoint_sha256"] != validation["ntu_gru"]["checkpoint_sha256"]:
        raise ValueError("Validation and test reports point to different NTU GRU weights")

    fig = Figure(figsize=(10, 4.1), layout="constrained")
    loss, val = fig.subplots(1, 2)
    loss.plot(epochs, [row["train_mse_normalized"] for row in history], color="#1765a1", marker="o", markersize=3)
    loss.set(xlabel="Epoch", ylabel="Normalized masked MSE", title="Training loss")
    val.plot(epochs, [100 * row["mpjpe_normalized"] for row in history],
             color="#1765a1", marker="o", markersize=3, label="NTU GRU")
    best_score = 100 * best["mpjpe_normalized"]
    val.scatter(best_epoch, best_score, color="#1765a1", edgecolor="white", s=60, zorder=5)
    val.annotate(f"Epoch {best_epoch}: {best_score:.2f}%", xy=(best_epoch, best_score),
                 xycoords="data", xytext=(0.51, 0.35), textcoords="axes fraction",
                 arrowprops={"arrowstyle": "-", "color": "#444444"}, fontsize=9)
    scores = validation["strides"]["1"]["overall"]["mpjpe_normalized"]
    val.axhline(100 * scores["last_pose"], color="#075b68", linestyle="--", label="Last pose")
    val.axhline(100 * scores["constant_velocity"], color="#474085", linestyle=":", label="Constant velocity")
    val.set(xlabel="Epoch", ylabel="MPJPE (% of visible body span)", title="Validation error", ylim=(2.9, 5.02))
    val.legend(loc="lower left", frameon=False, fontsize=8)
    for ax in (loss, val):
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(axis="y", alpha=0.2)
    history_plot = training / "training_curves.png"
    fig.savefig(history_plot, dpi=180)
    test_plot = test / "horizon_errors.png"
    plot_horizon(comparison["strides"]["1"]["overall"]["by_horizon"], test_plot,
                 title="NTU official cross-subject test")
    print(history_plot)
    print(test_plot)


if __name__ == "__main__":
    main()
