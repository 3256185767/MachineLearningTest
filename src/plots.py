from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_history(history, output):
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for split in ("train", "val"):
        axes[0].plot(epochs, [r[f"{split}_loss"] for r in history], label=split)
        axes[1].plot(epochs, [r[f"{split}_top1_hit"] for r in history], label=split)
    axes[2].plot(epochs, [r["val_map"] for r in history], label="val AP (non-interpolated)")
    axes[2].plot(epochs, [r["val_map_voc11"] for r in history], label="val AP (11-point)")
    for ax, title, ylabel in zip(axes, ("BCE loss", "Top-1 hits a true label", "Validation mAP"),
                                ("Mean loss", "Fraction", "mAP [0, 1]")):
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(Path(output) / "training_curves.png", dpi=150)
    plt.close(fig)


def save_evaluation_artifacts(output, metrics, classes, dataset, targets, scores):
    output = Path(output)
    (output / "classification_report.json").write_text(json.dumps(metrics["classification_report"], indent=2), encoding="utf-8")
    single = metrics["single_label_subset"]
    if "confusion_matrix" in single:
        matrix = np.asarray(single["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
        ax.imshow(matrix, cmap="Blues")
        ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes, yticklabels=classes,
               xlabel="Predicted class", ylabel="True class",
               title=f"Single-label subset confusion matrix (N={single['samples']}; counts)")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center", color="white" if value > matrix.max()/2 else "black")
        fig.savefig(output / "confusion_matrix_single_label.png", dpi=150)
        plt.close(fig)
    ncols = 4
    fig, axes = plt.subplots(2, ncols, figsize=(13, 6), layout="constrained")
    for ax, name, matrix in zip(axes.ravel(), classes, metrics["multilabel_confusion_matrices"]):
        matrix = np.asarray(matrix)
        ax.imshow(matrix, cmap="Blues")
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center", color="white" if value > matrix.max()/2 else "black")
    for ax in axes.ravel()[len(classes):]:
        fig.delaxes(ax)
    fig.suptitle(f"Per-class binary confusion matrices | threshold={metrics['threshold']} | N={len(targets)}")
    fig.savefig(output / "confusion_matrices_multilabel.png", dpi=150)
    plt.close(fig)
    # Actual predictions only. Never generate this plot before final evaluation.
    wrong = [i for i in range(len(targets)) if not targets[i, scores[i].argmax()]]
    if wrong:
        picked = wrong[:8]
        fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
        for ax, i in zip(axes.ravel(), picked):
            ax.imshow(dataset.load_region(i))
            truth = ", ".join(c for c, v in zip(classes, targets[i]) if v)
            ax.set_title(f"{dataset.records[i]['sample_id']}\nTrue: {truth}\nTop-1: {classes[scores[i].argmax()]}", fontsize=9)
            ax.axis("off")
        for ax in axes.ravel()[len(picked):]:
            fig.delaxes(ax)
        fig.suptitle("First top-1 errors in official manifest order (not all multi-label errors)")
        fig.savefig(output / "top1_error_examples.png", dpi=130)
        plt.close(fig)
