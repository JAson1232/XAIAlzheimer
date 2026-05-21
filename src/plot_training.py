from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "outputs" / "training_summary.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    with open(args.summary) as f:
        d = json.load(f)
    history = d["history"]
    cm = np.array(d["test_confusion_matrix"])
    class_names = d["class_names"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = [h["epoch"] for h in history]

    # loss + accuracy curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", label="train")
    axes[0].plot(epochs, [h.get("val_loss", np.nan) for h in history], "s-", label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], "o-", label="train")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], "s-", label="val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # confusion matrix (raw counts)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title("Confusion matrix (counts)")
    axes[0].set_xlabel("predicted"); axes[0].set_ylabel("true")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title("Confusion matrix (row-normalized)")
    axes[1].set_xlabel("predicted"); axes[1].set_ylabel("true")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"saved curves + confusion matrix to {out_dir}")
    print(f"test accuracy: {d['test_metrics']['accuracy']:.4f}")
    print(f"test f1 macro: {d['test_metrics']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
