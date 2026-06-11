#!/usr/bin/env python3
"""根据训练历史绘制 loss / F1 曲线图"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HISTORY_PATH = Path(__file__).parent / "models" / "history.json"
OUTPUT_PATH = Path(__file__).parent / "loss_curve.png"


def plot_history():
    with open(HISTORY_PATH) as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    losses = [h["loss"] for h in history]
    train_f1 = [h["train_f1"] for h in history]
    dev_f1 = [h["dev_f1"] for h in history]
    lrs = [h["lr"] for h in history]

    # --- Color palette ---
    c_loss = "#e74c3c"
    c_train = "#2980b9"
    c_dev = "#27ae60"
    c_lr = "#f39c12"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("PCNN Training History", fontsize=14, fontweight="bold")

    # ── Left: Loss ──
    ax1.plot(epochs, losses, color=c_loss, linewidth=1.8, marker=".", markersize=4)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss", color=c_loss)
    ax1.tick_params(axis="y", labelcolor=c_loss)
    ax1.set_title("Training Loss", fontsize=12)
    ax1.grid(True, alpha=0.3)

    # best dev_f1 epoch
    best_idx = int(np.argmax(dev_f1))
    ax1.axvline(x=epochs[best_idx], color=c_dev, linestyle="--", alpha=0.5, linewidth=1)
    ax1.annotate(f"best dev\nepoch {epochs[best_idx]}",
                xy=(epochs[best_idx], losses[best_idx]),
                xytext=(epochs[best_idx] + 2, losses[best_idx] + 0.2),
                arrowprops=dict(arrowstyle="->", color=c_dev, alpha=0.6),
                fontsize=9, color=c_dev)

    # ── Right: F1 + LR ──
    color_f1 = "#2c3e50"
    ax2.plot(epochs, train_f1, color=c_train, linewidth=1.8, marker=".", markersize=4,
             label="Train F1")
    ax2.plot(epochs, dev_f1, color=c_dev, linewidth=1.8, marker=".", markersize=4,
             label="Dev F1")
    ax2.axvline(x=epochs[best_idx], color=c_dev, linestyle="--", alpha=0.5, linewidth=1)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Micro F1 Score", color=color_f1)
    ax2.tick_params(axis="y", labelcolor=color_f1)
    ax2.set_title("F1 Score & Learning Rate", fontsize=12)
    ax2.grid(True, alpha=0.3)

    # LR on secondary axis
    ax2b = ax2.twinx()
    ax2b.plot(epochs, lrs, color=c_lr, linewidth=1.2, linestyle="--", alpha=0.7,
              label="LR")
    ax2b.set_ylabel("Learning Rate", color=c_lr)
    ax2b.tick_params(axis="y", labelcolor=c_lr)
    ax2b.set_yscale("log")

    # combined legend
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=9)

    # highlight best dev
    ax2.annotate(f"Best dev_f1 = {dev_f1[best_idx]:.4f}",
                xy=(epochs[best_idx], dev_f1[best_idx]),
                xytext=(epochs[best_idx] + 2, dev_f1[best_idx] - 0.04),
                arrowprops=dict(arrowstyle="->", color=c_dev, alpha=0.6),
                fontsize=9, color=c_dev)

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"训练曲线已保存: {OUTPUT_PATH}")

    # Print summary
    print(f"\n训练摘要:")
    print(f"  总 epoch: {history[-1]['epoch']}")
    print(f"  最佳 dev_f1: {dev_f1[best_idx]:.4f} (epoch {epochs[best_idx]})")
    print(f"  最终 train_f1: {train_f1[-1]:.4f}")
    print(f"  最终 loss: {losses[-1]:.4f}")


if __name__ == "__main__":
    if not HISTORY_PATH.exists():
        print(f"错误: 未找到训练历史文件 - {HISTORY_PATH}")
        print("请先运行训练脚本: python train_pcnn.py")
    else:
        plot_history()
