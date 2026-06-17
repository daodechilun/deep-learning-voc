"""分类可视化：PR曲线、各类AP柱状图、训练曲线。"""
from pathlib import Path
from typing import Optional, List
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import CLS_OUTPUT, VOC_CLASSES, NUM_CLASSES

# 中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_pr_curves(
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_path: Path,
    classes: Optional[List[str]] = None,
):
    """绘制所有类别的 PR 曲线。

    Args:
        y_true: (N, C) 二值标签。
        y_score: (N, C) 预测概率。
        save_path: 保存路径。
        classes: 类别名列表。
    """
    classes = classes or VOC_CLASSES
    n_classes = y_true.shape[1]
    rows = 4
    cols = 5
    fig, axes = plt.subplots(rows, cols, figsize=(16, 12))
    axes = axes.flatten()

    for c in range(n_classes):
        ax = axes[c]
        t = y_true[:, c]
        s = y_score[:, c]
        order = np.argsort(-s)
        t_sorted = t[order]
        tp = np.cumsum(t_sorted)
        fp = np.cumsum(1 - t_sorted)
        n_pos = max(t.sum(), 1e-12)
        recalls = tp / n_pos
        precisions = tp / np.maximum(tp + fp, 1e-12)

        # 计算 AP
        from src.utils.metrics import compute_ap_11point
        ap = compute_ap_11point(recalls, precisions)

        ax.plot(recalls, precisions, "b-", linewidth=1.2)
        ax.set_title(f"{classes[c]} (AP={ap:.3f})", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Recall", fontsize=7)
        ax.set_ylabel("Precision", fontsize=7)
        ax.grid(True, alpha=0.3)

    for c in range(n_classes, len(axes)):
        axes[c].set_visible(False)

    fig.suptitle("Per-Class Precision-Recall Curves", fontsize=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"PR 曲线已保存: {save_path}")


def plot_per_class_ap(
    per_class_ap: dict,
    save_path: Path,
    title: str = "Per-Class Average Precision",
):
    """绘制每类 AP 柱状图。

    Args:
        per_class_ap: {类别名: AP值}。
        save_path: 保存路径。
        title: 标题。
    """
    classes = list(per_class_ap.keys())
    values = list(per_class_ap.values())

    fig, ax = plt.subplots(figsize=(14, 5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(classes)))
    bars = ax.bar(classes, values, color=colors, edgecolor="white")
    ax.axhline(y=np.mean(values), color="red", linestyle="--", linewidth=1, label=f"mAP={np.mean(values):.3f}")
    ax.set_ylabel("AP", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 数字标注
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"AP 柱状图已保存: {save_path}")


def plot_training_curves(history: list, save_path: Path):
    """绘制训练曲线（Loss 和 mAP）。

    Args:
        history: [{"epoch": ..., "train_loss": ..., "map": ..., "f1_macro": ...}, ...]
        save_path: 保存路径。
    """
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_map = [h.get("map", 0) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_loss, "b-", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_map, "r-", linewidth=1.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP")
    ax2.set_title("Validation mAP")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"训练曲线已保存: {save_path}")
