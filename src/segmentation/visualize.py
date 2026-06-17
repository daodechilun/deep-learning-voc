"""分割可视化：mask 对比图、mIoU 柱状图、训练曲线。"""
from pathlib import Path
from typing import Optional, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from src.utils.config import SEG_OUTPUT, VOC_CLASSES
from src.segmentation.dataset import encode_segmap


def plot_mask_comparison(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    save_path: Path,
    title: Optional[str] = None,
):
    """三列对比：原图 + GT + 预测。

    Args:
        image: (H, W, 3) RGB 原图。
        gt_mask: (H, W) GT 类别索引。
        pred_mask: (H, W) 预测类别索引。
        save_path: 保存路径。
        title: 标题。
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image)
    axes[0].set_title("Image", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(encode_segmap(gt_mask))
    axes[1].set_title("Ground Truth", fontsize=11)
    axes[1].axis("off")

    axes[2].imshow(encode_segmap(pred_mask))
    axes[2].set_title("Prediction", fontsize=11)
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_iou(per_class_iou: dict, save_path: Path):
    """各类 IoU 柱状图（前景 20 类）。

    Args:
        per_class_iou: {类名: iou值}（仅前景）。
        save_path: 保存路径。
    """
    classes = list(per_class_iou.keys())
    values = list(per_class_iou.values())

    fig, ax = plt.subplots(figsize=(14, 5))
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(classes)))
    bars = ax.bar(classes, values, color=colors, edgecolor="white")
    avg = np.mean(values)
    ax.axhline(y=avg, color="red", linestyle="--", linewidth=1, label=f"mIoU={avg:.3f}")
    ax.set_ylabel("IoU", fontsize=12)
    ax.set_title("Per-Class IoU (Segmentation)", fontsize=14)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: list, save_path: Path):
    """分割训练曲线。"""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_miou = [h.get("miou", 0) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, train_loss, "b-", linewidth=1.5)
    ax1.set_xlabel("Epoch"), ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss"), ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_miou, "g-", linewidth=1.5)
    ax2.set_xlabel("Epoch"), ax2.set_ylabel("mIoU")
    ax2.set_title("Validation mIoU"), ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
