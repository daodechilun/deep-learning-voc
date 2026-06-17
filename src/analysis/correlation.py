"""联动分析：分类置信度 vs 分割覆盖率相关性。

核心问题：分类模型对类别 A 的置信度越高，A 的分割区域占比是否越大？

方法：
1. 在分割验证集（1449张）上同时运行分类和分割推理
2. 对每类计算 Spearman 秩相关系数
3. 输出散点图 + 相关性表
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from src.utils.config import (
    ClassificationConfig,
    SegmentationConfig,
    VOC_ROOT,
    ANALYSIS_OUTPUT,
    VOC_CLASSES,
    NUM_CLASSES,
)
from src.segmentation.dataset import (
    VOCSegmentationDataset,
    get_segmentation_transforms,
)
from src.classification.dataset import get_classification_transforms
from src.classification.model import get_model as get_cls_model
from src.segmentation.model import get_model as get_seg_model


@torch.no_grad()
def compute_correlation(
    cls_model_name: str = "resnet50",
    seg_model_name: str = "unet",
    output_dir: Optional[Path] = None,
) -> dict:
    """计算分类置信度与分割覆盖率之间的 Spearman 相关性。

    在分割验证集（1449 张）上联合推理。

    Args:
        cls_model_name: 分类模型名。
        seg_model_name: 分割模型名。
        output_dir: 输出目录。

    Returns:
        {per_class_spearman_r, per_class_spearman_p, scatter_data}
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(output_dir or ANALYSIS_OUTPUT)
    output_dir.mkdir(parents=True, exist_ok=True)

    cls_cfg = ClassificationConfig()
    seg_cfg = SegmentationConfig()

    # 数据：分割的 val set（确保两个任务验证集重合）
    seg_val_transform = get_segmentation_transforms(seg_cfg.image_size, is_train=False)
    cls_val_transform = get_classification_transforms(cls_cfg.image_size, is_train=False)

    seg_ds = VOCSegmentationDataset(
        root=str(VOC_ROOT.parent),
        image_set="val",
        transform=seg_val_transform,
        image_size=seg_cfg.image_size,
    )

    # 加载分类模型
    cls_model = get_cls_model(cls_model_name, num_classes=NUM_CLASSES, pretrained=False)
    cls_ckpt = Path("outputs/classification") / cls_model_name / "best_model.pth"
    if not cls_ckpt.exists():
        print(f"[WARNING] 分类 checkpoint 不存在: {cls_ckpt}，使用未训练模型。")
    else:
        cls_model.load_state_dict(torch.load(str(cls_ckpt), map_location=device), strict=False)
    cls_model = cls_model.to(device)
    cls_model.eval()

    # 加载分割模型
    seg_model = get_seg_model(seg_model_name, num_classes=seg_cfg.num_classes, pretrained=False)
    seg_ckpt = Path("outputs/segmentation") / seg_model_name / "best_model.pth"
    if not seg_ckpt.exists():
        print(f"[WARNING] 分割 checkpoint 不存在: {seg_ckpt}，使用未训练模型。")
    else:
        seg_model.load_state_dict(torch.load(str(seg_ckpt), map_location=device), strict=False)
    seg_model = seg_model.to(device)
    seg_model.eval()

    # 收集每类的 (置信度, 覆盖率) 对
    # per_class_data[c] = [[confidences], [coverages]]
    per_class_data = {c: [[], []] for c in range(NUM_CLASSES)}

    # 加载无变换的分割数据（用于获取原始图像大小）
    from torchvision import transforms as T
    from PIL import Image
    cls_img_transform = T.Compose([
        T.Resize((cls_cfg.image_size, cls_cfg.image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"[联动分析] 对 {len(seg_ds)} 张图像进行联合推理...")
    for idx in tqdm(range(len(seg_ds))):
        img_path, _ = seg_ds.samples[idx]
        # 分类推理
        img_cls = Image.open(img_path).convert("RGB")
        img_tensor = cls_img_transform(img_cls).unsqueeze(0).to(device)
        cls_output = cls_model(img_tensor)
        confidences = torch.sigmoid(cls_output).squeeze(0).cpu().numpy()

        # 分割推理
        seg_output = seg_model(seg_ds[idx][0].unsqueeze(0).to(device))
        if isinstance(seg_output, dict):
            seg_output = seg_output["out"]
        seg_pred = seg_output.argmax(dim=1).squeeze(0).cpu().numpy()

        # 计算每类覆盖率（分割区域占总像素比）
        total_pixels = seg_pred.size
        for c in range(NUM_CLASSES):
            seg_class_id = c + 1  # 分割类别 = 分类索引 + 1（backgorund=0）
            coverage = (seg_pred == seg_class_id).sum() / total_pixels
            per_class_data[c][0].append(float(confidences[c]))
            per_class_data[c][1].append(float(coverage))

    # 计算 Spearman 相关性
    results = {}
    for c in range(NUM_CLASSES):
        confs = np.array(per_class_data[c][0])
        covs = np.array(per_class_data[c][1])
        # 只对有前景的样本计算
        valid = covs > 0
        if valid.sum() >= 5:
            r, p = spearmanr(confs[valid], covs[valid])
        else:
            r, p = np.nan, np.nan
        results[VOC_CLASSES[c]] = {
            "spearman_r": float(r) if not np.isnan(r) else None,
            "spearman_p": float(p) if not np.isnan(p) else None,
            "n_samples_with_fg": int(valid.sum()),
        }

    # 保存
    with open(output_dir / "correlation.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 绘制散点图（取前 8 类）
    plot_correlation_scatter(
        per_class_data, results, output_dir / "correlation_scatter.png"
    )
    plot_correlation_bar(
        results, output_dir / "correlation_bar.png"
    )

    # 汇总
    valid_rs = [v["spearman_r"] for v in results.values() if v["spearman_r"] is not None]
    print(f"\n[联动分析] 平均 Spearman r = {np.mean(valid_rs):.4f}")
    print(f"  最强正相关: {max(results.items(), key=lambda x: x[1]['spearman_r'] or -1)}")
    print(f"  结果已保存: {output_dir}")

    return results


def plot_correlation_scatter(
    per_class_data: dict,
    results: dict,
    save_path: Path,
    n_classes: int = 8,
):
    """绘制分类置信度 vs 分割覆盖率散点图（前 n 类）。"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    classes_to_plot = list(VOC_CLASSES)[:n_classes]

    for i, cls_name in enumerate(classes_to_plot):
        c = VOC_CLASSES.index(cls_name)
        confs = np.array(per_class_data[c][0])
        covs = np.array(per_class_data[c][1])
        valid = covs > 0

        ax = axes[i]
        ax.scatter(confs[~valid], covs[~valid], alpha=0.3, s=5, color="gray", label="no fg")
        ax.scatter(confs[valid], covs[valid], alpha=0.5, s=8, color="steelblue", label="has fg")

        r = results[cls_name]["spearman_r"]
        ax.set_title(f"{cls_name}\nr={r:.3f}" if r is not None else f"{cls_name}\nr=N/A")
        ax.set_xlabel("Classification Confidence")
        ax.set_ylabel("Segmentation Coverage")
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3)

    for i in range(n_classes, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle("Classification Confidence vs Segmentation Coverage", fontsize=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"散点图已保存: {save_path}")


def plot_correlation_bar(results: dict, save_path: Path):
    """各类 Spearman r 柱状图。"""
    classes = list(results.keys())
    values = [results[c]["spearman_r"] or 0 for c in classes]

    fig, ax = plt.subplots(figsize=(14, 5))
    colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in values]
    ax.bar(classes, values, color=colors, edgecolor="white")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axhline(y=np.mean([v for v in values if v != 0]), color="blue", linestyle="--",
               label=f"Mean r={np.mean([v for v in values if v != 0]):.3f}")
    ax.set_ylabel("Spearman r", fontsize=12)
    ax.set_title("Classification-Segmentation Correlation", fontsize=14)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.legend(), ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"柱状图已保存: {save_path}")


if __name__ == "__main__":
    compute_correlation()
