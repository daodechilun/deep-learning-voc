"""分割评估 —— mIoU + per-class IoU + Dice。"""
from pathlib import Path
from typing import Optional
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.ndimage import binary_dilation, binary_erosion
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import SegmentationConfig, VOC_ROOT, SEG_OUTPUT, VOC_CLASSES, ANALYSIS_OUTPUT
from src.segmentation.dataset import (
    VOCSegmentationDataset,
    get_segmentation_transforms,
)
from src.segmentation.model import get_model
from src.utils.metrics import compute_miou, compute_dice


def _find_checkpoint(model_name: str) -> Path:
    """自动搜索匹配的实验目录 checkpoint。"""
    import glob as globmod
    # 优先精确匹配
    exact = SEG_OUTPUT / model_name / "best_model.pth"
    if exact.exists():
        return exact
    # 搜索 model_name* 目录
    pattern = str(SEG_OUTPUT / f"{model_name}*" / "best_model.pth")
    candidates = sorted(globmod.glob(pattern), key=lambda p: Path(p).stat().st_mtime, reverse=True)
    if candidates:
        ckpt = Path(candidates[0])
        print(f"[评估] 自动找到 checkpoint: {ckpt}")
        return ckpt
    raise FileNotFoundError(
        f"Checkpoint not found for '{model_name}'. "
        f"Searched: {exact} and {pattern}"
    )


@torch.no_grad()
def evaluate(
    model_name: str = "unet",
    checkpoint_path: Optional[Path] = None,
    config: Optional[SegmentationConfig] = None,
) -> dict:
    cfg = config or SegmentationConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if checkpoint_path is None:
        checkpoint_path = _find_checkpoint(model_name)
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    val_transform = get_segmentation_transforms(cfg.image_size, is_train=False)
    val_ds = VOCSegmentationDataset(
        root=str(VOC_ROOT.parent),
        image_set="val",
        transform=val_transform,
        image_size=cfg.image_size,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers
    )

    model = get_model(model_name, num_classes=cfg.num_classes, pretrained=False)
    model.load_state_dict(torch.load(str(checkpoint_path), map_location=device), strict=False)
    model = model.to(device)
    model.eval()

    all_ious = []
    all_dices = []
    per_class_intersections = np.zeros(cfg.num_classes)
    per_class_unions = np.zeros(cfg.num_classes)

    for images, masks in tqdm(val_loader, desc=f"Eval {model_name}"):
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        if isinstance(outputs, dict):
            outputs = outputs["out"]
        # 上采样到 label 尺寸（U-Net 输出 128×128）
        if outputs.shape[-2:] != masks.shape[-2:]:
            outputs = torch.nn.functional.interpolate(
                outputs, size=masks.shape[-2:], mode="bilinear", align_corners=True
            )
        preds = outputs.argmax(dim=1)

        ious = np.zeros(cfg.num_classes)
        dices = np.zeros(cfg.num_classes)
        pred_np = preds[0].cpu().numpy()
        mask_np = masks[0].cpu().numpy()

        for c in range(cfg.num_classes):
            pred_c = pred_np == c
            true_c = mask_np == c
            inter = (pred_c & true_c).sum()
            union = (pred_c | true_c).sum()
            ious[c] = inter / max(union, 1e-12)
            dices[c] = 2 * inter / max(pred_c.sum() + true_c.sum(), 1e-12)
            per_class_intersections[c] += inter
            per_class_unions[c] += union

        all_ious.append(ious)
        all_dices.append(dices)

    all_ious = np.array(all_ious)
    mean_ious = per_class_intersections / np.maximum(per_class_unions, 1e-12)
    # Per-image mIoU (excl bg)
    miou_per_image = float(np.mean(all_ious[:, 1:]))
    # Global mIoU (excl bg)
    global_miou = float(np.mean(mean_ious[1:]))

    # 类名映射
    seg_class_names = ["background"] + VOC_CLASSES
    per_class = {
        seg_class_names[c]: {
            "iou": float(mean_ious[c]),
            "dice": float(mean_ious[c] > 0 and 2 * mean_ious[c] / (1 + mean_ious[c]) if mean_ious[c] > 0 else 0),
        }
        for c in range(cfg.num_classes)
    }

    result = {
        "model": model_name,
        "num_samples": len(val_ds),
        "miou_per_image": miou_per_image,
        "miou_global": global_miou,
        "per_class": per_class,
    }

    output_path = SEG_OUTPUT / model_name / "evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"模型: {model_name}")
    print(f"  mIoU (per-image, excl bg): {miou_per_image:.4f}")
    print(f"  mIoU (global, excl bg):    {global_miou:.4f}")
    print(f"  结果已保存: {output_path}")
    return result


def analyze_boundary_and_small_objects(
    model_name: str = "deeplabv3",
    checkpoint_path: Optional[Path] = None,
    config: Optional[SegmentationConfig] = None,
    output_dir: Optional[Path] = None,
) -> dict:
    """边界/小目标分析（方向 B 必须项）。

    分析内容：
    1. 每类 IoU vs 平均像素占比 —— 揭示小目标类别 IoU 偏低
    2. 边界区域 IoU（边缘拓宽 3px）vs 内部区域 IoU 对比
    3. 生成散点图 + 边界vs内部柱状图
    """
    cfg = config or SegmentationConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(output_dir or ANALYSIS_OUTPUT)
    output_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is None:
        checkpoint_path = SEG_OUTPUT / model_name / "best_model.pth"
    checkpoint_path = Path(checkpoint_path)

    val_transform = get_segmentation_transforms(cfg.image_size, is_train=False)
    val_ds = VOCSegmentationDataset(
        root=str(VOC_ROOT.parent), image_set="val",
        transform=val_transform, image_size=cfg.image_size,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = get_model(model_name, num_classes=cfg.num_classes, pretrained=False)
    if checkpoint_path.exists():
        model.load_state_dict(torch.load(str(checkpoint_path), map_location=device), strict=False)
    model = model.to(device)
    model.eval()

    seg_class_names = ["background"] + VOC_CLASSES
    n_classes = cfg.num_classes

    # 累积统计数据
    per_class_inters = np.zeros(n_classes)
    per_class_unions = np.zeros(n_classes)
    per_class_pixels = np.zeros(n_classes)  # GT 像素总数（用于算平均占比）
    per_class_boundary_inters = np.zeros(n_classes)
    per_class_boundary_unions = np.zeros(n_classes)
    per_class_interior_inters = np.zeros(n_classes)
    per_class_interior_unions = np.zeros(n_classes)
    total_images = 0

    for images, masks in tqdm(val_loader, desc="Boundary/Small-obj analysis"):
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        if isinstance(outputs, dict):
            outputs = outputs["out"]
        preds = outputs.argmax(dim=1)
        pred_np = preds[0].cpu().numpy()
        mask_np = masks[0].cpu().numpy()
        h, w = mask_np.shape
        total_images += 1

        # 边界 mask：用形态学膨胀-腐蚀提取边缘区域
        boundary_mask = np.zeros((n_classes, h, w), dtype=bool)
        interior_mask = np.zeros((n_classes, h, w), dtype=bool)
        for c in range(n_classes):
            gt_c = mask_np == c
            if gt_c.sum() == 0:
                continue
            # 膨胀 3px → 减去原始 → 得到边界带
            dilated = binary_dilation(gt_c, iterations=3)
            eroded = binary_erosion(gt_c, iterations=3)
            boundary_mask[c] = dilated & ~eroded
            interior_mask[c] = eroded

        for c in range(n_classes):
            pred_c = pred_np == c
            true_c = mask_np == c
            # 全图 IoU
            per_class_inters[c] += (pred_c & true_c).sum()
            per_class_unions[c] += (pred_c | true_c).sum()
            per_class_pixels[c] += true_c.sum()
            # 边界区域 IoU
            if boundary_mask[c].sum() > 0:
                per_class_boundary_inters[c] += (pred_c & true_c & boundary_mask[c]).sum()
                per_class_boundary_unions[c] += ((pred_c | true_c) & boundary_mask[c]).sum()
            # 内部区域 IoU
            if interior_mask[c].sum() > 0:
                per_class_interior_inters[c] += (pred_c & true_c & interior_mask[c]).sum()
                per_class_interior_unions[c] += ((pred_c | true_c) & interior_mask[c]).sum()

    # 计算指标
    eps = 1e-12
    per_class_iou = per_class_inters / np.maximum(per_class_unions, eps)
    per_class_boundary_iou = per_class_boundary_inters / np.maximum(per_class_boundary_unions, eps)
    per_class_interior_iou = per_class_interior_inters / np.maximum(per_class_interior_unions, eps)
    avg_pixel_ratio = per_class_pixels / (total_images * cfg.image_size * cfg.image_size)

    # 前景类（排除 background）
    fg_indices = list(range(1, n_classes))

    # ---- 图 1: IoU vs 像素占比散点图 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    sizes = [max(avg_pixel_ratio[i] * 10000, 20) for i in fg_indices]
    scatter = ax1.scatter(
        [avg_pixel_ratio[i] * 100 for i in fg_indices],
        [per_class_iou[i] for i in fg_indices],
        s=sizes, alpha=0.7, c=range(len(fg_indices)), cmap="viridis", edgecolors="black"
    )
    for i in fg_indices:
        ax1.annotate(seg_class_names[i],
                     (avg_pixel_ratio[i] * 100, per_class_iou[i]),
                     fontsize=7, ha="center", va="bottom",
                     xytext=(0, 5), textcoords="offset points")
    ax1.set_xlabel("Average Pixel Ratio per Image (%)", fontsize=11)
    ax1.set_ylabel("IoU", fontsize=11)
    ax1.set_title("IoU vs Object Size (Bubble = pixel count)", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(left=0)

    # 标注小目标区域
    small_threshold = 0.5  # 平均像素占比 < 0.5%
    small_classes = [seg_class_names[i] for i in fg_indices if avg_pixel_ratio[i] * 100 < small_threshold]
    if small_classes:
        ax1.axvline(x=small_threshold, color="red", linestyle="--", alpha=0.5, linewidth=1)
        ax1.text(small_threshold + 0.05, 0.05, f"Small objects\n(<{small_threshold}% pixels)",
                 fontsize=8, color="red", va="bottom")

    # ---- 图 2: 边界 vs 内部 IoU 柱状图 ----
    x = np.arange(len(fg_indices))
    width = 0.35
    boundary_vals = [per_class_boundary_iou[i] for i in fg_indices]
    interior_vals = [per_class_interior_iou[i] for i in fg_indices]
    bars1 = ax2.bar(x - width/2, boundary_vals, width, label="Boundary (edge±3px)", color="#e74c3c", alpha=0.8)
    bars2 = ax2.bar(x + width/2, interior_vals, width, label="Interior", color="#2ecc71", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([seg_class_names[i] for i in fg_indices], rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("IoU", fontsize=11)
    ax2.set_title("Boundary vs Interior IoU per Class", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_dir / "seg_boundary_smallobj_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"边界/小目标分析图已保存: {output_dir / 'seg_boundary_smallobj_analysis.png'}")

    # 汇总报告
    small_obj_classes = []
    for i in fg_indices:
        if avg_pixel_ratio[i] * 100 < small_threshold:
            small_obj_classes.append({
                "class": seg_class_names[i],
                "avg_pixel_ratio_pct": round(avg_pixel_ratio[i] * 100, 3),
                "iou": round(float(per_class_iou[i]), 4),
                "boundary_iou": round(float(per_class_boundary_iou[i]), 4),
                "interior_iou": round(float(per_class_interior_iou[i]), 4),
                "boundary_gap": round(float(per_class_interior_iou[i] - per_class_boundary_iou[i]), 4),
            })

    analysis = {
        "model": model_name,
        "small_object_threshold_pct": small_threshold,
        "small_object_classes": small_obj_classes,
        "foreground_avg_iou": round(float(np.mean([per_class_iou[i] for i in fg_indices])), 4),
        "foreground_avg_boundary_iou": round(float(np.mean([boundary_vals[i] for i in range(len(boundary_vals)) if boundary_vals[i] > 0])), 4),
        "foreground_avg_interior_iou": round(float(np.mean([interior_vals[i] for i in range(len(interior_vals)) if interior_vals[i] > 0])), 4),
    }

    # 打印
    print(f"\n  === 边界/小目标分析 ({model_name}) ===")
    print(f"  前景平均 IoU: {analysis['foreground_avg_iou']:.4f}")
    print(f"  前景平均边界 IoU: {analysis['foreground_avg_boundary_iou']:.4f}")
    print(f"  前景平均内部 IoU: {analysis['foreground_avg_interior_iou']:.4f}")
    if small_obj_classes:
        print(f"\n  小目标类别（像素占比 < {small_threshold}%）:")
        for item in sorted(small_obj_classes, key=lambda x: x["iou"]):
            print(f"    {item['class']}: IoU={item['iou']:.3f}, "
                  f"边界IoU={item['boundary_iou']:.3f}, "
                  f"内部IoU={item['interior_iou']:.3f}, "
                  f"边界缺口={item['boundary_gap']:.3f}")

    with open(output_dir / "boundary_analysis.json", "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print(f"  分析结果已保存: {output_dir / 'boundary_analysis.json'}")

    return analysis


if __name__ == "__main__":
    evaluate(model_name="unet")
