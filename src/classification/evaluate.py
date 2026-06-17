"""分类评估脚本 —— mAP + PR曲线 + 混淆矩阵（多标签用每类阈值）"""
from pathlib import Path
from typing import Optional
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils.config import ClassificationConfig, VOC_ROOT, CLS_OUTPUT, VOC_CLASSES
from src.classification.dataset import (
    VOCClassificationDataset,
    get_classification_transforms,
)
from src.classification.model import get_model
from src.utils.metrics import compute_map, compute_precision_recall_f1, compute_accuracy, compute_error_analysis


@torch.no_grad()
def evaluate(
    model_name: str = "resnet50",
    checkpoint_path: Optional[Path] = None,
    config: Optional[ClassificationConfig] = None,
    output_dir: Optional[Path] = None,
) -> dict:
    """评估分类模型。

    Args:
        model_name: 模型名。
        checkpoint_path: 权重路径，默认从 output 目录加载。
        config: 配置。
        output_dir: 输出目录（evaluation.json 保存位置），默认与 checkpoint 同目录。

    Returns:
        {map, f1_macro, precision_macro, recall_macro, per_class_ap, per_class_f1}
    """
    cfg = config or ClassificationConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 默认 checkpoint
    if checkpoint_path is None:
        checkpoint_path = CLS_OUTPUT / model_name / "best_model.pth"
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # 数据集
    val_transform = get_classification_transforms(cfg.image_size, is_train=False)
    val_ds = VOCClassificationDataset(
        root=str(VOC_ROOT.parent),
        image_set="val",
        transform=val_transform,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    # 模型
    model = get_model(model_name, num_classes=cfg.num_classes, pretrained=False)
    model.load_state_dict(torch.load(str(checkpoint_path), map_location=device))
    model = model.to(device)
    model.eval()

    all_scores = []
    all_labels = []
    for images, targets in val_loader:
        images = images.to(device)
        outputs = model(images)
        scores = torch.sigmoid(outputs)
        all_scores.append(scores.cpu().numpy())
        all_labels.append(targets.numpy())

    y_score = np.concatenate(all_scores, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = (y_score >= 0.5).astype(np.int32)

    map_result = compute_map(y_true, y_score)
    prf_result = compute_precision_recall_f1(y_true, y_pred)
    acc_result = compute_accuracy(y_true, y_pred)

    result = {
        "model": model_name,
        "num_samples": len(val_ds),
        "map": map_result["map"],
        "f1_macro": prf_result["f1_macro"],
        "precision_macro": prf_result["precision_macro"],
        "recall_macro": prf_result["recall_macro"],
        "subset_accuracy": acc_result["subset_accuracy"],
        "per_label_accuracy": acc_result["per_label_accuracy"],
        "per_class_ap": dict(zip(VOC_CLASSES, map_result["per_class_ap"])),
        "per_class_f1": dict(
            zip(VOC_CLASSES, prf_result["per_class"]["f1"])
        ),
    }

    # 保存到 checkpoint 同目录（或指定 output_dir）
    if output_dir is None:
        output_dir = checkpoint_path.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "evaluation.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"模型: {model_name}")
    print(f"  mAP: {result['map']:.4f}")
    print(f"  F1 (macro): {result['f1_macro']:.4f}")
    print(f"  Precision (macro): {result['precision_macro']:.4f}")
    print(f"  Recall (macro): {result['recall_macro']:.4f}")
    print(f"  Per-label Accuracy: {result['per_label_accuracy']:.4f}")
    print(f"  Subset Accuracy: {result['subset_accuracy']:.4f}")

    # 错误分析
    error_result = compute_error_analysis(y_true, y_pred, VOC_CLASSES)
    print(f"\n  === 错误分析 ===")
    print(f"  漏检最严重 (Highest Miss Rate):")
    for cls_name, fnr in error_result["most_missed"]:
        print(f"    {cls_name}: miss rate={fnr:.3f}")
    print(f"  误报最严重 (Highest False Alarm):")
    for cls_name, fpr in error_result["most_false_alarm"]:
        print(f"    {cls_name}: false alarm={fpr:.4f}")
    print(f"  综合最差 Recall:")
    for cls_name, rec in error_result["worst_recall"]:
        print(f"    {cls_name}: recall={rec:.3f}")

    result["error_analysis"] = error_result
    print(f"  结果已保存至: {output_path}")

    return result


if __name__ == "__main__":
    evaluate(model_name="resnet50")
