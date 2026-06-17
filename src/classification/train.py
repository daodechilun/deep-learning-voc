"""分类训练脚本 —— 支持 Focal Loss / BCE、早停、混合精度。"""
from pathlib import Path
from typing import Optional, Callable
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

from src.utils.config import ClassificationConfig, VOC_ROOT, CLS_OUTPUT, VOC_CLASSES
from src.classification.dataset import (
    VOCClassificationDataset,
    get_classification_transforms,
)
from src.classification.model import get_model
from src.utils.metrics import compute_map, compute_precision_recall_f1, compute_accuracy


def get_focal_loss(alpha: float = 0.25, gamma: float = 2.0) -> Callable:
    """返回 torchvision 的 sigmoid_focal_loss 包装函数。"""
    from torchvision.ops import sigmoid_focal_loss

    def loss_fn(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return sigmoid_focal_loss(
            inputs, targets, alpha=alpha, gamma=gamma, reduction="mean"
        )

    return loss_fn


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: Callable,
    device: str,
    scaler: Optional[GradScaler] = None,
) -> float:
    """训练一个 epoch，返回平均损失。"""
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        if scaler is not None:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> dict:
    """验证，返回 mAP, F1 等指标。"""
    model.eval()
    all_scores = []
    all_labels = []
    for images, targets in loader:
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
    return {
        "map": map_result["map"],
        "f1_macro": prf_result["f1_macro"],
        "precision_macro": prf_result["precision_macro"],
        "recall_macro": prf_result["recall_macro"],
        "per_label_accuracy": acc_result["per_label_accuracy"],
        "per_class_ap": map_result["per_class_ap"],
    }


def train(
    model_name: str = "resnet50",
    use_focal: bool = False,
    use_augmentation: bool = True,
    config: Optional[ClassificationConfig] = None,
    output_dir: Optional[Path] = None,
) -> dict:
    """训练分类模型。

    Args:
        model_name: 模型名 ('resnet50', 'efficientnet_b0', 'vit_b16')。
        use_focal: 是否使用 Focal Loss (否则 BCEWithLogitsLoss)。
        use_augmentation: 是否使用数据增强。
        config: 配置对象。
        output_dir: 输出目录。

    Returns:
        训练结果 dict。
    """
    cfg = config or ClassificationConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 消融标签 → 独立输出目录
    aug_label = "aug" if use_augmentation else "noaug"
    loss_label = "focal" if use_focal else "bce"
    exp_name = f"{model_name}_{loss_label}_{aug_label}"
    if output_dir is None:
        output_dir = CLS_OUTPUT / exp_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 断点续训：检查是否有已保存的进度
    ckpt_path = output_dir / "best_model.pth"
    result_path = output_dir / "result.json"
    start_epoch = 0
    best_map = 0.0
    best_epoch = 0
    patience_counter = 0
    history = []

    if ckpt_path.exists() and result_path.exists():
        with open(result_path) as f:
            prev = json.load(f)
        best_map = prev["best_map"]
        best_epoch = prev["best_epoch"]
        history = prev.get("history", [])
        start_epoch = len(history)
        print(f"[断点续训] 从 epoch {start_epoch+1} 恢复，当前最佳 mAP={best_map:.4f} @ epoch {best_epoch}")
        # 计算已过的 patience
        patience_counter = start_epoch - best_epoch if best_epoch > 0 else 0

    print(f"[分类训练] 模型={model_name}, 损失={loss_label}, 增强={aug_label}")
    print(f"[分类训练] 实验={exp_name}, 设备={device}")

    # 数据集
    train_transform = get_classification_transforms(
        cfg.image_size, is_train=use_augmentation
    )
    val_transform = get_classification_transforms(cfg.image_size, is_train=False)

    train_ds = VOCClassificationDataset(
        root=str(VOC_ROOT.parent),
        image_set="train",
        transform=train_transform,
    )
    val_ds = VOCClassificationDataset(
        root=str(VOC_ROOT.parent),
        image_set="val",
        transform=val_transform,
    )
    print(f"[分类训练] train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    # 模型
    model = get_model(model_name, num_classes=cfg.num_classes, pretrained=True)

    # 加载已有 checkpoint
    if ckpt_path.exists():
        model.load_state_dict(torch.load(str(ckpt_path), map_location=device))
    model = model.to(device)

    # 损失
    if use_focal:
        criterion = get_focal_loss(alpha=cfg.focal_alpha, gamma=cfg.focal_gamma)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs - cfg.warmup_epochs)
    scaler = GradScaler() if cfg.mixed_precision and device == "cuda" else None

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        metrics = validate(model, val_loader, device)
        scheduler.step()
        elapsed = time.time() - t0
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                **{k: v for k, v in metrics.items() if k != "per_class_ap"},
                "time": elapsed,
            }
        )
        print(
            f"  Epoch {epoch+1:02d}/{cfg.epochs} | "
            f"Loss={train_loss:.4f} | mAP={metrics['map']:.4f} | "
            f"F1={metrics['f1_macro']:.4f} | {elapsed:.1f}s"
        )
        if metrics["map"] > best_map:
            best_map = metrics["map"]
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1

        # 每个 epoch 保存进度（断点续训用）
        result = {
            "model": model_name,
            "loss": loss_label,
            "augmentation": use_augmentation,
            "best_map": best_map,
            "best_epoch": best_epoch,
            "last_epoch": epoch + 1,
            "history": history,
        }
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        if patience_counter >= cfg.early_stop_patience:
            print(f"  早停！最佳 mAP={best_map:.4f} @ epoch {best_epoch}")
            break

    print(f"[分类训练] 完成! 最佳 mAP={best_map:.4f} @ epoch {best_epoch}")
    return result


if __name__ == "__main__":
    train(model_name="resnet50", use_focal=False, use_augmentation=True)
