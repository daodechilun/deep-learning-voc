"""分割训练脚本 —— Dice + CE 组合损失、标签平滑、混合精度。"""
from pathlib import Path
from typing import Optional
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.utils.config import SegmentationConfig, VOC_ROOT, SEG_OUTPUT
from src.segmentation.dataset import (
    VOCSegmentationDataset,
    get_segmentation_transforms,
)
from src.segmentation.model import get_model
from src.utils.metrics import compute_miou


class DiceLoss(nn.Module):
    """多类 Dice Loss。"""

    def __init__(self, num_classes: int, smooth: float = 1.0, ignore_index: int = 255):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """计算 Dice Loss。

        Args:
            inputs: (N, C, H, W) logits。
            targets: (N, H, W) 标签。

        Returns:
            scalar loss。
        """
        probs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(
            targets.clamp(0, self.num_classes - 1), self.num_classes
        ).permute(0, 3, 1, 2).float()
        # 排除 ignore 像素
        mask = targets != self.ignore_index
        mask = mask.unsqueeze(1).float()
        targets_one_hot = targets_one_hot * mask
        probs = probs * mask
        # Dice per class
        intersection = (probs * targets_one_hot).sum(dim=(0, 2, 3))
        cardinality = probs.sum(dim=(0, 2, 3)) + targets_one_hot.sum(dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """CE + Dice 组合损失，支持标签平滑。"""

    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        label_smoothing: float = 0.0,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        self.dice = DiceLoss(num_classes, ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(inputs, targets)
        dice_loss = self.dice(inputs, targets)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scaler: Optional[GradScaler] = None,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in tqdm(loader, desc="Train", leave=False):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        if scaler is not None:
            with autocast():
                outputs = model(images)
                if isinstance(outputs, dict):
                    outputs = outputs["out"]
                # 上采样到 label 尺寸（U-Net 输出比输入小）
                if outputs.shape[-2:] != masks.shape[-2:]:
                    outputs = F.interpolate(outputs, size=masks.shape[-2:],
                                            mode="bilinear", align_corners=True)
                loss = criterion(outputs, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if isinstance(outputs, dict):
                outputs = outputs["out"]
            if outputs.shape[-2:] != masks.shape[-2:]:
                outputs = F.interpolate(outputs, size=masks.shape[-2:],
                                        mode="bilinear", align_corners=True)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    num_classes: int = 21,
) -> dict:
    """验证，返回 Global mIoU（先累积再算 IoU）和 per-image mIoU。"""
    model.eval()
    # Global mIoU: 先累积所有 intersection/union
    global_inters = np.zeros(num_classes)
    global_unions = np.zeros(num_classes)
    # Per-image mIoU（保留用于对比）
    per_image_ious = []
    for images, masks in tqdm(loader, desc="Val", leave=False):
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        if isinstance(outputs, dict):
            outputs = outputs["out"]
        # 上采样到 label 尺寸
        if outputs.shape[-2:] != masks.shape[-2:]:
            outputs = F.interpolate(outputs, size=masks.shape[-2:],
                                    mode="bilinear", align_corners=True)
        preds = outputs.argmax(dim=1)
        for i in range(preds.size(0)):
            img_ious = []
            for c in range(num_classes):
                pred_c = (preds[i] == c).cpu().numpy()
                true_c = (masks[i] == c).cpu().numpy()
                inter = (pred_c & true_c).sum()
                union = (pred_c | true_c).sum()
                global_inters[c] += inter
                global_unions[c] += union
                img_ious.append(inter / max(union, 1e-12))
            per_image_ious.append(img_ious)
    # Global mIoU (先累积再算)
    per_class_global_iou = global_inters / np.maximum(global_unions, 1e-12)
    global_miou = float(np.mean(per_class_global_iou[1:]))  # 排除背景
    # Per-image mIoU (保留用于诊断)
    per_image_arr = np.array(per_image_ious)
    per_image_miou = float(np.mean(per_image_arr[:, 1:]))
    return {
        "miou": global_miou,  # 主指标改为 Global mIoU
        "miou_per_image": per_image_miou,  # 保留 per-image 供参考
        "per_class_iou": per_class_global_iou.tolist(),
    }


def train(
    model_name: str = "unet",
    use_sbd: bool = True,
    pretrained: bool = True,
    config: Optional[SegmentationConfig] = None,
    output_dir: Optional[Path] = None,
) -> dict:
    cfg = config or SegmentationConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 实验命名
    pretrain_label = "pretrain" if pretrained else "nopretrain"
    data_label = "sbd" if (use_sbd and cfg.use_sbd) else "train"
    exp_name = f"{model_name}_{pretrain_label}_{data_label}"
    if output_dir is None:
        output_dir = SEG_OUTPUT / exp_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 断点续训
    ckpt_path = output_dir / "best_model.pth"
    result_path = output_dir / "result.json"
    start_epoch = 0
    best_miou = 0.0
    best_epoch = 0
    patience_counter = 0
    history = []

    if ckpt_path.exists() and result_path.exists():
        with open(result_path) as f:
            prev = json.load(f)
        best_miou = prev.get("miou", prev.get("best_miou", 0))
        best_epoch = prev.get("best_epoch", 0)
        history = prev.get("history", [])
        start_epoch = len(history)
        if start_epoch > 0:
            patience_counter = start_epoch - best_epoch
            print(f"[断点续训] 从 epoch {start_epoch+1} 恢复，当前最佳 mIoU={best_miou:.4f} @ epoch {best_epoch}")

    image_set = "trainaug" if (use_sbd and cfg.use_sbd) else "train"
    print(f"[分割训练] 模型={model_name}, 预训练={pretrained}, image_set={image_set}")
    print(f"[分割训练] 实验={exp_name}, 设备={device}")

    train_transform = get_segmentation_transforms(cfg.image_size, is_train=True)
    val_transform = get_segmentation_transforms(cfg.image_size, is_train=False)

    train_ds = VOCSegmentationDataset(
        root=str(VOC_ROOT.parent),
        image_set=image_set,
        transform=train_transform,
        image_size=cfg.image_size,
    )
    val_ds = VOCSegmentationDataset(
        root=str(VOC_ROOT.parent),
        image_set="val",
        transform=val_transform,
        image_size=cfg.image_size,
    )
    print(f"[分割训练] train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )

    model = get_model(model_name, num_classes=cfg.num_classes, pretrained=pretrained)
    if ckpt_path.exists():
        model.load_state_dict(torch.load(str(ckpt_path), map_location=device), strict=False)
    model = model.to(device)

    criterion = CombinedLoss(
        num_classes=cfg.num_classes,
        ce_weight=cfg.ce_weight,
        dice_weight=cfg.dice_weight,
        label_smoothing=cfg.label_smoothing,
    )
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = GradScaler() if cfg.mixed_precision and device == "cuda" else None

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        metrics = validate(model, val_loader, device, cfg.num_classes)
        scheduler.step()
        elapsed = time.time() - t0
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "miou": metrics["miou"],
            "miou_per_image": metrics["miou_per_image"],
            "time": elapsed,
        })
        print(
            f"  Epoch {epoch+1:02d}/{cfg.epochs} | "
            f"Loss={train_loss:.4f} | mIoU(g)={metrics['miou']:.4f} | "
            f"mIoU(img)={metrics['miou_per_image']:.4f} | {elapsed:.1f}s"
        )
        if metrics["miou"] > best_miou:
            best_miou = metrics["miou"]
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1

        # 增量保存
        result = {
            "model": model_name,
            "pretrained": pretrained,
            "image_set": image_set,
            "miou": best_miou,
            "best_epoch": best_epoch,
            "last_epoch": epoch + 1,
            "history": history,
        }
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        if patience_counter >= cfg.early_stop_patience:
            print(f"  早停！最佳 mIoU={best_miou:.4f} @ epoch {best_epoch}")
            break

    print(f"[分割训练] 完成！最佳 mIoU={best_miou:.4f} @ epoch {best_epoch}")
    return result


if __name__ == "__main__":
    train(model_name="unet", use_sbd=True)
