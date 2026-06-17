"""验证数据加载 + 模型初始化 —— 确保能跑通再开始训练。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
from src.utils.config import VOC_ROOT, VOC_CLASSES, NUM_CLASSES, NUM_SEG_CLASSES
from src.classification.dataset import VOCClassificationDataset, get_classification_transforms
from src.classification.model import get_model as get_cls_model
from src.segmentation.dataset import VOCSegmentationDataset, get_segmentation_transforms
from src.segmentation.model import get_model as get_seg_model

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ============================================================
# 1. 分类数据集
# ============================================================
print("\n" + "=" * 40)
print("1. 分类数据集")
print("=" * 40)

trainval_ds = VOCClassificationDataset(root=str(VOC_ROOT.parent), image_set='trainval')
val_ds = VOCClassificationDataset(root=str(VOC_ROOT.parent), image_set='val')
print(f"  trainval: {len(trainval_ds)} images")
print(f"  val: {len(val_ds)} images")

# 检查标签分布
all_labels = np.stack([trainval_ds.labels[i] for i in range(len(trainval_ds))])
class_counts = all_labels.sum(axis=0)
print(f"  Label shape: {all_labels.shape}, sparsity: {all_labels.mean():.3f}")
for i, (name, cnt) in enumerate(zip(VOC_CLASSES, class_counts)):
    print(f"    {name:15s}: {int(cnt):5d} ({'OK' if cnt > 0 else 'MISSING'})")

# 测试 transform + dataloader
train_transform = get_classification_transforms(224, is_train=True)
val_transform = get_classification_transforms(224, is_train=False)
img, label = trainval_ds[0]
print(f"  Raw img size: {img.size}, label sum: {label.sum().item():.0f}")
img_t, label_t = VOCClassificationDataset(
    root=str(VOC_ROOT.parent), image_set='trainval', transform=train_transform
)[0]
print(f"  Transformed img shape: {img_t.shape}, dtype: {img_t.dtype}")
print("  [OK] 分类数据集正常")

# ============================================================
# 2. 分割数据集
# ============================================================
print("\n" + "=" * 40)
print("2. 分割数据集")
print("=" * 40)

seg_train = VOCSegmentationDataset(root=str(VOC_ROOT.parent), image_set='train')
seg_val = VOCSegmentationDataset(root=str(VOC_ROOT.parent), image_set='val')
print(f"  train: {len(seg_train)} images")
print(f"  val: {len(seg_val)} images")

img_t, mask_t = seg_train[0]
print(f"  Image shape: {img_t.shape}, dtype: {img_t.dtype}")
print(f"  Mask shape: {mask_t.shape}, dtype: {mask_t.dtype}")
print(f"  Mask unique classes: {torch.unique(mask_t).tolist()}")

# 测试 albumentations transform
seg_transform = get_segmentation_transforms(256, is_train=True)
seg_train_aug = VOCSegmentationDataset(
    root=str(VOC_ROOT.parent), image_set='train', transform=seg_transform
)
img_aug, mask_aug = seg_train_aug[0]
print(f"  Augmented img shape: {img_aug.shape}, mask shape: {mask_aug.shape}")
print("  [OK] 分割数据集正常")

# ============================================================
# 3. 分类模型
# ============================================================
print("\n" + "=" * 40)
print("3. 分类模型")
print("=" * 40)

device = "cuda" if torch.cuda.is_available() else "cpu"
for model_name in ["resnet50", "efficientnet_b0", "vit_b16"]:
    print(f"  Building {model_name} (pretrained=False for test)...")
    model = get_cls_model(model_name, pretrained=False)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    # Forward test
    x = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        y = model(x)
    print(f"    Params: {n_params:.1f}M, Output shape: {y.shape}")
    del model
print("  [OK] 分类模型全部正常")

# ============================================================
# 4. 分割模型
# ============================================================
print("\n" + "=" * 40)
print("4. 分割模型")
print("=" * 40)

for model_name in ["unet", "deeplabv3"]:
    print(f"  Building {model_name} (pretrained=False for test)...")
    model = get_seg_model(model_name, pretrained=False)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.randn(2, 3, 256, 256).to(device)
    with torch.no_grad():
        y = model(x)
    if isinstance(y, dict):
        y = y["out"]
    print(f"    Params: {n_params:.1f}M, Output shape: {y.shape}")
    del model
print("  [OK] 分割模型全部正常")

# ============================================================
# 5. 指标测试
# ============================================================
print("\n" + "=" * 40)
print("5. 指标测试")
print("=" * 40)

from src.utils.metrics import compute_map, compute_precision_recall_f1, compute_miou

np.random.seed(42)
y_true = (np.random.rand(100, 20) > 0.8).astype(np.int32)
y_score = np.random.rand(100, 20).astype(np.float32)
y_pred = (y_score >= 0.5).astype(np.int32)

map_result = compute_map(y_true, y_score)
prf = compute_precision_recall_f1(y_true, y_pred)
print(f"  mAP: {map_result['map']:.4f}")
print(f"  F1 macro: {prf['f1_macro']:.4f}")

# mIoU test
y_true_seg = np.random.randint(0, 21, (256, 256))
y_pred_seg = np.random.randint(0, 21, (256, 256))
miou = compute_miou(y_true_seg, y_pred_seg, 21, ignore_bg=True)
print(f"  mIoU (fg): {miou['miou']:.4f}")
print("  [OK] 指标计算正常")

print("\n" + "=" * 40)
print("[OK] 全部验证通过！可以开始训练。")
print("=" * 40)
