"""分割可视化：训练曲线 + 全局 mIoU 评估 + 对比。"""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.config import VOC_ROOT, SEG_OUTPUT, SegmentationConfig, VOC_CLASSES
from src.segmentation.dataset import VOCSegmentationDataset, get_segmentation_transforms
from src.segmentation.model import get_model

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = PROJECT_ROOT / "outputs" / "analysis"
ANALYSIS.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. 训练曲线对比
# ============================================================
experiments = {
    "E3: U-Net\npretrained": "unet_pretrain_train",
    "E4: DeepLabV3\npretrained": "deeplabv3_pretrain_train",
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
colors = ["#3498db", "#e74c3c"]

for (label, exp_name), color in zip(experiments.items(), colors):
    with open(SEG_OUTPUT / exp_name / "result.json") as f:
        r = json.load(f)
    h = r["history"]
    epochs = [e["epoch"] for e in h]
    ax1.plot(epochs, [e["train_loss"] for e in h], color=color, linewidth=1.5, label=label)
    ax2.plot(epochs, [e["miou"] for e in h], color=color, linewidth=1.5, marker=".", markersize=3, label=label)

ax1.set_xlabel("Epoch"), ax1.set_ylabel("Loss"), ax1.set_title("Training Loss")
ax1.legend(fontsize=8), ax1.grid(True, alpha=0.3)
ax2.set_xlabel("Epoch"), ax2.set_ylabel("mIoU"), ax2.set_title("Validation mIoU (per-image)")
ax2.legend(fontsize=8), ax2.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(ANALYSIS / "seg_training_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("1. Training curves saved")

# ============================================================
# 2. 全局 mIoU 评估 (E4 DeepLabV3)
# ============================================================
@torch.no_grad()
def evaluate_global_miou(model_name, ckpt_path):
    cfg = SegmentationConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_transform = get_segmentation_transforms(cfg.image_size, is_train=False)
    val_ds = VOCSegmentationDataset(
        root=str(VOC_ROOT.parent), image_set="val",
        transform=val_transform, image_size=cfg.image_size,
    )
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    model = get_model(model_name, num_classes=cfg.num_classes, pretrained=False)
    model.load_state_dict(torch.load(str(ckpt_path), map_location=device), strict=False)
    model = model.to(device)
    model.eval()

    # Global accumulation
    intersections = np.zeros(21)
    unions = np.zeros(21)

    for images, masks in tqdm(val_loader, desc=f"Global mIoU {model_name}"):
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        if isinstance(outputs, dict):
            outputs = outputs["out"]
        import torch.nn.functional as F
        if outputs.shape[-2:] != masks.shape[-2:]:
            outputs = F.interpolate(outputs, size=masks.shape[-2:], mode="bilinear", align_corners=True)
        preds = outputs.argmax(dim=1)
        for c in range(21):
            pred_c = (preds == c).cpu().numpy()
            true_c = (masks == c).cpu().numpy()
            intersections[c] += (pred_c & true_c).sum()
            unions[c] += (pred_c | true_c).sum()

    ious = intersections / np.maximum(unions, 1e-12)
    seg_names = ["bg"] + VOC_CLASSES
    global_miou = float(np.mean(ious[1:]))  # exclude background
    return global_miou, ious, seg_names

print("\n2. Computing global mIoU...")
global_miou_dlv3, ious_dlv3, class_names = evaluate_global_miou(
    "deeplabv3", SEG_OUTPUT / "deeplabv3_pretrain_train" / "best_model.pth"
)
global_miou_unet, ious_unet, _ = evaluate_global_miou(
    "unet", SEG_OUTPUT / "unet_pretrain_train" / "best_model.pth"
)

print(f"  DeepLabV3 global mIoU: {global_miou_dlv3:.4f}")
print(f"  U-Net global mIoU:     {global_miou_unet:.4f}")

# ============================================================
# 3. Per-class IoU 对比图
# ============================================================
fig, ax = plt.subplots(figsize=(14, 5))
x = np.arange(1, 21)  # skip background
w = 0.35
ax.bar(x - w/2, ious_unet[1:], w, label=f"U-Net (global mIoU={global_miou_unet:.3f})", color="#3498db", edgecolor="white")
ax.bar(x + w/2, ious_dlv3[1:], w, label=f"DeepLabV3 (global mIoU={global_miou_dlv3:.3f})", color="#e74c3c", edgecolor="white")
ax.set_ylabel("IoU"), ax.set_title("Per-Class IoU: U-Net vs DeepLabV3 (Global)")
ax.set_xticks(x), ax.set_xticklabels(VOC_CLASSES, rotation=45, ha="right", fontsize=8)
ax.legend(), ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(ANALYSIS / "seg_per_class_iou.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("3. Per-class IoU chart saved")

# ============================================================
# 4. Ablation summary
# ============================================================
with open(SEG_OUTPUT / "baseline" / "baseline.json") as f:
    bl = json.load(f)
with open(SEG_OUTPUT / "unet_nopretrain_train" / "result.json") as f:
    u_np = json.load(f)
with open(SEG_OUTPUT / "unet_pretrain_train" / "result.json") as f:
    u_p = json.load(f)
with open(SEG_OUTPUT / "deeplabv3_pretrain_train" / "result.json") as f:
    d_p = json.load(f)

# Also save per-image mIoU for reference
labels_s = ["E1: Otsu+KMeans", "E2: U-Net scratch", "E3: U-Net pretrained", "E4: DeepLabV3"]
miou_perimg = [bl["miou"], u_np["miou"], u_p["miou"], d_p["miou"]]
miou_global = [bl["miou"], None, global_miou_unet, global_miou_dlv3]

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(labels_s))
ax.bar(x, miou_perimg, color=["#95a5a6", "#e74c3c", "#3498db", "#2ecc71"], edgecolor="white")
for i, (v, g) in enumerate(zip(miou_perimg, miou_global)):
    label = f"{v:.4f}"
    if g is not None and g > v:
        label += f"\n(global: {g:.3f})"
    ax.text(i, v + 0.001, label, ha="center", fontsize=8)
ax.set_ylabel("mIoU"), ax.set_title("Segmentation Ablation (per-image mIoU)")
ax.set_xticks(x), ax.set_xticklabels(labels_s, fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(ANALYSIS / "seg_ablation_bars.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("4. Ablation bars saved")

print(f"\n===== Segmentation Ablation Summary =====")
print(f"{'Exp':30s} | {'per-img mIoU':14s} | {'global mIoU':12s}")
print("-" * 60)
for i, (label, per, gl) in enumerate(zip(labels_s, miou_perimg, miou_global)):
    gl_str = f"{gl:.4f}" if gl is not None else "N/A"
    print(f"{label:30s} | {per:.6f}        | {gl_str}")
