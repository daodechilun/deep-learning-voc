"""分类消融可视化：训练曲线对比 + AP柱状图对比 + 汇总表。"""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.utils.config import CLS_OUTPUT, VOC_CLASSES

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
exp_dir = PROJECT_ROOT / "outputs" / "classification"
ANALYSIS = PROJECT_ROOT / "outputs" / "analysis"
ANALYSIS.mkdir(parents=True, exist_ok=True)

experiments = {
    "E1: ResNet-50\nBCE noAug": "resnet50_bce_noaug",
    "E2: ResNet-50\nBCE Aug": "resnet50_bce_aug",
    "E3: ResNet-50\nFocal Aug": "resnet50_focal_aug",
    "E4: EfficientNet-B0\nFocal Aug": "efficientnet_b0_focal_aug",
}

# ============================================================
# 1. 训练曲线对比
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"]

for (label, exp_name), color in zip(experiments.items(), colors):
    with open(exp_dir / exp_name / "result.json") as f:
        r = json.load(f)
    h = r["history"]
    epochs = [e["epoch"] for e in h]
    ax1.plot(epochs, [e["train_loss"] for e in h], color=color, linewidth=1.5, label=label)
    ax2.plot(epochs, [e["map"] for e in h], color=color, linewidth=1.5, marker=".", markersize=3, label=label)

ax1.set_xlabel("Epoch"), ax1.set_ylabel("Loss"), ax1.set_title("Training Loss")
ax1.legend(fontsize=6), ax1.grid(True, alpha=0.3)
ax2.set_xlabel("Epoch"), ax2.set_ylabel("mAP"), ax2.set_title("Validation mAP")
ax2.legend(fontsize=6), ax2.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(ANALYSIS / "cls_training_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("1. Training curves saved")

# ============================================================
# 2. mAP & F1 对比柱状图
# ============================================================
labels = list(experiments.keys())
maps, f1s = [], []
for exp_name in experiments.values():
    with open(exp_dir / exp_name / "evaluation.json") as f:
        r = json.load(f)
    maps.append(r["map"])
    f1s.append(r["f1_macro"])

x = np.arange(len(labels))
w = 0.35
fig, ax = plt.subplots(figsize=(10, 5))
bars1 = ax.bar(x - w/2, maps, w, label="mAP", color="#3498db", edgecolor="white")
bars2 = ax.bar(x + w/2, f1s, w, label="F1 (macro)", color="#e74c3c", edgecolor="white")
for b in [bars1, bars2]:
    for bar in b:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("Score"), ax.set_title("Classification Ablation: mAP & F1")
ax.set_xticks(x), ax.set_xticklabels(labels, fontsize=8)
ax.legend(), ax.set_ylim(0, 1.0), ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(ANALYSIS / "cls_ablation_bars.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("2. Ablation bar chart saved")

# ============================================================
# 3. Per-class AP 对比 (E1 vs E2)
# ============================================================
with open(exp_dir / "resnet50_bce_noaug" / "evaluation.json") as f:
    ap_noaug = json.load(f)["per_class_ap"]
with open(exp_dir / "resnet50_bce_aug" / "evaluation.json") as f:
    ap_aug = json.load(f)["per_class_ap"]

fig, ax = plt.subplots(figsize=(14, 5))
x = np.arange(len(VOC_CLASSES))
w = 0.35
ax.bar(x - w/2, [ap_noaug[c] for c in VOC_CLASSES], w, label="E1: no Aug", color="#2ecc71", edgecolor="white")
ax.bar(x + w/2, [ap_aug[c] for c in VOC_CLASSES], w, label="E2: Aug", color="#3498db", edgecolor="white")
ax.set_ylabel("AP"), ax.set_title("Per-Class AP: Augmentation Effect")
ax.set_xticks(x), ax.set_xticklabels(VOC_CLASSES, rotation=45, ha="right", fontsize=8)
ax.legend(), ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(ANALYSIS / "cls_per_class_ap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("3. Per-class AP chart saved")

# ============================================================
# 4. 汇总表格
# ============================================================
print("\n===== Classification Ablation Summary =====")
print(f"{'#':4s} | {'Model':20s} | {'Loss':6s} | {'Aug':4s} | {'mAP':8s} | {'F1':8s}")
print("-" * 65)
for label, exp_name in experiments.items():
    with open(exp_dir / exp_name / "result.json") as f:
        r = json.load(f)
    with open(exp_dir / exp_name / "evaluation.json") as f:
        ev = json.load(f)
    print(f"{label.replace(chr(10),' '):30s} | {r['loss']:6s} | {'Y' if r['augmentation'] else 'N':4s} | {ev['map']:.4f}   | {ev['f1_macro']:.4f}")

print("\nAll visualizations saved to outputs/analysis/")
