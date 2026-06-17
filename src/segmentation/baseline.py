"""传统分割基线：Otsu 阈值 + K-Means 颜色聚类。"""
from pathlib import Path
from typing import Optional
import json

import numpy as np
import cv2
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm

from src.utils.config import VOC_ROOT, SEG_OUTPUT
from src.segmentation.dataset import VOCSegmentationDataset, decode_segmap
from src.utils.metrics import compute_miou, compute_dice


def _read_rgb(path: str) -> np.ndarray:
    """用 PIL 读取图像（避免 cv2 中文路径问题），返回 RGB uint8 数组。"""
    return np.array(Image.open(path).convert("RGB"))


def otsu_kmeans_segment(
    image: np.ndarray,
    n_clusters: int = 5,
    n_foreground: int = 20,
) -> np.ndarray:
    """Otsu 阈值 + K-Means 分割。"""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Otsu 阈值
    _, otsu_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    otsu_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel)
    otsu_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, kernel)

    label = np.zeros((h, w), dtype=np.int64)
    label[otsu_mask == 0] = 0

    fg_pixels = image[otsu_mask > 0]
    if len(fg_pixels) < n_clusters:
        label[otsu_mask > 0] = 1
        return label

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(fg_pixels) + 1
    cluster_labels = np.clip(cluster_labels, 1, n_foreground)
    label[otsu_mask > 0] = cluster_labels

    return label


def evaluate_baseline(
    image_set: str = "val",
    output_dir: Optional[Path] = None,
) -> dict:
    """评估传统分割基线。

    Args:
        image_set: 评估数据集 ('val')。
        output_dir: 结果输出目录。

    Returns:
        {miou, per_class_iou, per_class_dice}
    """
    output_dir = Path(output_dir or SEG_OUTPUT / "baseline")
    output_dir.mkdir(parents=True, exist_ok=True)
    print("[基线] 评估 Otsu + K-Means 分割基线...")

    ds = VOCSegmentationDataset(
        root=str(VOC_ROOT.parent),
        image_set=image_set,
        transform=None,
    )

    all_ious = []
    all_dices = []

    for idx in tqdm(range(len(ds)), desc=f"Baseline ({image_set})"):
        raw = ds.samples[idx]
        image = _read_rgb(raw[0])  # PIL 读取，避免 cv2 中文路径问题
        mask_rgb = _read_rgb(raw[1])
        gt = decode_segmap(mask_rgb)
        gt[gt < 0] = 0

        # 预测
        pred = otsu_kmeans_segment(image)

        # 对齐尺寸
        if pred.shape != gt.shape:
            pred = cv2.resize(
                pred.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST
            )

        ious = np.zeros(ds.NUM_CLASSES)
        dices = np.zeros(ds.NUM_CLASSES)
        for c in range(ds.NUM_CLASSES):
            pred_c = pred == c
            gt_c = gt == c
            inter = (pred_c & gt_c).sum()
            union = (pred_c | gt_c).sum()
            ious[c] = inter / max(union, 1e-12)
            dices[c] = 2 * inter / max(pred_c.sum() + gt_c.sum(), 1e-12)
        all_ious.append(ious)
        all_dices.append(dices)

    all_ious = np.array(all_ious)
    all_dices = np.array(all_dices)
    mean_ious = all_ious.mean(axis=0)
    mean_dices = all_dices.mean(axis=0)
    # mIoU 排除背景
    miou = float(np.mean(mean_ious[1:]))

    result = {
        "method": "Otsu+KMeans",
        "image_set": image_set,
        "num_samples": len(ds),
        "miou": miou,
        "per_class_iou": mean_ious.tolist(),
        "per_class_dice": mean_dices.tolist(),
    }

    with open(output_dir / "baseline.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n[基线] mIoU (无背景) = {miou:.4f}")
    print(f"[基线] 结果已保存: {output_dir / 'baseline.json'}")

    return result


if __name__ == "__main__":
    evaluate_baseline()
