"""VOC 语义分割数据集 —— 支持 SBD 增强集 (trainaug)。"""
from pathlib import Path
from typing import Tuple, Optional, Callable

import numpy as np
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset

# 允许加载不完整的图片（避免 DataLoader worker 崩溃）
ImageFile.LOAD_TRUNCATED_IMAGES = True


# VOC 分割调色板 (21 类，RGB)
VOC_PALETTE = [
    [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
    [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
    [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
    [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
    [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
    [0, 64, 128],
]


def decode_segmap(mask: np.ndarray) -> np.ndarray:
    """将调色板 PNG mask 解码为类别索引 (H, W)。

    Args:
        mask: (H, W, 3) RGB 彩色 mask。

    Returns:
        (H, W) 类别索引，-1 表示未知色。
    """
    label = np.zeros(mask.shape[:2], dtype=np.int64) - 1
    for cls_id, color in enumerate(VOC_PALETTE):
        color_np = np.array(color, dtype=np.uint8)
        match = np.all(mask == color_np, axis=-1)
        label[match] = cls_id
    return label


def encode_segmap(label: np.ndarray) -> np.ndarray:
    """将类别索引编码为 RGB 调色板图像。

    Args:
        label: (H, W) 类别索引。

    Returns:
        (H, W, 3) RGB 图像。
    """
    h, w = label.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, palette in enumerate(VOC_PALETTE):
        color[label == cls_id] = palette
    return color


class VOCSegmentationDataset(Dataset):
    """VOC 分割数据集 —— 从 torchvision 的 VOCSegmentation 封装。

    支持:
    - train: 原生 VOC train set (1464 张)
    - trainaug: VOC train + SBD (约 10582 张)
    - val: VOC val set (1449 张)

    Args:
        root: VOCdevkit 根目录。
        image_set: 'train', 'trainaug', 'val'。
        transform: 图像 + mask 联合增强（albumentations 风格）。
        image_size: 输出尺寸。
    """

    NUM_CLASSES = 21
    IGNORE_INDEX = 255

    def __init__(
        self,
        root: str,
        image_set: str = "train",
        transform: Optional[Callable] = None,
        image_size: int = 256,
    ):
        self.root = Path(root)
        self.image_set = image_set
        self.transform = transform
        self.image_size = image_size
        self.samples: list = []

        if image_set == "trainaug":
            # SBD 增强集
            self._load_sbd()
        else:
            self._load_voc(image_set)

    def _load_voc(self, image_set: str) -> None:
        """从 VOC 自带文件列表加载。"""
        voc_path = self.root / "VOC2012"
        split_file = (
            voc_path
            / "ImageSets"
            / "Segmentation"
            / f"{image_set}.txt"
        )
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        with open(split_file) as f:
            img_ids = [line.strip() for line in f if line.strip()]

        img_dir = voc_path / "JPEGImages"
        mask_dir = voc_path / "SegmentationClass"
        for img_id in img_ids:
            img_path = img_dir / f"{img_id}.jpg"
            mask_path = mask_dir / f"{img_id}.png"
            if img_path.exists() and mask_path.exists():
                self.samples.append((str(img_path), str(mask_path)))

    def _load_sbd(self) -> None:
        """加载 SBD 增强训练集。

        SBD 数据集下载:
        wget http://www.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz
        解压后放在 data/benchmark_RELEASE/
        然后合并 VOC train + SBD train。
        """
        sbd_root = self.root / "benchmark_RELEASE" / "dataset"
        if not sbd_root.exists():
            print("[WARNING] SBD 数据集未找到，回退到 VOC train。")
            print("下载地址: http://www.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz")
            self._load_voc("train")
            return

        # 加载 SBD train 列表
        sbd_train_file = sbd_root / "train.txt"
        with open(sbd_train_file) as f:
            sbd_ids = [line.strip() for line in f if line.strip()]

        img_dir = sbd_root / "img"
        mask_dir = sbd_root / "cls"
        for img_id in sbd_ids:
            img_path = img_dir / f"{img_id}.jpg"
            mask_path = mask_dir / f"{img_id}.png"
            if img_path.exists() and mask_path.exists():
                self.samples.append((str(img_path), str(mask_path)))

        # 追加 VOC train
        self._load_voc("train")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.samples[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        mask_rgb = np.array(Image.open(mask_path).convert("RGB"))
        mask = decode_segmap(mask_rgb)

        # 将 ignore (255) 区域标记
        mask[mask < 0] = self.IGNORE_INDEX

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]
        else:
            # 默认：只做 resize + normalize
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).long()

        # 确保 mask 为 LongTensor（CrossEntropyLoss 需要）
        mask = mask.long()
        return image, mask


def get_segmentation_transforms(
    image_size: int = 256, is_train: bool = True
) -> Callable:
    """获取分割任务的图像增强（albumentations）。

    Args:
        image_size: 输出图像尺寸。
        is_train: 是否训练模式。

    Returns:
        albumentations Compose 对象。
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    if is_train:
        return A.Compose(
            [
                A.RandomResizedCrop(size=(image_size, image_size), scale=(0.8, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5
                ),
                A.ElasticTransform(alpha=1, sigma=50, p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]
        )
    else:
        return A.Compose(
            [
                A.Resize(height=image_size, width=image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]
        )
