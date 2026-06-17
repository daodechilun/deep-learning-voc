"""VOC 多标签分类数据集 —— 从 XML 标注提取类别标签。

注意: torchvision 没有内建 VOC 分类数据集类。
VOCDetection 返回的是 bbox，本模块将其转为多标签格式。
"""
from pathlib import Path
from typing import Tuple, List, Optional, Callable
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset

# 允许加载不完整的图片（避免 DataLoader worker 崩溃）
ImageFile.LOAD_TRUNCATED_IMAGES = True

from src.utils.config import VOC_CLASSES

# 类别名 → 索引映射
CLASS_TO_IDX = {name: i for i, name in enumerate(VOC_CLASSES)}


class VOCClassificationDataset(Dataset):
    """Pascal VOC 多标签分类数据集。

    从 XML 标注文件中提取每张图包含的物体类别，
    生成 20 维 0/1 多标签向量。

    Args:
        root: VOCdevkit 根目录 (含 VOC2012 子目录)。
        image_set: 'train', 'val', 'trainval'。
        transform: 图像增强/预处理。
        years: 数据集年份，默认 ['2012']。
    """

    VOC_CLASSES = VOC_CLASSES
    NUM_CLASSES = len(VOC_CLASSES)

    def __init__(
        self,
        root: str,
        image_set: str = "trainval",
        transform: Optional[Callable] = None,
        years: Optional[List[str]] = None,
    ):
        self.root = Path(root)
        self.image_set = image_set
        self.transform = transform
        self.years = years or ["2012"]

        # 收集所有图像路径和标签
        self.images: List[Path] = []
        self.labels: List[np.ndarray] = []  # each is (20,) float32
        self._img_to_idx: dict = {}  # O(1) lookup 加速

        for year in self.years:
            self._load_year(year)

    def _load_year(self, year: str) -> None:
        """加载指定年份的数据。"""
        voc_path = self.root / f"VOC{year}"
        image_set_dir = voc_path / "ImageSets" / "Main"
        img_dir = voc_path / "JPEGImages"

        for cls_name in self.VOC_CLASSES:
            cls_file = image_set_dir / f"{cls_name}_{self.image_set}.txt"
            if not cls_file.exists():
                continue
            with open(cls_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    img_id, label = parts[0], parts[1]
                    img_path = img_dir / f"{img_id}.jpg"
                    if not img_path.exists():
                        continue
                    key = str(img_path)
                    if key not in self._img_to_idx:
                        idx = len(self.images)
                        self._img_to_idx[key] = idx
                        self.images.append(img_path)
                        self.labels.append(
                            np.zeros(self.NUM_CLASSES, dtype=np.float32)
                        )
                    else:
                        idx = self._img_to_idx[key]
                    if int(label) == 1:
                        self.labels[idx][CLASS_TO_IDX[cls_name]] = 1.0

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.images[idx]).convert("RGB")
        label = torch.from_numpy(self.labels[idx])
        if self.transform:
            img = self.transform(img)
        return img, label


def get_classification_transforms(
    image_size: int = 224, is_train: bool = True
) -> Callable:
    """获取分类任务的图像变换。

    Args:
        image_size: 输出图像尺寸。
        is_train: 是否训练模式（含增强）。

    Returns:
        torchvision transforms 对象。
    """
    from torchvision import transforms

    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
