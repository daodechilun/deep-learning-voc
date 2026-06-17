"""全局配置管理。"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent.parent

# 数据目录
DATA_ROOT = ROOT / "data"
VOC_ROOT = DATA_ROOT / "VOCdevkit" / "VOC2012"

# 输出目录
OUTPUT_ROOT = ROOT / "outputs"
CLS_OUTPUT = OUTPUT_ROOT / "classification"
SEG_OUTPUT = OUTPUT_ROOT / "segmentation"
ANALYSIS_OUTPUT = OUTPUT_ROOT / "analysis"

# VOC 类别
VOC_CLASSES: List[str] = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
NUM_CLASSES: int = 20
NUM_SEG_CLASSES: int = 21  # 20 前景 + 1 背景

# 颜色映射 (用于可视化)
VOC_COLORMAP: List[List[int]] = [
    [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
    [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
    [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
    [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
    [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
    [0, 64, 128],
]


@dataclass
class ClassificationConfig:
    """分类任务配置."""

    # 数据
    image_size: int = 224
    num_classes: int = 20
    batch_size: int = 32
    num_workers: int = 0  # Windows 兼容

    # 训练
    epochs: int = 30
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    early_stop_patience: int = 7
    mixed_precision: bool = True

    # Focal Loss 超参
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    # 增强
    use_augmentation: bool = True


@dataclass
class SegmentationConfig:
    """分割任务配置."""

    # 数据
    image_size: int = 256  # VOC 原图 ~500x375, 缩放训练
    num_classes: int = 21
    batch_size: int = 8
    num_workers: int = 0  # Windows spawn 多进程不兼容 albumentations 2.x
    use_sbd: bool = True  # 是否使用 SBD 增强训练集

    # 训练
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-4
    early_stop_patience: int = 10
    mixed_precision: bool = True

    # 损失权重
    ce_weight: float = 0.5
    dice_weight: float = 0.5

    # 标签平滑
    label_smoothing: float = 0.1


@dataclass
class ProjectConfig:
    """项目总配置."""

    cls: ClassificationConfig = field(default_factory=ClassificationConfig)
    seg: SegmentationConfig = field(default_factory=SegmentationConfig)
    device: str = "cuda"
    seed: int = 42
    output_root: Path = OUTPUT_ROOT


DEFAULT_CONFIG = ProjectConfig()
