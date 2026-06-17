"""分类模型：ResNet-50, EfficientNet-B0, ViT-B/16。"""
from typing import Optional
import torch
import torch.nn as nn
from torchvision.models import (
    resnet50, ResNet50_Weights,
    efficientnet_b0, EfficientNet_B0_Weights,
)
from src.utils.config import NUM_CLASSES


class MultiLabelClassifier(nn.Module):
    """多标签分类器基类 —— 替换最后全连接层。

    Args:
        backbone: 特征提取器。
        feature_dim: 特征维度。
        num_classes: 输出类别数。
        dropout: dropout 概率。
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)  # logits, not sigmoid


def build_resnet50(
    num_classes: int = NUM_CLASSES, pretrained: bool = True
) -> MultiLabelClassifier:
    """构建 ResNet-50 多标签分类器。"""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    backbone = nn.Sequential(*list(model.children())[:-1], nn.Flatten())
    return MultiLabelClassifier(backbone, feature_dim=2048, num_classes=num_classes)


def build_efficientnet_b0(
    num_classes: int = NUM_CLASSES, pretrained: bool = True
) -> MultiLabelClassifier:
    """构建 EfficientNet-B0 多标签分类器。"""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    backbone = nn.Sequential(
        model.features,
        model.avgpool,
        nn.Flatten(),
    )
    return MultiLabelClassifier(backbone, feature_dim=1280, num_classes=num_classes)


def build_vit_b16(
    num_classes: int = NUM_CLASSES, pretrained: bool = True
) -> nn.Module:
    """构建 ViT-B/16 多标签分类器（使用 timm）。

    Args:
        num_classes: 类别数。
        pretrained: 是否使用 ImageNet 预训练。

    Returns:
        ViT 模型。
    """
    import timm

    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=pretrained,
        num_classes=num_classes,
    )
    # 替换为多标签输出（去掉 softmax，改用 sigmoid 在损失里处理）
    return model


_MODEL_REGISTRY = {
    "resnet50": build_resnet50,
    "efficientnet_b0": build_efficientnet_b0,
    "vit_b16": build_vit_b16,
}


def get_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """获取模型。

    Args:
        name: 模型名 ('resnet50', 'efficientnet_b0', 'vit_b16')。
        num_classes: 类别数。
        pretrained: 是否预训练。

    Returns:
        nn.Module。
    """
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Choose from {list(_MODEL_REGISTRY)}")
    return _MODEL_REGISTRY[name](num_classes=num_classes, pretrained=pretrained)
