"""分割模型：U-Net (ResNet-34 编码器) + DeepLabV3。"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    DeepLabV3_ResNet50_Weights,
)

from src.utils.config import NUM_SEG_CLASSES


class ConvBlock(nn.Module):
    """Conv → BN → ReLU × 2."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """U-Net with ResNet-34 encoder.

    Args:
        num_classes: 输出类别数（含背景）。
        pretrained: 编码器是否 ImageNet 预训练。
        bilinear: 上采样用双线性插值还是转置卷积。
    """

    def __init__(
        self,
        num_classes: int = NUM_SEG_CLASSES,
        pretrained: bool = True,
        bilinear: bool = True,
    ):
        super().__init__()
        self.bilinear = bilinear
        self.num_classes = num_classes

        # Encoder: ResNet-34 前 4 层
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = resnet34(weights=weights)

        self.enc1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 64, /2
        self.pool1 = resnet.maxpool  # /4
        self.enc2 = resnet.layer1  # 64, /4
        self.enc3 = resnet.layer2  # 128, /8
        self.enc4 = resnet.layer3  # 256, /16
        self.enc5 = resnet.layer4  # 512, /32

        # Decoder: Up(in_ch, skip_ch, out_ch, bilinear)
        factor = 2 if bilinear else 1
        self.up1 = Up(512, 256, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 64, 64, bilinear)
        self.out_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)  # /2
        e2 = self.pool1(e1)  # /4
        e2 = self.enc2(e2)  # /4
        e3 = self.enc3(e2)  # /8
        e4 = self.enc4(e3)  # /16
        e5 = self.enc5(e4)  # /32

        # Decoder with skip connections
        d1 = self.up1(e5, e4)
        d2 = self.up2(d1, e3)
        d3 = self.up3(d2, e2)
        d4 = self.up4(d3, e1)
        return self.out_conv(d4)


class Up(nn.Module):
    """上采样 + 跳跃连接 + 双卷积。

    Args:
        in_ch: 输入通道数（上采样前）。
        skip_ch: 跳跃连接通道数。
        out_ch: 输出通道数。
        bilinear: 使用双线性插值（True）或转置卷积（False）。
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            mid_ch = in_ch  # 双线性插值不改变通道数
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            mid_ch = in_ch // 2
        self.conv = ConvBlock(mid_ch + skip_ch, out_ch)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # 处理尺寸不匹配（非 2 的幂次方输入）
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


def build_unet(
    num_classes: int = NUM_SEG_CLASSES,
    pretrained: bool = True,
) -> UNet:
    """构建 U-Net (ResNet-34 encoder)。"""
    return UNet(num_classes=num_classes, pretrained=pretrained)


def build_deeplabv3(
    num_classes: int = NUM_SEG_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """构建 DeepLabV3 (ResNet-50 backbone)。

    Args:
        num_classes: 输出类别数。
        pretrained: 是否预训练。

    Returns:
        DeepLabV3 模型。
    """
    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
    model = deeplabv3_resnet50(
        weights=weights,
        num_classes=num_classes,
    )
    return model


_MODEL_REGISTRY = {
    "unet": build_unet,
    "deeplabv3": build_deeplabv3,
}


def get_model(
    name: str,
    num_classes: int = NUM_SEG_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """获取分割模型。

    Args:
        name: 'unet' 或 'deeplabv3'。
        num_classes: 类别数。
        pretrained: 是否预训练。

    Returns:
        nn.Module。
    """
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Choose from {list(_MODEL_REGISTRY)}")
    return _MODEL_REGISTRY[name](num_classes=num_classes, pretrained=pretrained)
