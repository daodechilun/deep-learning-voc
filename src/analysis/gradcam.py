"""Grad-CAM: 分类模型关注区域 vs 分割 mask 对比。"""
from pathlib import Path
from typing import Optional, List, Tuple
import json

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn.functional as F

from src.utils.config import VOC_ROOT, ANALYSIS_OUTPUT, VOC_CLASSES, NUM_CLASSES
from src.classification.model import get_model


class GradCAM:
    """Grad-CAM 计算。

    对给定目标层的前向特征图和反向梯度，生成类激活图。

    Args:
        model: 分类模型。
        target_layer: 目标卷积层。
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        """生成指定类别的 Grad-CAM 热力图。

        Args:
            x: (1, C, H, W) 输入图像。
            class_idx: 目标类别索引。

        Returns:
            (H, W) 热力图，值域 [0, 1]。
        """
        self.model.zero_grad()
        output = self.model(x)
        score = output[0, class_idx]
        score.backward()

        # 全局平均池化梯度 → 权重
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1).squeeze(0)  # (H, W)
        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.detach().cpu().numpy()


def get_target_layer(model_name: str, model: torch.nn.Module) -> torch.nn.Module:
    """获取模型的目标层用于 Grad-CAM。"""
    if model_name in ("resnet50", "efficientnet_b0"):
        # 通用策略：找 backbone 中最后一个 Bottleneck/卷积块的最后一层 Conv2d
        for m in reversed(list(model.backbone.modules())):
            if isinstance(m, torch.nn.Conv2d):
                return m
        raise ValueError("No Conv2d layer found in backbone")
    else:
        # fallback: 返回最后一个 Conv2d
        for m in reversed(list(model.modules())):
            if isinstance(m, torch.nn.Conv2d):
                return m
        raise ValueError("No Conv2d layer found")


def overlay_heatmap(
    image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5
) -> np.ndarray:
    """将热力图叠加到原图上。

    Args:
        image: (H, W, 3) RGB 原图。
        heatmap: (H, W) 热力图, [0, 1]。
        alpha: 叠加透明度。

    Returns:
        (H, W, 3) 叠加图像。
    """
    heatmap = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    # 对齐尺寸
    if heatmap_colored.shape[:2] != image.shape[:2]:
        heatmap_colored = cv2.resize(
            heatmap_colored, (image.shape[1], image.shape[0])
        )
    return cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)


def generate_gradcam_samples(
    model_name: str = "resnet50",
    num_samples: int = 8,
    output_dir: Optional[Path] = None,
) -> List[dict]:
    """生成 Grad-CAM 对比图：原图 + Grad-CAM + 分割 mask。

    Args:
        model_name: 分类模型名。
        num_samples: 样本数。
        output_dir: 输出目录。

    Returns:
        Grad-CAM 结果列表。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(output_dir or ANALYSIS_OUTPUT / "gradcam")
    output_dir.mkdir(parents=True, exist_ok=True)

    from torchvision import transforms as T
    from src.classification.dataset import VOCClassificationDataset
    from src.segmentation.dataset import encode_segmap, decode_segmap

    # 数据集
    cls_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    ds = VOCClassificationDataset(
        root=str(VOC_ROOT.parent),
        image_set="val",
        transform=cls_transform,
    )

    # 模型
    model = get_model(model_name, num_classes=NUM_CLASSES, pretrained=False)
    # 自动寻找最佳实验的 checkpoint
    ckpt_dir = Path("outputs/classification")
    ckpt = ckpt_dir / model_name / "best_model.pth"
    if not ckpt.exists():
        # 尝试带后缀的目录名
        candidates = sorted(ckpt_dir.glob(f"{model_name}*/best_model.pth"))
        if candidates:
            ckpt = candidates[0]
            print(f"[Grad-CAM] 使用 checkpoint: {ckpt}")
    model.load_state_dict(torch.load(str(ckpt), map_location=device))
    model = model.to(device)
    model.eval()

    target_layer = get_target_layer(model_name, model)
    gradcam = GradCAM(model, target_layer)

    # 随机采样
    indices = np.random.RandomState(42).choice(len(ds), num_samples, replace=False)

    results = []
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))

    for row, idx in enumerate(indices):
        img_tensor, label = ds[idx]
        img_path = ds.images[idx]
        # 原图
        orig_img = np.array(Image.open(img_path).convert("RGB"))

        # 分类推理
        with torch.enable_grad():
            img_input = img_tensor.unsqueeze(0).to(device)
            img_input.requires_grad = True
            output = model(img_input)
            scores = torch.sigmoid(output).squeeze(0).detach().cpu().numpy()

        # 找置信度最高的类别
        top_cls_idx = int(np.argmax(scores))
        top_cls_name = VOC_CLASSES[top_cls_idx]

        # Grad-CAM
        cam = gradcam(img_input, top_cls_idx)
        cam_resized = cv2.resize(cam, (orig_img.shape[1], orig_img.shape[0]))
        overlay = overlay_heatmap(orig_img, cam_resized)

        # 分割 mask（尝试加载）
        seg_mask_path = str(img_path).replace("JPEGImages", "SegmentationClass").replace(".jpg", ".png")
        seg_mask = None
        if Path(seg_mask_path).exists():
            mask_rgb = np.array(Image.open(seg_mask_path).convert("RGB"))
            seg_mask = decode_segmap(mask_rgb)
            seg_mask[seg_mask < 0] = 0

        # 绘图
        axes[row, 0].imshow(orig_img)
        axes[row, 0].set_title(f"Image ({top_cls_name})", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title(f"Grad-CAM: {top_cls_name}", fontsize=9)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(cam_resized, cmap="jet", vmin=0, vmax=1)
        axes[row, 2].set_title(f"Heatmap (conf={scores[top_cls_idx]:.2f})", fontsize=9)
        axes[row, 2].axis("off")

        if seg_mask is not None:
            axes[row, 3].imshow(encode_segmap(seg_mask))
            axes[row, 3].set_title("Segmentation GT", fontsize=9)
        else:
            axes[row, 3].text(0.5, 0.5, "N/A", transform=axes[row, 3].transAxes, ha="center")
        axes[row, 3].axis("off")

        results.append({
            "image": str(img_path.name),
            "top_class": top_cls_name,
            "confidence": float(scores[top_cls_idx]),
            "gt_labels": [VOC_CLASSES[i] for i, v in enumerate(label.numpy()) if v > 0],
        })

    fig.suptitle(f"Grad-CAM Analysis ({model_name})", fontsize=14)
    plt.tight_layout()
    fig.savefig(output_dir / "gradcam_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    with open(output_dir / "gradcam_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Grad-CAM 结果已保存: {output_dir}")
    return results


if __name__ == "__main__":
    generate_gradcam_samples()
