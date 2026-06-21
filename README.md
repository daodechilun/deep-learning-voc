# 深度学习 — 多标签分类与语义分割（Pascal VOC 2012）

在 Pascal VOC 2012 数据集上完成多标签图像分类与语义分割两项任务，并对模型结构、损失函数、数据增强、预训练策略做系统消融实验，复现并对比了 ResNet-50 / EfficientNet-B0、U-Net / DeepLabV3+ 等代表性模型。

## 最优结果

| 任务 | 最优模型 | 指标 |
|------|---------|------|
| 多标签分类 | ResNet-50 + BCE + 数据增强 | **mAP = 0.851** |
| 语义分割 | DeepLabV3（ResNet-50 预训练 backbone） | **Global mIoU = 0.615** |

## 消融实验

**分类任务**（VOC val 5823 张）：

| # | 模型 | 损失函数 | 数据增强 | mAP |
|---|------|---------|:--------:|------|
| E1 | ResNet-50 | BCE | ❌ | 0.8501 |
| E2 | ResNet-50 | BCE | ✅ | **0.8510** |
| E3 | ResNet-50 | Focal | ✅ | 0.8489 |
| E4 | EfficientNet-B0 | Focal | ✅ | 0.8314 |

**分割任务**（VOC val 1449 张）：

| # | 模型 | Global mIoU |
|---|------|:-----------:|
| E1 | Otsu + KMeans（传统基线） | 0.0005 |
| E3 | U-Net（预训练） | 0.531 |
| E4 | DeepLabV3（预训练） | **0.615** |

## 技术亮点

- **工程化训练框架**：分类/分割两套独立模块（`src/classification`、`src/segmentation`），各自封装 dataset / model / train / evaluate / visualize，支持任意模型组合配置化训练。
- **多策略对比**：覆盖 BCE vs Focal Loss、ResNet vs EfficientNet、U-Net vs DeepLabV3、是否预训练、是否数据增强等关键变量。
- **联动分析**：Grad-CAM 可视化揭示分类置信区域与分割掩膜的相关性（`src/analysis`）。

## 解决的关键工程问题

1. **数据加载性能优化**：将数据集索引从 O(N²) 重建改为缓存映射，加载时间从数分钟降至 **4 秒**。
2. **数据泄漏修复**：修正了 train/val 混用导致的指标虚高问题，确保评测严格隔离。
3. **API 兼容性**：适配 albumentations 2.0.8 新版 API；修复 U-Net 跳跃连接通道数不匹配问题。

## 快速开始

```bash
# 环境要求：Python 3.10 + PyTorch 2.10 + CUDA
pip install -r requirements.txt

# 验证环境
python scripts/verify.py

# 分类训练（ResNet-50 + BCE + 数据增强 = 最优配置）
python -c "from src.classification.train import train; train(model_name='resnet50', use_focal=False, use_augmentation=True)"

# 分割训练（DeepLabV3 预训练 = 最优配置）
python -c "from src.segmentation.train import train; train(model_name='deeplabv3', pretrained=True)"

# 一键复现全部实验
python scripts/run_all.py

# 生成可视化图表
python scripts/viz_cls.py
python scripts/viz_seg.py
```

## 项目结构

```
├── src/
│   ├── classification/    # 分类模块（dataset / model / train / evaluate / visualize）
│   ├── segmentation/      # 分割模块（dataset / model / train / evaluate / baseline / visualize）
│   ├── analysis/          # 联动分析（Grad-CAM、相关性分析）
│   └── utils/             # 配置与通用指标工具
├── scripts/               # run_all / verify / viz_cls / viz_seg 等脚本
├── notebooks/             # EDA 与探索性分析
├── requirements.txt
└── README.md
```

## 运行环境

- Python 3.10 + PyTorch 2.10 + CUDA
- GPU: NVIDIA RTX 4060 Laptop (8GB VRAM)
