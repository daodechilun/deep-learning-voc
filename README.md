# 深度学习 — 多类别目标分类与语义分割

Pascal VOC 2012 数据集上的多标签分类 + 语义分割消融实验研究。

## 模型 & 最优指标

| 任务 | 模型 | 指标 |
|------|------|------|
| 分类 | ResNet-50 + BCE + 数据增强 | mAP = 0.851 |
| 分割 | DeepLabV3 (ResNet-50 预训练) | Global mIoU = 0.615 |

## 消融实验

**分类**（VOC val 5823 张）：
| # | 模型 | 损失 | 增强 | mAP |
|---|------|------|:--:|------|
| E1 | ResNet-50 | BCE | ❌ | 0.8501 |
| E2 | ResNet-50 | BCE | ✅ | **0.8510** |
| E3 | ResNet-50 | Focal | ✅ | 0.8489 |
| E4 | EfficientNet-B0 | Focal | ✅ | 0.8314 |

**分割**（VOC val 1449 张）：
| # | 模型 | Global mIoU |
|---|------|:--:|
| E1 | Otsu + KMeans（传统基线） | 0.0005 |
| E3 | U-Net 预训练 | 0.531 |
| E4 | DeepLabV3 预训练 | **0.615** |

## 修复的工程问题

1. 数据集加载 O(N²) → O(1) 优化（加载时间从数分钟降至 4 秒）
2. albumentations 2.0.8 API 兼容性修复
3. U-Net 通道数不匹配修复
4. trainval 数据泄漏修复

## 运行

```bash
pip install -r requirements.txt
python scripts/run_all.py
```

## 环境

```bash
py -3.10 -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

- Python 3.10 + PyTorch 2.10 + CUDA
- GPU: NVIDIA RTX 4060 Laptop (8.6GB VRAM)

## 快速开始

```bash
cd "D:/项目/深度学习"

# 验证环境
py -3.10 scripts/verify.py

# 分类训练
py -3.10 -c "from src.classification.train import train; train(model_name='resnet50', use_focal=False, use_augmentation=True)"

# 分割训练
py -3.10 -c "from src.segmentation.train import train; train(model_name='deeplabv3', pretrained=True, use_sbd=False)"

# 生成可视化
py -3.10 scripts/viz_cls.py
py -3.10 scripts/viz_seg.py

# 生成答辩PPT和课程报告
py -3.10 scripts/make_ppt.py
py -3.10 scripts/make_report.py
```

## 目录结构

```
├── CLAUDE.md              # 项目详细说明
├── README.md              # 本文件
├── requirements.txt       # Python 依赖
├── src/                   # 核心源码
│   ├── classification/    # 分类模块（dataset/model/train/evaluate/visualize）
│   ├── segmentation/      # 分割模块（dataset/model/train/evaluate/baseline/visualize）
│   ├── analysis/          # 联动分析（correlation/gradcam）
│   └── utils/             # 工具（config/metrics）
├── scripts/               # 工具脚本
│   ├── run_all.py         # 一键运行全部实验
│   ├── verify.py          # 环境验证
│   ├── viz_cls.py         # 分类可视化
│   ├── viz_seg.py         # 分割可视化
│   ├── make_ppt.py        # 生成答辩PPT
│   └── make_report.py     # 生成课程报告
├── notebooks/             # Jupyter 笔记本
├── outputs/               # 实验输出（gitignore）
│   ├── classification/    # 分类实验结果
│   ├── segmentation/      # 分割实验结果
│   └── analysis/          # 可视化图表
├── data/                  # VOC 2012 数据集（gitignore）
└── 大作业/                # 交付物
```

## 实验结果

| 任务 | 最优模型 | 指标 | 值 |
|------|---------|------|-----|
| 分类 | ResNet-50 + BCE + Aug | mAP | 0.851 |
| 分割 | DeepLabV3 + Pretrain | Global mIoU | 0.615 |
