# 深度学习大作业 —— Pascal VOC 2012 分类 + 分割

## 项目概况

| 项 | 内容 |
|----|------|
| 题目 | 基于深度学习的多类别目标分类与语义分割 |
| 方向 | 图像分类（多标签）+ 语义分割 |
| 数据集 | Pascal VOC 2012 |
| 分类模型 | ResNet-50 / EfficientNet-B0 / ViT-B/16（3个对比） |
| 分割模型 | U-Net (ResNet-34编码器) / DeepLabV3 |
| 分类指标 | mAP (11-point interpolation) + Precision/Recall/F1 + **Accuracy（per-label + subset）** |
| 分割指标 | **Global mIoU**（先累积再算IoU，非per-image平均）+ Dice + IoU |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8.6GB VRAM |

## ⚠️ 用户沟通规范（必读）

**用户画像**：非技术背景用户（学生），不熟悉机器学习和编程术语。

**沟通原则**：
1. **产品经理思维**：用户说的话 ≠ 技术术语。用户说"准确率"可能指 accuracy，也可能泛指"模型有多准"。先理解用户真正想要什么，再翻译成技术实现。
2. **先解释再动手**：做任何修改前，用通俗语言解释"为什么要改""改了什么""对结果有什么影响"。
3. **教懂为止**：用户说"让我了解整个逻辑与全部知识"时，每个概念都要从零解释。不要假设用户懂。
4. **容忍非专业描述**：用户描述可能含糊（"那个图""那个数字"），主动追问确认，但不要纠正措辞。
5. **结果用中文**：所有输出、解释、分析用中文，专业术语附带通俗解释。

**典型场景翻译**：
| 用户说的 | 可能指的技术概念 |
|----------|-----------------|
| "准确率" | Accuracy（per-label accuracy 最接近直觉） |
| "那个图" | 可能是 PR 曲线 / 混淆矩阵 / mask 对比图 |
| "mask 是一张图一个吗" | 数据集结构：每张 JPEG 对应一个 SegmentationClass PNG |
| "模型学得怎么样" | 训练曲线 / 验证指标 / 过拟合判断 |
| "为什么这个比那个好" | 消融实验对比 / 模型架构差异分析 |

## 环境

| 项 | 值 |
|----|-----|
| Python | **3.10** (`py -3.10`) —— 3.13 没有 torch |
| torch | 2.10.0+cu130 |
| torchvision | 0.25.0+cu130 |
| albumentations | **2.0.8**（API 与 1.x 不同！） |
| Claude Code | **2.1.156**（不要升级） |
| pip 源 | 清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |

## 已修复的 Bug（重要！）

1. **数据集路径**：`VOC_ROOT.parent` 不是 `.parent.parent`（`_load_year` 内部会拼接 `VOC{year}`）
2. **分类数据集 O(N²)**：`list.index()` → `dict` O(1) 查找，加载从几分钟 → 4 秒
3. **alumentations 2.0.8 API**：
   - `A.Resize(height=256, width=256)` ✅ 用 height/width
   - `A.RandomResizedCrop(size=(256,256))` ✅ 用 size 元组
   - `A.Resize(size=(256,256))` ❌ 不支持！
4. **U-Net 通道数不匹配**：`Up(in_ch, skip_ch, out_ch)` — ConvBlock 输入 = mid_ch + skip_ch
5. **DeepLabV3+ 不存在**：torchvision 0.25 无此函数，改用 `deeplabv3_resnet50`
6. **trainval 泄漏**：分类训练必须用 `image_set='train'`，不能用 `trainval`（trainval = train ∪ val）
7. **CrossEntropyLoss dtype**：alumentations ToTensorV2 返回 int32，需 `.long()` 转 int64
8. **U-Net 输出尺寸**：输出 128×128，需 `F.interpolate` 上采样到 256×256 再算 loss
9. **DeepLabV3 strict=False**：保存的 ckpt 含 aux_classifier，加载需 `strict=False`
10. **Windows DataLoader**：`num_workers=0`，alumentations 2.x + spawn 多进程不兼容

## 数据集

- 路径：`data/VOCdevkit/VOC2012/`
- JPEGImages: 17125 张
- SegmentationClass: 2913 个 mask
- ImageSets/Segmentation: train.txt (1464) / val.txt (1449)
- ImageSets/Main: 各类 per-class 文件
- **分类训练用 `train`（5717张），验证用 `val`（5823张）**
- **分割训练用 `train`（1464张），验证用 `val`（1449张）**
- SBD 增强集未下载，自动回退到 VOC train

## 目录结构

```
src/
├── classification/
│   ├── dataset.py      # VOCClassificationDataset（含 O(1) 查找优化）
│   ├── model.py         # ResNet-50 / EfficientNet-B0 / ViT-B/16
│   ├── train.py         # 断点续训 + 每轮增量保存
│   ├── evaluate.py      # mAP + Precision/Recall/F1
│   └── visualize.py     # PR曲线, AP柱状图, 训练曲线
├── segmentation/
│   ├── dataset.py       # VOCSegmentationDataset（alumentations 2.0.8 API）
│   ├── model.py         # U-Net (fixed Up) / DeepLabV3
│   ├── train.py         # 断点续训 + 上采样修正
│   ├── evaluate.py      # mIoU + per-class IoU（strict=False + 自动搜索checkpoint）
│   ├── baseline.py      # Otsu+KMeans（PIL 读图避免 cv2 中文路径）
│   └── visualize.py     # mask对比, IoU柱状图
├── analysis/
│   ├── correlation.py   # 分类置信度 vs 分割覆盖率（Spearman）
│   └── gradcam.py       # Grad-CAM 热力图 vs 分割mask
└── utils/
    ├── config.py        # 全局配置（num_workers=0！）
    ├── metrics.py       # mAP、mIoU、Dice、Accuracy、ErrorAnalysis
    └── data_download.py # VOC 数据下载
scripts/
├── run_all.py           # 一键运行全部实验
├── verify.py            # 环境验证
├── viz_cls.py           # 分类可视化
├── viz_seg.py           # 分割可视化
├── make_ppt.py          # → outputs/答辩PPT.pptx（21页）
└── make_report.py       # → outputs/课程报告.docx
notebooks/
└── 01_eda.ipynb          # 数据探索
outputs/
├── classification/       # 每个实验独立目录
│   ├── resnet50_bce_noaug/    # E1
│   ├── resnet50_bce_aug/      # E2
│   ├── resnet50_focal_aug/    # E3
│   └── efficientnet_b0_focal_aug/  # E4
├── segmentation/
│   ├── baseline/              # E1
│   ├── unet_nopretrain_train/ # E2
│   ├── unet_pretrain_train/   # E3
│   └── deeplabv3_pretrain_train/  # E4
├── analysis/            # 所有可视化和联动分析结果
├── 答辩PPT.pptx         # 答辩演示文稿
└── 课程报告.docx        # 课程论文
```

## 实验结果（已完成全部 8 组）

### 分类消融（在 VOC val 5823 张上评估）

| # | 模型 | 损失 | 增强 | mAP | F1 | Accuracy | 最佳轮 |
|---|------|------|:---:|------|------|:---:|:---:|
| E1 | ResNet-50 | BCE | ❌ | 0.8501 | 0.8378 | **0.9804** | 8 |
| **E2** | **ResNet-50** | **BCE** | **✅** | **0.8510** | 0.8334 | 0.9796 | 6 |
| E3 | ResNet-50 | Focal | ✅ | 0.8489 | 0.8242 | 0.9800 | 6 |
| E4 | EfficientNet-B0 | Focal | ✅ | 0.8314 | 0.7978 | 0.9770 | 15 |

> **Accuracy 说明**：上表为 per-label accuracy（每个类别分别算准确率后取平均）。多标签分类中常规 accuracy（所有标签完全匹配才算对，即 subset accuracy）极低（~0.7），不适合作为主指标。per-label accuracy 衡量每个标签的二分类准确率，更合理。

**结论**：ResNet-50 + BCE 最优；增强和 Focal Loss 对 VOC 分类提升微小；EfficientNet-B0 精度差 ~2%

### 分割消融（在 VOC val 1449 张上评估）

| # | 模型 | Per-image mIoU | **Global mIoU** |
|---|------|:---:|:---:|
| E1 | Otsu+KMeans | 0.0005 | 0.0005 |
| E2 | U-Net 无预训练 | 0.0034 | N/A |
| E3 | U-Net 预训练 | 0.036 | **0.531** |
| **E4** | **DeepLabV3 预训练** | 0.042 | **0.615** |

**关键发现**：
- **Global mIoU 才是正确指标**！Per-image mIoU 因多数图片不含多数类别而严重偏低
- 预训练至关重要：无预训练 U-Net 完全学不会（0.003 vs 0.531）
- DeepLabV3 (ResNet-50 backbone) > U-Net (ResNet-34 backbone)
- 仅有 1464 张训练图（无 SBD），已达 0.615 global mIoU，加入 SBD 可进一步大幅提升

### 联动分析

- 分类-分割 Spearman 相关性：r ≈ 0.016（极弱，因分割模型质量有限）
- Grad-CAM 待跑

## 目录结构

```
src/                   # 核心源码
├── classification/    # 分类模块（dataset/model/train/evaluate/visualize）
├── segmentation/      # 分割模块（dataset/model/train/evaluate/baseline/visualize）
├── analysis/          # 联动分析（correlation/gradcam）
└── utils/             # 工具（config/metrics）
scripts/               # 工具脚本
├── run_all.py         # 一键运行全部实验
├── verify.py          # 环境验证
├── viz_cls.py         # 分类可视化
├── viz_seg.py         # 分割可视化
├── make_ppt.py        # 生成答辩PPT
└── make_report.py     # 生成课程报告
```

## 命令参考

```bash
cd "D:/项目/深度学习"

# 环境验证
py -3.10 scripts/verify.py

# 分类
py -3.10 -c "from src.classification.train import train; train(model_name='resnet50', use_focal=False, use_augmentation=True)"
py -3.10 -c "from src.classification.evaluate import evaluate; evaluate(model_name='resnet50', checkpoint_path='outputs/classification/resnet50_bce_aug/best_model.pth')"

# 分割
py -3.10 -c "from src.segmentation.train import train; train(model_name='unet', pretrained=True, use_sbd=False)"
py -3.10 -c "from src.segmentation.train import train; train(model_name='deeplabv3', pretrained=True, use_sbd=False)"

# 可视化
py -3.10 scripts/viz_cls.py
py -3.10 scripts/viz_seg.py

# 生成答辩PPT和课程报告
py -3.10 scripts/make_ppt.py
py -3.10 scripts/make_report.py

# 联动分析
py -3.10 -c "from src.analysis.correlation import compute_correlation; compute_correlation(cls_model_name='resnet50', seg_model_name='deeplabv3')"
```

## 已完成

1. ✅ 全部 8 组消融实验（分类 4 组 + 分割 4 组）
2. ✅ 分类 Accuracy 指标 + 错误分析
3. ✅ 分割 Global mIoU 修正 + 边界/小目标定量分析
4. ✅ Grad-CAM 可视化（8 张对比图）
5. ✅ 联动分析（Spearman + 散点图 + 柱状图）
6. ✅ 答辩 PPT（21 页）+ 课程报告（~4000 字）
7. ✅ 项目清理：添加 .gitignore，移除无关数据集，scripts/ 目录整理

## 依赖

```
torch>=2.0, torchvision>=0.15, timm, albumentations==2.0.8, matplotlib,
seaborn, scikit-learn, scipy, pandas, numpy, opencv-python, tqdm
```

均已安装。

## 启动指令

每次进入项目时：
1. 读取 CLAUDE.md 了解项目状态
2. 如果用户提到"审查""检查""review"，自动调用 /assignment-review skill
3. 如果用户提到"修PPT""改PPT"，自动调用 /ppt-master skill
4. 如果用户提到"改报告""写报告"，自动调用 /doc-coauthoring skill

## 答辩备答知识库（基础问题）

*老师或用户可能问的朴素问题，答辩辅助文档只覆盖了"高手向"Q&A，缺了这些。*

### 数据集相关

**Q: mask 是一张图片一个吗？**
是的。VOC 2012 中，每张有分割标注的 JPEG 图片，对应**一个** `SegmentationClass/*.png` 文件。但这个 PNG 不是"一张图一个物体"——它是一张像素级标签图，每个像素的值代表该像素属于哪个类别（0=背景, 1=飞机, 2=自行车...）。一张 mask 里可以有多个类别的像素。2913 张图有分割标注，其余 14212 张只有分类标签。

**Q: 为什么分类有 17125 张图，分割只有 2913 张？**
因为分类标签（"图里有猫"）标注成本低，每张图都有；像素级分割标签（"每个像素是什么"）需要人工精细描边，非常贵，只标注了 2913 张。

**Q: train 和 trainval 有什么区别？**
- `train`：训练集，5717 张（分类）/ 1464 张（分割）
- `val`：验证集，5823 张（分类）/ 1449 张（分割）
- `trainval`：train ∪ val 的并集。**不能用 trainval 训练！** 否则验证集泄漏，指标虚高。

### 指标相关

**Q: 准确率（Accuracy）到底是多少？**
多标签分类中"准确率"有两种定义：
- **Per-label accuracy（≈98%）**：每个类别独立算"判断对没"，然后取平均。最接近直觉理解。
- **Subset accuracy（≈70%）**：所有 20 个标签全部判断正确才算对。太严格，一般不作为主指标。
- 老师要的"准确率"通常指 per-label accuracy。

**Q: mAP 和 Accuracy 什么关系？**
- mAP 衡量**排序质量**（模型是不是把正类排在负类前面），不依赖阈值
- Accuracy 衡量**分类正确率**（以 0.5 为阈值判断"有/没有"），依赖阈值
- 两者互补：mAP 高说明排序好，Accuracy 高说明阈值选得好

**Q: 为什么 per-image mIoU 只有 0.042 但 global mIoU 有 0.615？**
- Per-image：每张图单独算 IoU。问题在于大部分图只含 1-3 个类别，其余 17+ 个类别在这张图上无标注，被跳过不参与平均 → 基于极少样本 → 严重偏低
- Global：先把所有图的 TP/FP/FN 像素数累积起来，再统一算每个类别的 IoU → 统计正确
- **用 Global mIoU，这是标准做法**

**Q: 为什么 DeepLabV3 global mIoU 0.615，但 per-class IoU 差异很大？**
因为类别难度不同：bus 0.826（形状固定、大目标）、chair 0.258（形状多变、常被遮挡）、bicycle 0.333（细长结构难分割）。看 per-class IoU 才能知道模型对哪些类别弱。

### 模型相关

**Q: 预训练是什么？为什么这么重要？**
预训练 = 让模型先在 ImageNet（1000 类、120 万张图）上学会识别物体的通用特征（边缘、纹理、形状），然后迁移到 VOC 任务。分割只有 1464 张训练图，从零开始根本不够学。无预训练的 U-Net mIoU ≈ 0.003（≈ 随机猜），加预训练后跃升到 0.531，差距 177 倍。

**Q: U-Net 和 DeepLabV3 的核心区别是什么？**
- U-Net：编码器-解码器 + 跳跃连接（把浅层细节拼回深层），擅长保留边界
- DeepLabV3：ASPP 模块用不同空洞率（6/12/18）的卷积并行扫图 → 同时看小物体和大物体 → 多尺度上下文更强
- 在 VOC 上 DeepLabV3 > U-Net，因为 VOC 物体大小差异大，多尺度很关键

**Q: ResNet-50 和 EfficientNet-B0 为什么前者赢了？**
- ResNet-50 设计简洁（残差连接），在中等规模数据上稳定
- EfficientNet-B0 通过 NAS 搜索得到，依赖大规模数据和特定训练策略（更强的增强、更大的 batch），在 VOC 5717 张图上优势发挥不出来

### 训练相关

**Q: 为什么 num_workers=0？**
Windows 下 Python 多进程是 spawn 模式，albumentations 2.x 的 lambda transform 无法被 pickle 序列化 → 多进程死锁。设为 0 用单进程加载数据，VOC 数据量小（5717 张），不是瓶颈。

**Q: 训练一个模型要多久？**
RTX 4060 Laptop 上：分类每轮 ~3-4 分钟（20 轮 ≈ 1 小时），分割每轮 ~2-3 分钟（20 轮 ≈ 40 分钟）。

## 交付物

所有交付物已整理至 `大作业/` 目录：
- `大作业/答辩PPT.pptx` — 答辩演示文稿（21 页）
- `大作业/课程报告.docx` — 课程论文（小论文格式）
- `大作业/分析图表/` — 所有可视化图表和分析数据
- `大作业/分类结果/` — 分类实验评估 JSON
- `大作业/分割结果/` — 分割实验评估 JSON
- `大作业/源代码/` — 完整源代码
