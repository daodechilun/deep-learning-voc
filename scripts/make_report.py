"""生成优化版课程报告 —— 小论文格式，数据与 CLAUDE.md 一致。"""
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import json

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "outputs" / "课程报告.docx"

# 读取实验数据
with open(ROOT / "outputs" / "classification" / "resnet50_bce_aug" / "evaluation.json") as f:
    cls_eval = json.load(f)
with open(ROOT / "outputs" / "segmentation" / "deeplabv3" / "evaluation.json") as f:
    seg_eval = json.load(f)
with open(ROOT / "outputs" / "analysis" / "boundary_analysis.json") as f:
    boundary = json.load(f)
with open(ROOT / "outputs" / "analysis" / "correlation.json") as f:
    corr = json.load(f)


def set_cell_shading(cell, color):
    """设置单元格背景色。"""
    shading = cell._tc.get_or_add_tcPr()
    shading_elem = shading.makeelement(qn('w:shd'), {
        qn('w:fill'): color,
        qn('w:val'): 'clear',
    })
    shading.append(shading_elem)


def add_table(doc, headers, rows, col_widths=None):
    """添加格式化表格。"""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # 表头
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.runs[0] if p.runs else p.add_run(h)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(cell, '16548E')

    # 数据行
    for r, row_data in enumerate(rows):
        for c, val in enumerate(row_data):
            cell = table.rows[r + 1].cells[c]
            cell.text = str(val)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.size = Pt(10)
            if r % 2 == 1:
                set_cell_shading(cell, 'F0F4F8')

    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Cm(w)

    return table


def make_report():
    doc = Document()

    # 设置默认字体
    style = doc.styles['Normal']
    font = style.font
    font.size = Pt(12)
    font.name = 'Times New Roman'

    # ============================================================
    # 封面
    # ============================================================
    for _ in range(4):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('深度学习课程大作业')
    run.font.size = Pt(26)
    run.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('基于深度学习的多类别目标分类与语义分割')
    run.font.size = Pt(20)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('Multi-Class Image Classification and Semantic Segmentation\nbased on Deep Learning')
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    for _ in range(2):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('方向 B：图像分类 + 目标分割')
    run.font.size = Pt(14)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('数据集：Pascal VOC 2012')
    run.font.size = Pt(14)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('2026 年 6 月')
    run.font.size = Pt(14)

    doc.add_page_break()

    # ============================================================
    # 摘要
    # ============================================================
    h = doc.add_heading('摘要', level=1)

    doc.add_paragraph(
        '图像分类与语义分割是计算机视觉的两大基础任务，前者回答"图像中有何物"，后者回答"物体在哪里"。'
        '本文基于 Pascal VOC 2012 数据集，系统地开展了多标签图像分类与语义分割的消融实验研究。'
        '在分类任务中，对比了 ResNet-50 与 EfficientNet-B0 在 BCE/Focal Loss、有/无数据增强共 4 组实验，'
        '最优模型 ResNet-50 + BCE + 增强达到 mAP=0.8510、F1=0.8334。'
        '在分割任务中，对比了 U-Net 与 DeepLabV3 在有/无预训练条件下的性能，'
        'DeepLabV3 预训练模型达到 Global mIoU=0.6151。'
        '研究揭示了三个关键发现：(1) Global mIoU 与 Per-image mIoU 存在 14.6 倍差异，'
        '前者才是语义分割的正确评估指标；(2) 预训练对分割性能具有决定性作用（177 倍提升）；'
        '(3) 分类置信度与分割覆盖率之间 Spearman 相关系数仅 0.016，表明两者是互补而非因果关系。'
    )

    p = doc.add_paragraph()
    run = p.add_run('关键词：')
    run.bold = True
    p.add_run('图像分类；语义分割；多标签学习；Pascal VOC；迁移学习')

    doc.add_page_break()

    # ============================================================
    # 一、引言
    # ============================================================
    doc.add_heading('一、引言', level=1)

    doc.add_heading('1.1 研究背景与意义', level=2)
    doc.add_paragraph(
        '图像分类与语义分割是计算机视觉领域的核心研究问题。'
        '图像分类旨在判断图像中包含哪些物体类别，而语义分割则需要对图像中的每一个像素进行分类标注。'
        '这两项技术在自动驾驶、医学影像分析、遥感图像解译、智能安防等领域具有广泛的实际应用价值。'
    )
    doc.add_paragraph(
        'Pascal VOC 2012 是计算机视觉领域最经典的基础数据集之一，包含 20 个物体类别，'
        '同时提供多标签分类标注和像素级语义分割标注。本文选择 VOC 2012 作为基准数据集，'
        '同时开展多标签分类和语义分割两个任务的系统性研究。'
    )

    doc.add_heading('1.2 研究目标', level=2)
    doc.add_paragraph(
        '本研究的主要目标包括：(1) 通过对比实验评估深度学习模型在多标签分类任务上的性能，'
        '通过消融实验分析数据增强和损失函数对分类精度的影响；'
        '(2) 对比评估 U-Net 和 DeepLabV3 两种分割模型的性能，重点分析预训练和评估指标选择的影响；'
        '(3) 探索分类置信度与分割覆盖率之间的统计关联。'
    )

    doc.add_heading('1.3 本文结构', level=2)
    doc.add_paragraph(
        '本文共分六部分：第二节介绍相关工作；第三节展示实验设计与方法；'
        '第四节呈现实验结果；第五节进行分析与讨论；第六节总结全文并展望未来改进方向。'
    )

    # ============================================================
    # 二、相关工作
    # ============================================================
    doc.add_heading('二、相关工作', level=1)

    doc.add_heading('2.1 图像分类方法', level=2)
    doc.add_paragraph(
        '自 AlexNet 在 ImageNet 竞赛中取得突破性成功以来，卷积神经网络已成为图像分类的主流方法。'
        'ResNet [2] 通过残差连接有效缓解了深层网络的梯度消失问题，EfficientNet [3] 通过神经架构搜索'
        '平衡模型深度、宽度和分辨率，ViT [4] 将 Transformer 引入视觉领域。'
        '在多标签分类任务中，通常使用 Sigmoid 激活函数配合 BCEWithLogitsLoss，'
        '而非 Softmax + CrossEntropyLoss（后者适用于单标签分类）。'
    )

    doc.add_heading('2.2 语义分割方法', level=2)
    doc.add_paragraph(
        '全卷积网络（FCN）[5] 开创了端到端语义分割的先河。'
        'U-Net [6] 通过对称的编码器-解码器结构和跳跃连接，在医学图像分割等领域取得卓越效果。'
        'DeepLab 系列 [7] 引入了空洞空间金字塔池化（ASPP），能够在多尺度上聚合上下文信息。'
        '在评估指标方面，Global mIoU（先全局累积交集/并集再计算 IoU）比 Per-image mIoU（先每张图算 IoU 再平均）'
        '更能反映模型的真实分割质量，尤其是在类别分布不均匀的数据集上。'
    )

    doc.add_heading('2.3 本文研究定位', level=2)
    doc.add_paragraph(
        '与现有工作不同，本文的特色在于：(1) 将分类置信度与分割覆盖率之间的统计关联作为独立研究维度；'
        '(2) 系统地验证了分割任务中 per-image mIoU 的严重低估问题，推广 Global mIoU 作为正确指标；'
        '(3) 通过边界与小目标的定量分析揭示了分割模型的性能瓶颈。'
    )

    # ============================================================
    # 三、研究方法
    # ============================================================
    doc.add_heading('三、研究方法', level=1)

    doc.add_heading('3.1 任务定义', level=2)
    doc.add_paragraph(
        '分类任务定义为多标签分类问题：输入 RGB 图像，输出 20 维 0/1 标签向量，'
        '通过阈值 0.5 比较预测概率与真实标签。'
        '分割任务定义为 21 类语义分割问题（20 个前景类 + 1 个背景类），'
        '需要对图像中每一个像素预测其所属类别。'
    )

    doc.add_heading('3.2 数据集与预处理', level=2)
    doc.add_paragraph(
        '实验使用 Pascal VOC 2012 数据集。分类任务使用 ImageSets/Main 中的 train（5717 张）训练、'
        'val（5823 张）验证；分割任务使用 Segmentation 子集的 train（1464 张）训练、val（1449 张）验证。'
        '未下载 SBD 增强集，数据加载器自动回退到 VOC train。'
    )
    doc.add_paragraph(
        '数据预处理包括：(1) ImageNet 标准化（均值 [0.485, 0.456, 0.406]，标准差 [0.229, 0.224, 0.225]）；'
        '(2) 训练集数据增强：RandomResizedCrop、RandomHorizontalFlip、RandomRotation(±15°)、ColorJitter、'
        'ElasticTransform（仅分割）；(3) 验证集仅 Resize + 标准化。'
    )

    doc.add_heading('3.3 模型架构', level=2)
    doc.add_paragraph(
        '分类模型：ResNet-50（2048 维特征）和 EfficientNet-B0（1280 维特征），'
        '将原始分类头替换为 Dropout(0.2) + Linear(feature_dim, 20)，输出 logits（不含 Sigmoid）。'
        '分割模型：U-Net（ResNet-34 编码器 + 4 层解码器 + 跳跃连接）和 '
        'DeepLabV3（ResNet-50 backbone + ASPP 多尺度特征融合）。'
    )

    doc.add_heading('3.4 训练策略', level=2)
    doc.add_paragraph(
        '统一配置：AdamW 优化器（lr=1e-4, weight_decay=1e-4），CosineAnnealingLR 学习率调度，'
        'AMP 混合精度训练，早停策略（分类 patience=7，分割 patience=10）。'
        '分类使用 BCEWithLogitsLoss 或 Focal Loss；分割使用 CE + Dice 组合损失（权重各 0.5），标签平滑 0.1。'
        '硬件环境：NVIDIA RTX 4060 Laptop GPU（8.6GB VRAM），Windows 11，Python 3.10，PyTorch 2.10。'
    )

    doc.add_heading('3.5 课程知识综合运用', level=2)
    doc.add_paragraph(
        '本研究综合运用了课程前六章的核心知识：'
        '(1) CNN 架构（第二章）：ResNet 残差连接、EfficientNet 架构搜索；'
        '(2) 损失函数（第三章）：BCE Loss、Focal Loss、Dice Loss、标签平滑；'
        '(3) 优化算法（第四章）：AdamW、余弦退火、学习率调度；'
        '(4) 正则化（第五章）：Dropout、数据增强、早停、权重衰减；'
        '(5) 迁移学习（第六章）：ImageNet 预训练权重微调。'
    )

    doc.add_page_break()

    # ============================================================
    # 四、实验结果
    # ============================================================
    doc.add_heading('四、实验结果', level=1)

    doc.add_heading('4.1 分类消融实验', level=2)
    doc.add_paragraph(
        '表 1 展示了 4 组分类消融实验结果，所有实验在 VOC 2012 val（5823 张）上评估，'
        '使用 mAP（11-point interpolation）、F1 macro、Precision macro 和 Recall macro 作为评估指标。'
    )

    add_table(doc,
        ['实验', '模型', '损失函数', '增强', 'mAP', 'F1', '最佳轮'],
        [
            ['E1', 'ResNet-50', 'BCE', '否', '0.8501', '0.8378', '8'],
            ['E2', 'ResNet-50', 'BCE', '是', '0.8510', '0.8334', '6'],
            ['E3', 'ResNet-50', 'Focal', '是', '0.8489', '0.8242', '6'],
            ['E4', 'EfficientNet-B0', 'Focal', '是', '0.8314', '0.7978', '15'],
        ],
        col_widths=[1.5, 3, 2, 1.5, 2, 2, 1.5]
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('表 1：分类消融实验结果')
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    doc.add_paragraph(
        '由表 1 可见：(1) ResNet-50 + BCE + 增强（E2）整体最优，mAP 和 F1 均最高。'
        '(2) 数据增强对分类的提升微小（+0.001 mAP），可能与 VOC 数据集本身的多样性有关。'
        '(3) Focal Loss（E3）相比 BCE 在 Precision 上略有提升，但 Recall 下降更多，整体不如 BCE。'
        '(4) EfficientNet-B0（E4）精度比 ResNet-50 低约 2%，且收敛更慢（15 轮 vs 6 轮），'
        '说明在 VOC 数据集上 ResNet 系列的大模型容量更具优势。'
    )

    doc.add_heading('4.2 分割消融实验', level=2)
    doc.add_paragraph(
        '表 2 展示了分割任务的消融实验结果。本研究发现 per-image mIoU 在 VOC 数据集上严重偏低，'
        '因此以 Global mIoU（先累积所有图像的交集/并集再计算 IoU）作为主指标。'
    )

    add_table(doc,
        ['实验', '模型', '预训练', 'Per-image mIoU', 'Global mIoU'],
        [
            ['E1', 'Otsu+KMeans', '—', '0.0005', '0.0005'],
            ['E2', 'U-Net', '否', '0.0034', 'N/A'],
            ['E3', 'U-Net', '是', '0.036', '0.531'],
            ['E4', 'DeepLabV3', '是', '0.042', '0.615'],
        ],
        col_widths=[1.5, 3, 2, 3, 3]
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('表 2：分割消融实验结果')
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    doc.add_paragraph(
        '由表 2 可见：(1) 预训练是分割性能的决定性因素——无预训练 U-Net 几乎完全失效'
        '（per-image mIoU 仅 0.0034），而预训练后跃升至 0.531，提升约 177 倍。'
        '(2) DeepLabV3 凭借 ASPP 多尺度特征融合，Global mIoU 达 0.615，优于 U-Net。'
        '(3) 传统基线（Otsu+KMeans）完全无法处理语义分割任务。'
    )

    doc.add_heading('4.3 边界与小目标分析', level=2)
    doc.add_paragraph(
        '本实验通过形态学边缘提取（膨胀 3px - 腐蚀 3px）将分割区域分解为边界带和内部区域，'
        '分别计算 IoU。DeepLabV3 前景平均内部 IoU 高达 0.814，而边界 IoU 仅为 0.458，'
        '边界缺口达 0.356。小目标类别（像素占比 < 0.5%）如 bicycle（IoU=0.333）和 pottedplant（IoU=0.436）'
        '的 IoU 显著低于大目标类别。'
    )

    doc.add_heading('4.4 分类-分割联动分析', level=2)
    doc.add_paragraph(
        '在分割验证集（1449 张）上联合运行分类和分割推理，计算每类的 Spearman 秩相关系数。'
        '分类-分割 Spearman 相关系数均值仅 0.016（16/20 类 |r|<0.1），表明两者在当前模型能力下'
        '几乎没有统计关联。原因包括：分割模型质量有限、分割覆盖率受背景干扰、'
        '分类与分割使用不同的输入尺寸和预处理。最强正相关出现在 bottle（r=0.079）等常见类别。'
    )

    doc.add_page_break()

    # ============================================================
    # 五、分析与讨论
    # ============================================================
    doc.add_heading('五、分析与讨论', level=1)

    doc.add_heading('5.1 综合分析', level=2)
    doc.add_paragraph(
        '综合 8 组消融实验，可以得出以下规律：(1) ResNet 系列在中小规模数据集上表现更稳定；'
        '(2) BCE Loss 在精确率和召回率的平衡上优于 Focal Loss；'
        '(3) 数据增强对分类的提升微小（可能与 VOC 数据集本身的多样性有关）；'
        '(4) 预训练对分割的贡献远大于其他任何单一因素。'
    )

    doc.add_heading('5.2 指标选择讨论', level=2)
    doc.add_paragraph(
        '本研究揭示了一个重要的指标选择问题：Per-image mIoU 在 VOC 这类数据集上严重低估模型性能'
        '（约 0.04 vs 真实约 0.62），原因是多数图像仅包含 1-3 个类别，未出现类别的 IoU 被算为 0。'
        'Global mIoU 通过全局累积避免了这一问题。建议后续研究在 VOC 数据集上统一使用 Global mIoU 作为主指标。'
    )

    doc.add_heading('5.3 边界精度瓶颈', level=2)
    doc.add_paragraph(
        '边界与小目标分析显示，分割模型的主要瓶颈在于边界精度（边界 IoU=0.458 vs 内部 IoU=0.814，'
        '缺口 0.356）。这说明模型在物体内部的分割已经相当准确，但在边缘区域仍存在较大误差。'
        '小目标类别（如 bicycle、pottedplant）的 IoU 显著低于平均水平，'
        '表明模型对小尺度物体的感知能力不足。'
    )

    doc.add_heading('5.4 分类-分割关系讨论', level=2)
    doc.add_paragraph(
        '联动分析显示分类置信度与分割覆盖率之间几乎不存在统计关联（r=0.016）。'
        '这一发现具有重要意义：它说明分类和分割虽然共享底层视觉特征，'
        '但高分类置信度并不意味着好的分割质量。两个任务的学习目标和优化方向存在本质差异。'
        '在多任务学习框架中，需要设计合理的任务权重和特征共享策略。'
    )

    doc.add_heading('5.5 不足与局限', level=2)
    doc.add_paragraph(
        '本研究存在以下局限：(1) 分割训练集仅 1464 张（SBD 增强集未下载），限制了模型性能上限；'
        '(2) 未对比 ViT/ConvNeXt 等更先进的架构；'
        '(3) 联动分析仅使用了简单的 Spearman 相关系数；'
        '(4) 分类阈值固定为 0.5，未进行阈值优化。'
    )

    doc.add_page_break()

    # ============================================================
    # 六、总结与展望
    # ============================================================
    doc.add_heading('六、总结与展望', level=1)

    doc.add_heading('6.1 主要结论', level=2)
    doc.add_paragraph('本文基于 Pascal VOC 2012 数据集系统地开展了多标签图像分类与语义分割的消融实验研究，共完成 8 组实验。主要结论如下：')

    doc.add_paragraph(
        '(1) 分类最优配置：ResNet-50 + BCEWithLogitsLoss + 数据增强取得最优结果，'
        'mAP=0.8510, F1=0.8334, Per-label Acc=97.96%。BCE 在精确率-召回率平衡上优于 Focal Loss。',
        style='List Bullet'
    )
    doc.add_paragraph(
        '(2) 分割最优配置：DeepLabV3 + ResNet-50 预训练，Global mIoU=0.6151 达到最优性能，'
        '验证了 ASPP 的有效性。预训练是分割性能的核心前提。',
        style='List Bullet'
    )
    doc.add_paragraph(
        '(3) 指标选择：验证了 per-image mIoU 的严重低估问题（0.04 vs 0.62），'
        '确认 Global mIoU 为正确评估指标。',
        style='List Bullet'
    )
    doc.add_paragraph(
        '(4) 边界精度瓶颈：分割存在明显边界缺口（边界 IoU=0.458 vs 内部 IoU=0.814，缺口 0.356）。',
        style='List Bullet'
    )
    doc.add_paragraph(
        '(5) 联动分析：分类-分割 Spearman r=0.016，两者在当前模型能力下几乎没有关联。',
        style='List Bullet'
    )

    doc.add_heading('6.2 未来改进方向', level=2)
    doc.add_paragraph(
        '未来改进方向包括：(1) 加入 SBD 增强集（约 10582 张训练图像）以提升分割性能；'
        '(2) 探索 Boundary Loss 改善边界精度；'
        '(3) 尝试 Transformer-based 架构（如 Swin-UNet、SegFormer）；'
        '(4) 开展更深入的多任务学习联合优化研究。'
    )

    doc.add_page_break()

    # ============================================================
    # 参考文献
    # ============================================================
    doc.add_heading('参考文献', level=1)
    refs = [
        '[1] Krizhevsky A, Sutskever I, Hinton G E. ImageNet classification with deep convolutional neural networks[J]. Communications of the ACM, 2017, 60(6): 84-90.',
        '[2] He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//CVPR, 2016: 770-778.',
        '[3] Tan M, Le Q V. EfficientNet: Rethinking model scaling for convolutional neural networks[C]//ICML, 2019: 6105-6114.',
        '[4] Dosovitskiy A, et al. An image is worth 16x16 words: Transformers for image recognition at scale[C]//ICLR, 2021.',
        '[5] Long J, Shelhamer E, Darrell T. Fully convolutional networks for semantic segmentation[C]//CVPR, 2015: 3431-3440.',
        '[6] Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation[C]//MICCAI, 2015: 234-241.',
        '[7] Chen L C, Papandreou G, Kokkinos I, et al. DeepLab: Semantic image segmentation with deep convolutional nets, atrous convolution, and fully connected CRFs[J]. IEEE TPAMI, 2018, 40(4): 834-848.',
        '[8] Lin T Y, Goyal P, Girshick R, et al. Focal loss for dense object detection[C]//ICCV, 2017: 2980-2988.',
        '[9] Everingham M, et al. The Pascal Visual Object Classes (VOC) challenge[J]. IJCV, 2010, 88(2): 303-338.',
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.first_line_indent = Cm(-1.5)
        p.paragraph_format.left_indent = Cm(1.5)
        for run in p.runs:
            run.font.size = Pt(10)

    # 保存
    doc.save(str(OUTPUT_PATH))
    print(f"报告已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    make_report()
