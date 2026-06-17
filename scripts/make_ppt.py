"""生成答辩 PPT —— 与 HTML 版本一致的布局和比例。

比例规则（PPTX 尺寸 13.333" x 7.5"）:
- 标题字号：~5% 页面高度 = 28-32pt
- 正文字号：~2.5-3% = 16-20pt
- KPI数字：~8-10% = 48-60pt
- 单张图片：宽度 ≤ 60% = 8"，高度 ≤ 55% = 4.125"
- 两张并排：每张 45% = 6"，中间 5% = 0.67" 间距
- 页面四周留白：8% = 1.067"
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ============================================================
# 配置
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"
PPT_PATH = OUTPUT_DIR / "答辩PPT.pptx"

# PPTX 尺寸
W = 13.333  # inches
H = 7.5

# 比例常数（与 HTML 一致）
MARGIN = 0.8        # 8% of W ≈ 1.067", 用 0.8" 保持紧凑
TOP_MARGIN = 0.6    # 顶部留白
CONTENT_W = W - 2 * MARGIN  # 可用宽度 ~11.7"

# 字号（pt）—— 与 HTML vw/vh 比例对应
FONT_TITLE = 32     # 页面高度 4.3% → h-xl 级别
FONT_SUBTITLE = 24  # 页面高度 3.2% → h-md 级别
FONT_BODY = 18      # 页面高度 2.4% → body 级别
FONT_BODY_SM = 15   # 页面高度 2% → body-sm 级别
FONT_META = 13      # meta 级别
FONT_KPI = 48       # 页面高度 6.4% → num-mega 级别
FONT_KPI_MID = 36   # 页面高度 4.8% → num-mid 级别

# 图片比例
IMG_SINGLE_W = 8.0   # 60% of 13.333
IMG_SINGLE_H = 4.1   # 55% of 7.5
IMG_DUAL_W = 6.0     # 45% of 13.333
IMG_DUAL_H = 3.6     # 48% of 7.5
IMG_GAP = 0.67       # 5% of 13.333

# 颜色
C_BG = RGBColor(0xFF, 0xFF, 0xFF)
C_DARK = RGBColor(0x1A, 0x1A, 0x2E)
C_ACCENT = RGBColor(0x00, 0x2F, 0xA7)  # 与 HTML --accent 一致
C_TEXT = RGBColor(0x22, 0x22, 0x22)
C_TEXT_LIGHT = RGBColor(0x66, 0x66, 0x66)
C_LIGHT = RGBColor(0xF0, 0xF0, 0xEE)   # 与 HTML --grey-1 一致
C_RED = RGBColor(0xE7, 0x4C, 0x3C)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def add_slide(prs, layout_idx=6):
    layout = prs.slide_layouts[layout_idx]
    return prs.slides.add_slide(layout)


def add_bg(slide, color=C_BG):
    """设置幻灯片背景色。"""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(slide, left, top, width, height, text, size=FONT_BODY,
             color=C_TEXT, bold=False, align=PP_ALIGN.LEFT, opacity=None):
    """添加文本框。"""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.alignment = align
    if opacity:
        p.font.color.brightness = 1 - opacity
    return tf


def add_kicker(slide, text, top=TOP_MARGIN, accent=False):
    """添加 kicker 标签（页面左上角小标签）。"""
    color = C_ACCENT if accent else C_TEXT_LIGHT
    txBox = slide.shapes.add_textbox(Inches(MARGIN), Inches(top), Inches(6), Inches(0.4))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(FONT_META)
    p.font.color.rgb = color
    p.font.bold = accent
    return tf


def add_title(slide, text, top=None, size=FONT_TITLE):
    """添加页面标题（大字）。"""
    if top is None:
        top = TOP_MARGIN + 0.5
    txBox = slide.shapes.add_textbox(Inches(MARGIN), Inches(top), Inches(CONTENT_W), Inches(0.8))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = C_DARK
    p.font.weight = 200
    return tf


def add_body(slide, text, left, top, width, height, size=FONT_BODY, color=C_TEXT, bold=False):
    """添加正文文本。"""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    return tf


def add_bullet_list(slide, left, top, width, height, items, size=FONT_BODY, color=C_TEXT):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"• {item}"
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(4)
    return tf


def add_image(slide, img_path, left, top, width=None, height=None):
    if not Path(img_path).exists():
        add_text(slide, left, top, width or 4, height or 2,
                 f"[图片缺失: {Path(img_path).name}]", size=14, color=C_RED)
        return
    kwargs = {"left": Inches(left), "top": Inches(top)}
    if width:
        kwargs["width"] = Inches(width)
    if height:
        kwargs["height"] = Inches(height)
    slide.shapes.add_picture(str(img_path), **kwargs)


def add_table(slide, left, top, width, height, data, col_widths=None):
    rows, cols = len(data), len(data[0])
    table_shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)
    for r, row_data in enumerate(data):
        for c, val in enumerate(row_data):
            cell = table.cell(r, c)
            cell.text = str(val)
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(FONT_BODY_SM)
            p.font.color.rgb = C_TEXT
            p.alignment = PP_ALIGN.CENTER
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if r == 0:
                p.font.bold = True
                p.font.color.rgb = C_WHITE
                cell.fill.solid()
                cell.fill.fore_color.rgb = C_ACCENT
            elif r % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = C_LIGHT
    return table


def add_kpi(slide, value, label, left, top, accent=True):
    """添加 KPI 数字 + 标签。"""
    color = C_ACCENT if accent else C_DARK
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(3), Inches(0.8))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = str(value)
    p.font.size = Pt(FONT_KPI)
    p.font.color.rgb = color
    p.font.bold = True
    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.size = Pt(FONT_BODY_SM)
    p2.font.color.rgb = C_TEXT_LIGHT
    return tf


# ============================================================
# 主函数
# ============================================================
def make_ppt():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    # ============ Slide 1: 封面（深色背景）============
    slide = add_slide(prs)
    add_bg(slide, C_DARK)
    add_text(slide, MARGIN, 2.0, CONTENT_W, 1.2,
             "多类别目标分类与语义分割",
             size=42, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, MARGIN, 3.5, CONTENT_W, 0.6,
             "基于深度学习的消融实验与联动分析 · Pascal VOC 2012",
             size=22, color=RGBColor(0xA0, 0xC0, 0xE0), align=PP_ALIGN.CENTER)
    add_text(slide, MARGIN, 5.0, CONTENT_W, 0.4,
             "深度学习大作业 · 2026 年 6 月",
             size=16, color=RGBColor(0x80, 0xA0, 0xC0), align=PP_ALIGN.CENTER)
    # 底部 KPI
    kpi_y = 5.8
    kpi_w = 3.5
    for i, (val, label) in enumerate([
        ("0.851", "分类 mAP"), ("0.615", "分割 Global mIoU"), ("8", "消融实验组")
    ]):
        x = MARGIN + i * kpi_w
        add_kpi(slide, val, label, x, kpi_y)

    # ============ Slide 2: 目录 ============
    slide = add_slide(prs)
    add_kicker(slide, "目录")
    toc_items = [
        ("01", "研究背景与方法", "任务定义 · 数据集 · 模型架构"),
        ("02", "分类消融实验", "ResNet-50 · EfficientNet-B0 · BCE · Focal"),
        ("03", "分割消融实验", "U-Net · DeepLabV3 · 预训练对比"),
        ("04", "三个核心发现", "Global mIoU · 预训练关键性 · 联动分析"),
        ("05", "边界分析 · Grad-CAM · 结论", "小目标 · 边界精度 · 改进方向"),
    ]
    y = TOP_MARGIN + 1.0
    for num, title, desc in toc_items:
        txBox = slide.shapes.add_textbox(Inches(MARGIN), Inches(y), Inches(1.5), Inches(0.6))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = num
        p.font.size = Pt(FONT_KPI)
        p.font.color.rgb = C_ACCENT
        p.font.bold = True
        add_text(slide, MARGIN + 1.8, y, 8, 0.35, title, size=FONT_SUBTITLE, color=C_DARK)
        add_text(slide, MARGIN + 1.8, y + 0.35, 8, 0.3, desc, size=FONT_BODY_SM, color=C_TEXT_LIGHT)
        y += 1.1

    # ============ Slide 3: 研究背景 ============
    slide = add_slide(prs)
    add_kicker(slide, "01 · 研究背景", accent=True)
    add_title(slide, "分类与分割共享视觉特征")
    y = TOP_MARGIN + 1.5
    add_bullet_list(slide, MARGIN, y, 5.5, 4.5, [
        "方向 B：多类别目标分类 + 语义分割",
        "数据集：Pascal VOC 2012（17,125 张）",
        "分类：20 类多标签（Sigmoid + BCE）",
        "分割：21 类语义分割（含背景）",
        "消融设计：分类 4 组 + 分割 4 组",
        "联动分析：分类置信度 vs 分割覆盖率",
    ], size=FONT_BODY)
    # 右侧卡片
    card_x = 7.5
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(card_x), Inches(y), Inches(5), Inches(4.5)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = C_LIGHT
    card.line.fill.background()
    add_text(slide, card_x + 0.3, y + 0.2, 4.4, 0.4, "研究框架", size=FONT_BODY, color=C_ACCENT, bold=True)
    add_bullet_list(slide, card_x + 0.3, y + 0.7, 4.4, 3.5, [
        "分类：ResNet-50 / EfficientNet-B0 / ViT-B/16",
        "损失：BCE / Focal Loss",
        "增强：有 / 无 消融",
        "",
        "分割：U-Net (ResNet-34) / DeepLabV3 (ResNet-50)",
        "预训练：有 / 无 消融",
        "",
        "指标：mAP, P/R/F1, Global mIoU, Dice",
    ], size=FONT_BODY_SM)

    # ============ Slide 4: 数据集 ============
    slide = add_slide(prs)
    add_kicker(slide, "01 · 数据集", accent=True)
    add_title(slide, "Pascal VOC 2012")
    y = TOP_MARGIN + 1.5
    add_bullet_list(slide, MARGIN, y, 5.5, 4, [
        "JPEGImages: 17,125 张",
        "SegmentationClass: 2,913 个 mask",
        "分类: train (5,717) / val (5,823)",
        "分割: train (1,464) / val (1,449)",
        "无 SBD 增强集（自动回退）",
    ], size=FONT_BODY)
    # 右侧增强表格
    add_text(slide, 7.5, y, 5, 0.4, "数据增强策略", size=FONT_BODY, color=C_ACCENT, bold=True)
    add_table(slide, 7.5, y + 0.6, 5, 3.5, [
        ["增强方法", "分类", "分割"],
        ["RandomResizedCrop", "✅", "✅"],
        ["HorizontalFlip", "✅", "✅"],
        ["RandomRotation", "±15°", "±15°"],
        ["ColorJitter", "✅", "✅"],
        ["ElasticTransform", "—", "✅"],
        ["ImageNet Normalize", "✅", "✅"],
    ], col_widths=[2.2, 1.3, 1.3])

    # ============ Slide 5: 分类模型 ============
    slide = add_slide(prs)
    add_kicker(slide, "02 · 分类模型", accent=True)
    add_title(slide, "ResNet-50 + BCE 最优")
    add_text(slide, MARGIN, TOP_MARGIN + 1.2, CONTENT_W, 0.4,
             "多标签分类：logits → BCEWithLogitsLoss → sigmoid 阈值 0.5",
             size=FONT_BODY_SM, color=C_TEXT_LIGHT)
    add_table(slide, MARGIN, TOP_MARGIN + 1.8, CONTENT_W, 2.8, [
        ["实验", "模型", "损失", "增强", "mAP", "F1", "最佳轮"],
        ["E1", "ResNet-50", "BCE", "❌", "0.8501", "0.8378", "8"],
        ["E2", "ResNet-50", "BCE", "✅", "0.8510", "0.8334", "6"],
        ["E3", "ResNet-50", "Focal", "✅", "0.8489", "0.8242", "6"],
        ["E4", "EfficientNet-B0", "Focal", "✅", "0.8314", "0.7978", "15"],
    ], col_widths=[0.8, 2.2, 1.2, 1, 1.5, 1.5, 1.2])
    add_bullet_list(slide, MARGIN, 5.2, CONTENT_W, 1.5, [
        "结论：ResNet-50 + BCE 最优 (mAP=0.851)",
        "数据增强和 Focal Loss 对 VOC 分类提升微小",
        "EfficientNet-B0 精度差 ~2%",
    ], size=FONT_BODY_SM, color=C_ACCENT)

    # ============ Slide 6: 分类 AP 柱状图 ============
    slide = add_slide(prs)
    add_kicker(slide, "02 · 分类消融", accent=True)
    add_title(slide, "各类 AP 柱状图")
    img_top = TOP_MARGIN + 1.5
    img_w = min(IMG_SINGLE_W, CONTENT_W)
    add_image(slide, ANALYSIS_DIR / "cls_per_class_ap.png",
              MARGIN + (CONTENT_W - img_w) / 2, img_top, width=img_w)

    # ============ Slide 7: 分类训练曲线 ============
    slide = add_slide(prs)
    add_kicker(slide, "02 · 分类消融", accent=True)
    add_title(slide, "训练曲线")
    add_image(slide, ANALYSIS_DIR / "cls_training_curves.png",
              MARGIN + (CONTENT_W - img_w) / 2, img_top, width=img_w)

    # ============ Slide 8: PR 曲线 ============
    slide = add_slide(prs)
    add_kicker(slide, "02 · 分类消融", accent=True)
    add_title(slide, "PR 曲线（20 类）")
    pr_candidates = list(ANALYSIS_DIR.glob("*pr*.png")) + list(ANALYSIS_DIR.glob("*PR*.png"))
    if not pr_candidates:
        pr_candidates = list((OUTPUT_DIR / "classification").glob("**/*pr*.png"))
    if pr_candidates:
        add_image(slide, pr_candidates[0], MARGIN, img_top, width=CONTENT_W)
    else:
        add_text(slide, MARGIN, 3.5, CONTENT_W, 1,
                 "PR 曲线图需运行可视化脚本生成", size=18, color=C_RED, align=PP_ALIGN.CENTER)

    # ============ Slide 9: 分割模型 ============
    slide = add_slide(prs)
    add_kicker(slide, "03 · 分割模型", accent=True)
    add_title(slide, "DeepLabV3 + 预训练 = 0.615")
    add_text(slide, MARGIN, TOP_MARGIN + 1.2, CONTENT_W, 0.4,
             "语义分割：Dice Loss + CrossEntropyLoss，标签平滑 0.1，Global mIoU 为主指标",
             size=FONT_BODY_SM, color=C_TEXT_LIGHT)
    add_table(slide, MARGIN, TOP_MARGIN + 1.8, CONTENT_W, 2.5, [
        ["实验", "模型", "预训练", "Per-image mIoU", "Global mIoU"],
        ["E1", "Otsu+KMeans", "—", "0.0005", "0.0005"],
        ["E2", "U-Net", "❌", "0.0034", "N/A"],
        ["E3", "U-Net", "✅", "0.036", "0.531"],
        ["E4", "DeepLabV3", "✅", "0.042", "0.615"],
    ], col_widths=[0.8, 2.5, 1.5, 2.5, 2.5])
    add_bullet_list(slide, MARGIN, 5.0, CONTENT_W, 2, [
        "关键发现：Per-image mIoU 严重偏低",
        "Global mIoU（先累积再算）才是正确指标！",
        "预训练至关重要：0.003 → 0.531（177 倍提升）",
        "DeepLabV3 > U-Net（ASPP 多尺度特征融合）",
    ], size=FONT_BODY_SM, color=C_ACCENT)

    # ============ Slide 10: 分割 IoU 柱状图 ============
    slide = add_slide(prs)
    add_kicker(slide, "03 · 分割消融", accent=True)
    add_title(slide, "各类 IoU 柱状图")
    add_image(slide, ANALYSIS_DIR / "seg_per_class_iou.png",
              MARGIN + (CONTENT_W - img_w) / 2, img_top, width=img_w)

    # ============ Slide 11: 分割训练曲线 ============
    slide = add_slide(prs)
    add_kicker(slide, "03 · 分割消融", accent=True)
    add_title(slide, "训练曲线")
    add_image(slide, ANALYSIS_DIR / "seg_training_curves.png",
              MARGIN + (CONTENT_W - img_w) / 2, img_top, width=img_w)

    # ============ Slide 12: 核心发现 1 - Global mIoU ============
    slide = add_slide(prs)
    add_kicker(slide, "04 · 核心发现", accent=True)
    add_title(slide, "Global mIoU 才是正确指标")
    y = TOP_MARGIN + 1.5
    add_bullet_list(slide, MARGIN, y, 5.5, 5, [
        "Per-image mIoU: 每张图算 IoU → 平均",
        "  → 多数图片不含多数类别",
        "  → 大量 0 值拉低均值",
        "  → DeepLabV3 仅 0.042",
        "",
        "Global mIoU: 全局累积 TP/FP/FN → 算 IoU",
        "  → 反映真实分割质量",
        "  → DeepLabV3 达 0.615",
        "",
        "差异：0.042 vs 0.615（14.6 倍！）",
    ], size=FONT_BODY)
    # 右侧表格
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(7.5), Inches(y), Inches(5), Inches(4.5)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = C_LIGHT
    card.line.fill.background()
    add_text(slide, 7.8, y + 0.2, 4.4, 0.4, "DeepLabV3 评估结果", size=FONT_BODY, color=C_ACCENT, bold=True)
    add_table(slide, 7.8, y + 0.8, 4.4, 2.5, [
        ["指标", "值", "说明"],
        ["Per-image mIoU", "0.042", "严重偏低"],
        ["Global mIoU", "0.615", "真实水平"],
        ["背景 IoU", "0.898", "最高"],
        ["chair IoU", "0.258", "最低前景类"],
    ], col_widths=[1.8, 1, 1.6])

    # ============ Slide 13: 核心发现 2 - 预训练 ============
    slide = add_slide(prs)
    add_kicker(slide, "04 · 核心发现", accent=True)
    add_title(slide, "预训练是决定性因素")
    y = TOP_MARGIN + 1.5
    add_bullet_list(slide, MARGIN, y, 5.5, 5, [
        "U-Net 无预训练：Global mIoU ≈ 0.003",
        "  → 几乎完全学不会语义分割",
        "  → 1464 张训练图不足以从头训练",
        "",
        "U-Net 有预训练：Global mIoU = 0.531",
        "  → ImageNet 特征迁移效果显著",
        "  → 177 倍提升！",
        "",
        "原因：编码器已在 ImageNet 学到",
        "通用视觉特征（边缘、纹理、形状）",
    ], size=FONT_BODY)
    # 右侧对比表
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(7.5), Inches(y), Inches(5), Inches(4.5)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = C_LIGHT
    card.line.fill.background()
    add_text(slide, 7.8, y + 0.2, 4.4, 0.4, "U-Net 预训练对比", size=FONT_BODY, color=C_ACCENT, bold=True)
    add_table(slide, 7.8, y + 0.8, 4.4, 2, [
        ["配置", "Global mIoU", "提升"],
        ["无预训练", "0.003", "基线"],
        ["有预训练", "0.531", "×177"],
        ["DeepLabV3 预训练", "0.615", "×205"],
    ], col_widths=[2, 1.2, 1.2])

    # ============ Slide 14: 边界/小目标分析 ============
    slide = add_slide(prs)
    add_kicker(slide, "04 · 边界分析", accent=True)
    add_title(slide, "边界精度是主要瓶颈")
    add_image(slide, ANALYSIS_DIR / "seg_boundary_smallobj_analysis.png",
              MARGIN, img_top, width=CONTENT_W)
    # 底部 KPI
    kpi_y2 = 5.8
    for i, (label, val, clr) in enumerate([
        ("边界 IoU", "0.458", C_RED), ("内部 IoU", "0.814", C_ACCENT), ("边界缺口", "0.356", RGBColor(0xFF, 0xD5, 0x00))
    ]):
        x = MARGIN + i * 3.5
        add_text(slide, x, kpi_y2, 3, 0.3, label, size=FONT_META, color=C_TEXT_LIGHT, align=PP_ALIGN.CENTER)
        add_text(slide, x, kpi_y2 + 0.3, 3, 0.5, val, size=FONT_KPI_MID, color=clr, bold=True, align=PP_ALIGN.CENTER)

    # ============ Slide 15: Grad-CAM ============
    slide = add_slide(prs)
    add_bg(slide, C_DARK)
    add_kicker(slide, "04 · Grad-CAM")
    add_title(slide, "分类与分割共享视觉特征")
    gradcam_path = ANALYSIS_DIR / "gradcam" / "gradcam_samples.png"
    add_image(slide, gradcam_path, MARGIN, img_top, width=CONTENT_W)

    # ============ Slide 16: 联动分析（左右并排）============
    slide = add_slide(prs)
    add_kicker(slide, "04 · 核心发现", accent=True)
    add_title(slide, "分类-分割联动分析")
    # 左侧散点图
    img_top2 = TOP_MARGIN + 1.5
    add_image(slide, ANALYSIS_DIR / "correlation_scatter.png",
              MARGIN, img_top2, width=IMG_DUAL_W)
    add_text(slide, MARGIN, img_top2 + IMG_DUAL_H + 0.1, IMG_DUAL_W, 0.3,
             "分类置信度 vs 分割覆盖率", size=FONT_META, color=C_TEXT_LIGHT, align=PP_ALIGN.CENTER)
    # 右侧柱状图
    right_x = MARGIN + IMG_DUAL_W + IMG_GAP
    add_image(slide, ANALYSIS_DIR / "correlation_bar.png",
              right_x, img_top2, width=IMG_DUAL_W)
    add_text(slide, right_x, img_top2 + IMG_DUAL_H + 0.1, IMG_DUAL_W, 0.3,
             "各类 Spearman 相关系数", size=FONT_META, color=C_TEXT_LIGHT, align=PP_ALIGN.CENTER)
    # 底部结论
    add_text(slide, MARGIN, 6.3, CONTENT_W, 0.4,
             "Spearman r ≈ 0.016（15类平均，5类因无预测排除）· 极弱相关 · 分类与分割是互补而非因果关系",
             size=FONT_BODY, color=C_ACCENT, align=PP_ALIGN.CENTER)

    # ============ Slide 17: 消融总结 ============
    slide = add_slide(prs)
    add_kicker(slide, "05 · 总结", accent=True)
    add_title(slide, "8 组实验 · 3 个核心结论")
    y = TOP_MARGIN + 1.5
    # 左侧分类
    add_text(slide, MARGIN, y, 5, 0.4, "分类消融", size=FONT_BODY, color=C_ACCENT, bold=True)
    add_table(slide, MARGIN, y + 0.5, 5, 2.2, [
        ["变量", "对比", "结论"],
        ["损失函数", "BCE vs Focal", "BCE 略优"],
        ["数据增强", "有 vs 无", "提升微小"],
        ["模型架构", "ResNet vs EffNet", "ResNet 更好"],
    ], col_widths=[1.3, 1.8, 1.9])
    # 右侧分割
    add_text(slide, 7.5, y, 5, 0.4, "分割消融", size=FONT_BODY, color=C_ACCENT, bold=True)
    add_table(slide, 7.5, y + 0.5, 5, 2.2, [
        ["变量", "对比", "结论"],
        ["预训练", "有 vs 无", "177 倍提升！"],
        ["模型架构", "U-Net vs DeepLabV3", "DeepLabV3 更好"],
        ["训练数据", "VOC vs VOC+SBD", "未下载 SBD"],
    ], col_widths=[1.3, 1.8, 1.9])
    # 底部结论
    add_bullet_list(slide, MARGIN, 4.5, CONTENT_W, 2.5, [
        "1. 预训练是分割任务的决定性因素（无预训练几乎学不会）",
        "2. Global mIoU 是唯一正确的分割评估指标",
        "3. 分类与分割是互补关系，非因果关系",
        "4. 边界精度和小目标检测仍是主要瓶颈",
    ], size=FONT_BODY)

    # ============ Slide 18: 改进方向 ============
    slide = add_slide(prs)
    add_kicker(slide, "05 · 改进方向", accent=True)
    add_title(slide, "1464 张训练图远远不够")
    y = TOP_MARGIN + 1.5
    add_bullet_list(slide, MARGIN, y, 5.5, 5, [
        "数据层面：",
        "  • 加入 SBD 增强集（~10K 张）",
        "  • 更强的数据增强（Mixup, CutMix）",
        "  • 类别平衡采样",
        "",
        "模型层面：",
        "  • 训练 ViT-B/16 分类模型",
        "  • 尝试 SegFormer、Mask2Former",
        "  • 多尺度特征融合优化",
    ], size=FONT_BODY)
    add_bullet_list(slide, 7.5, y, 5, 5, [
        "训练策略：",
        "  • 学习率 warmup + 余弦退火",
        "  • 更长训练周期（100+ epochs）",
        "  • 模型集成（多模型投票）",
        "",
        "评估优化：",
        "  • 边界感知损失（Boundary Loss）",
        "  • 小目标加权 Dice Loss",
        "  • CRF 后处理优化边界",
    ], size=FONT_BODY)

    # ============ Slide 19: 技术实现 ============
    slide = add_slide(prs)
    add_kicker(slide, "附录", accent=True)
    add_title(slide, "技术实现要点")
    y = TOP_MARGIN + 1.5
    add_bullet_list(slide, MARGIN, y, 5.5, 5, [
        "环境：Python 3.10 + PyTorch 2.10 + CUDA",
        "GPU：RTX 4060 Laptop (8.6GB VRAM)",
        "混合精度训练（AMP）",
        "断点续训 + 每轮增量保存",
        "早停策略（patience=7/10）",
        "AdamW + CosineAnnealingLR",
    ], size=FONT_BODY)
    add_bullet_list(slide, 7.5, y, 5, 5, [
        "代码结构：",
        "  src/classification/ — 分类模块",
        "  src/segmentation/ — 分割模块",
        "  src/analysis/ — 联动分析",
        "  src/utils/ — 配置与指标",
        "",
        "已修复 Bug：",
        "  • O(N²) 数据加载优化",
        "  • U-Net 通道数不匹配",
        "  • albumentations 2.0.8 API 适配",
    ], size=FONT_BODY)

    # ============ Slide 20: 致谢 ============
    slide = add_slide(prs)
    add_bg(slide, C_DARK)
    add_text(slide, MARGIN, 2.5, CONTENT_W, 1,
             "谢谢！", size=52, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, MARGIN, 4.0, CONTENT_W, 0.6,
             "欢迎提问与指导", size=28, color=RGBColor(0xA0, 0xC0, 0xE0), align=PP_ALIGN.CENTER)

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPT_PATH))
    print(f"PPT saved: {PPT_PATH}")
    print(f"Total slides: {len(prs.slides)}")


if __name__ == "__main__":
    make_ppt()
