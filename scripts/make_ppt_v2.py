"""答辩 PPT v2 —— 瑞士国际主义风格：大标题、强对比、大量留白、图表为主。"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
import json

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
ANALYSIS = OUTPUT_DIR / "analysis"
PPT_PATH = OUTPUT_DIR / "答辩PPT.pptx"

# ============================================================
# 瑞士国际主义配色
# ============================================================
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x1A, 0x1A, 0x1A)
DEEP_BLUE = RGBColor(0x0A, 0x1F, 0x44)
MID_BLUE = RGBColor(0x16, 0x54, 0x8E)
LEMON = RGBColor(0xFF, 0xD6, 0x00)
ORANGE = RGBColor(0xFF, 0x6B, 0x00)
LIGHT_GRAY = RGBColor(0xF5, 0xF5, 0xF5)
GRAY = RGBColor(0x99, 0x99, 0x99)
DARK_GRAY = RGBColor(0x44, 0x44, 0x44)

# 字体
FONT_TITLE = "Arial Black"
FONT_BODY = "Arial"
FONT_MONO = "Consolas"


def add_blank_slide(prs):
    """添加完全空白的幻灯片。"""
    layout = prs.slide_layouts[6]  # blank
    return prs.slides.add_slide(layout)


def add_rect(slide, left, top, width, height, fill_color, line_color=None):
    """添加矩形。"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    return shape


def add_text(slide, left, top, width, height, text, size=14, color=BLACK,
             bold=False, font=FONT_BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """添加文本框。"""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font
    p.alignment = align
    return tf


def add_multiline(slide, left, top, width, height, lines, size=14, color=BLACK,
                  font=FONT_BODY, line_spacing=1.3, bold_first=False):
    """添加多行文本，每行一个 paragraph。"""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.name = font
        p.space_after = Pt(size * 0.4)
        if bold_first and i == 0:
            p.font.bold = True
    return tf


def add_number_callout(slide, left, top, number, label, num_color=DEEP_BLUE, label_color=DARK_GRAY):
    """添加大数字标注。"""
    add_text(slide, left, top, 3, 0.8, number, size=48, color=num_color,
             bold=True, font=FONT_MONO, align=PP_ALIGN.LEFT)
    add_text(slide, left, top + 0.7, 3, 0.4, label, size=13, color=label_color,
             font=FONT_BODY, align=PP_ALIGN.LEFT)


def add_image(slide, img_path, left, top, width=None, height=None):
    """添加图片。"""
    if not Path(img_path).exists():
        add_text(slide, left, top, 3, 1, f"[Missing: {Path(img_path).name}]",
                 size=12, color=RGBColor(0xFF, 0x00, 0x00))
        return
    kwargs = {"left": Inches(left), "top": Inches(top)}
    if width:
        kwargs["width"] = Inches(width)
    if height:
        kwargs["height"] = Inches(height)
    slide.shapes.add_picture(str(img_path), **kwargs)


def add_accent_bar(slide, top, color=LEMON):
    """添加顶部装饰条。"""
    add_rect(slide, 0, top, 13.333, 0.06, color)


def add_page_number(slide, num, total):
    """添加页码。"""
    add_text(slide, 12.2, 7.0, 1, 0.4, f"{num}/{total}", size=10, color=GRAY,
             font=FONT_MONO, align=PP_ALIGN.RIGHT)


# ============================================================
# 主函数
# ============================================================
def make_ppt():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    TOTAL = 14

    # ================================================================
    # Slide 1: 封面
    # ================================================================
    slide = add_blank_slide(prs)
    # 左侧深蓝色块
    add_rect(slide, 0, 0, 5.5, 7.5, DEEP_BLUE)
    # 黄色装饰条
    add_rect(slide, 5.5, 0, 0.08, 7.5, LEMON)

    # 左侧标题
    add_text(slide, 0.8, 1.5, 4.2, 1.5,
             "多类别目标分类\n与语义分割",
             size=36, color=WHITE, bold=True, font=FONT_TITLE)
    add_text(slide, 0.8, 3.3, 4.2, 0.5,
             "Pascal VOC 2012 消融实验",
             size=16, color=LEMON, font=FONT_BODY)
    add_text(slide, 0.8, 4.0, 4.2, 0.5,
             "方向 B：图像分类 + 语义分割",
             size=13, color=RGBColor(0xA0, 0xB0, 0xC0), font=FONT_BODY)

    # 右侧关键数字
    add_number_callout(slide, 6.5, 1.5, "0.851", "分类 mAP (ResNet-50)")
    add_number_callout(slide, 6.5, 3.0, "0.615", "分割 Global mIoU (DeepLabV3)")
    add_number_callout(slide, 6.5, 4.5, "8", "消融实验组")

    add_text(slide, 6.5, 6.5, 6, 0.5, "深度学习大作业  ·  2026 年 6 月",
             size=12, color=GRAY, font=FONT_BODY)
    add_page_number(slide, 1, TOTAL)

    # ================================================================
    # Slide 2: 目录
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 10, 0.7, "目录", size=32, color=WHITE, bold=True, font=FONT_TITLE)

    chapters = [
        ("01", "研究背景与方法", "任务定义 · 数据集 · 模型架构"),
        ("02", "分类消融实验", "ResNet-50 · EfficientNet-B0 · BCE · Focal"),
        ("03", "分割消融实验", "U-Net · DeepLabV3 · 预训练对比"),
        ("04", "三个核心发现", "Global mIoU · 预训练关键性 · 联动分析"),
        ("05", "边界分析 · Grad-CAM · 结论", "小目标 · 边界精度 · 改进方向"),
    ]
    for i, (num, title, desc) in enumerate(chapters):
        y = 1.6 + i * 1.1
        add_rect(slide, 0.8, y, 0.8, 0.8, LEMON if i % 2 == 0 else ORANGE)
        add_text(slide, 0.85, y + 0.1, 0.7, 0.6, num, size=24, color=DEEP_BLUE,
                 bold=True, font=FONT_MONO, align=PP_ALIGN.CENTER)
        add_text(slide, 1.9, y + 0.05, 5, 0.4, title, size=20, color=BLACK,
                 bold=True, font=FONT_BODY)
        add_text(slide, 1.9, y + 0.45, 8, 0.3, desc, size=13, color=GRAY, font=FONT_BODY)
    add_page_number(slide, 2, TOTAL)

    # ================================================================
    # Slide 3: 研究背景 + 目标
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 10, 0.7, "研究背景与目标", size=32, color=WHITE, bold=True, font=FONT_TITLE)

    # 左列
    add_text(slide, 0.8, 1.5, 5.5, 0.4, "研究问题", size=18, color=DEEP_BLUE, bold=True)
    add_multiline(slide, 0.8, 2.0, 5.5, 3, [
        "分类模型对类别 A 的置信度越高，",
        "A 的分割区域占比是否越大？",
        "",
        "分类与分割是因果关系还是互补关系？",
    ], size=15, color=DARK_GRAY)

    # 右列
    add_text(slide, 7, 1.5, 5.5, 0.4, "实验设计", size=18, color=DEEP_BLUE, bold=True)

    # 两个卡片
    add_rect(slide, 7, 2.1, 5.5, 1.8, LIGHT_GRAY)
    add_text(slide, 7.3, 2.2, 5, 0.3, "分类任务", size=14, color=DEEP_BLUE, bold=True)
    add_multiline(slide, 7.3, 2.6, 5, 1, [
        "20 类多标签 · Sigmoid + BCE",
        "ResNet-50 / EfficientNet-B0 · 4 组消融",
    ], size=13, color=DARK_GRAY)

    add_rect(slide, 7, 4.1, 5.5, 1.8, LIGHT_GRAY)
    add_text(slide, 7.3, 4.2, 5, 0.3, "分割任务", size=14, color=DEEP_BLUE, bold=True)
    add_multiline(slide, 7.3, 4.6, 5, 1, [
        "21 类语义分割 · CE + Dice",
        "U-Net / DeepLabV3 · 4 组消融",
    ], size=13, color=DARK_GRAY)

    # 底部指标
    add_rect(slide, 0.8, 5.5, 11.7, 1.2, DEEP_BLUE)
    metrics = [("mAP", "分类"), ("P/R/F1", "分类"), ("Global mIoU", "分割"), ("Dice", "分割")]
    for i, (m, task) in enumerate(metrics):
        x = 1.2 + i * 2.9
        add_text(slide, x, 5.65, 2.5, 0.5, m, size=22, color=LEMON, bold=True, font=FONT_MONO)
        add_text(slide, x, 6.15, 2.5, 0.3, task, size=12, color=RGBColor(0xA0, 0xB0, 0xC0))
    add_page_number(slide, 3, TOTAL)

    # ================================================================
    # Slide 4: 数据集 + 预处理
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 10, 0.7, "数据集：Pascal VOC 2012", size=32, color=WHITE, bold=True, font=FONT_TITLE)

    # 大数字
    add_number_callout(slide, 0.8, 1.5, "17,125", "JPEGImages")
    add_number_callout(slide, 3.8, 1.5, "2,913", "Segmentation Masks")
    add_number_callout(slide, 6.8, 1.5, "20", "物体类别")
    add_number_callout(slide, 9.8, 1.5, "21", "分割类别（含背景）")

    # 训练/验证划分
    add_rect(slide, 0.8, 3.2, 5.5, 3.5, LIGHT_GRAY)
    add_text(slide, 1.1, 3.3, 5, 0.3, "数据划分", size=16, color=DEEP_BLUE, bold=True)
    add_multiline(slide, 1.1, 3.8, 5, 2.5, [
        "分类：train 5,717 / val 5,823",
        "分割：train 1,464 / val 1,449",
        "无 SBD 增强集（自动回退 VOC train）",
    ], size=14, color=DARK_GRAY)

    # 增强策略
    add_rect(slide, 7, 3.2, 5.5, 3.5, LIGHT_GRAY)
    add_text(slide, 7.3, 3.3, 5, 0.3, "数据增强", size=16, color=DEEP_BLUE, bold=True)
    add_multiline(slide, 7.3, 3.8, 5, 2.5, [
        "RandomResizedCrop + HorizontalFlip",
        "RandomRotation ±15° + ColorJitter",
        "ElasticTransform（仅分割）",
        "ImageNet 标准化",
    ], size=14, color=DARK_GRAY)
    add_page_number(slide, 4, TOTAL)

    # ================================================================
    # Slide 5: 分类消融结果
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 10, 0.7, "分类消融实验", size=32, color=WHITE, bold=True, font=FONT_TITLE)

    # 柱状图（占 60%）
    add_image(slide, ANALYSIS / "cls_per_class_ap.png", 0.3, 1.3, width=8)

    # 右侧结论
    add_rect(slide, 8.6, 1.3, 4.3, 5.5, LIGHT_GRAY)
    add_text(slide, 8.9, 1.4, 3.8, 0.3, "最优配置", size=16, color=DEEP_BLUE, bold=True)

    add_number_callout(slide, 8.9, 1.9, "0.851", "mAP (ResNet-50 + BCE)")
    add_number_callout(slide, 8.9, 3.2, "0.833", "F1 macro")
    add_text(slide, 8.9, 4.3, 3.8, 0.8,
             "Precision 0.877\nvs Recall 0.796\n→ 不平衡",
             size=13, color=ORANGE, font=FONT_MONO)

    add_multiline(slide, 8.9, 5.3, 3.8, 1.2, [
        "• BCE > Focal Loss",
        "• 增强提升微小 (+0.001)",
        "• EffNet-B0 差 ~2%",
    ], size=12, color=DARK_GRAY)
    add_page_number(slide, 5, TOTAL)

    # ================================================================
    # Slide 6: 分割消融结果
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 10, 0.7, "分割消融实验", size=32, color=WHITE, bold=True, font=FONT_TITLE)

    # 柱状图
    add_image(slide, ANALYSIS / "seg_per_class_iou.png", 0.3, 1.3, width=8)

    # 右侧
    add_rect(slide, 8.6, 1.3, 4.3, 5.5, LIGHT_GRAY)
    add_text(slide, 8.9, 1.4, 3.8, 0.3, "最优配置", size=16, color=DEEP_BLUE, bold=True)

    add_number_callout(slide, 8.9, 1.9, "0.615", "Global mIoU (DeepLabV3)")
    add_text(slide, 8.9, 2.8, 3.8, 0.3, "↑ 177× vs 无预训练", size=14, color=ORANGE, bold=True)

    add_multiline(slide, 8.9, 3.4, 3.8, 3, [
        "• 预训练是决定性因素",
        "  0.003 → 0.531（177 倍）",
        "",
        "• DeepLabV3 > U-Net",
        "  ASPP 多尺度特征融合",
        "",
        "• Global mIoU ≠ Per-image",
        "  0.615 vs 0.042（14.6×）",
    ], size=12, color=DARK_GRAY)
    add_page_number(slide, 6, TOTAL)

    # ================================================================
    # Slide 7: 核心发现 ① Global vs Per-image mIoU
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 12, 0.7, "核心发现 ①：Global mIoU 才是正确指标",
             size=30, color=WHITE, bold=True, font=FONT_TITLE)

    # 左：大数字对比
    add_rect(slide, 0.8, 1.5, 5.5, 5, LIGHT_GRAY)
    add_text(slide, 1.2, 1.7, 4.8, 0.4, "DeepLabV3 评估结果", size=16, color=DEEP_BLUE, bold=True)

    add_text(slide, 1.2, 2.3, 2, 0.5, "Per-image", size=14, color=GRAY)
    add_text(slide, 1.2, 2.7, 2, 0.8, "0.042", size=48, color=RGBColor(0xCC, 0x33, 0x33),
             bold=True, font=FONT_MONO)

    add_text(slide, 3.8, 2.3, 2, 0.5, "Global", size=14, color=GRAY)
    add_text(slide, 3.8, 2.7, 2, 0.8, "0.615", size=48, color=RGBColor(0x22, 0x88, 0x22),
             bold=True, font=FONT_MONO)

    add_text(slide, 1.2, 3.8, 4.8, 0.5, "差异：14.6 倍！", size=20, color=ORANGE, bold=True)

    add_multiline(slide, 1.2, 4.5, 4.8, 1.5, [
        "Per-image：多数图片不含多数类别",
        "→ 大量 0 值拉低均值",
        "",
        "Global：全局累积 TP/FP/FN",
        "→ 反映真实分割质量",
    ], size=13, color=DARK_GRAY)

    # 右：结论框
    add_rect(slide, 7, 1.5, 5.5, 5, DEEP_BLUE)
    add_text(slide, 7.5, 2.0, 4.5, 0.5, "结论", size=20, color=LEMON, bold=True)
    add_multiline(slide, 7.5, 2.7, 4.5, 3, [
        "语义分割必须使用",
        "Global mIoU 作为主指标",
        "",
        "Per-image mIoU 在类别",
        "分布不均的数据集上",
        "会严重低估模型性能",
    ], size=16, color=WHITE)
    add_page_number(slide, 7, TOTAL)

    # ================================================================
    # Slide 8: 核心发现 ② 预训练关键性
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 12, 0.7, "核心发现 ②：预训练是分割的决定性因素",
             size=30, color=WHITE, bold=True, font=FONT_TITLE)

    # 三个数字卡片
    configs = [
        ("U-Net\n无预训练", "0.003", "×1", RGBColor(0xCC, 0x33, 0x33)),
        ("U-Net\n有预训练", "0.531", "×177", RGBColor(0x22, 0x88, 0x22)),
        ("DeepLabV3\n有预训练", "0.615", "×205", MID_BLUE),
    ]
    for i, (label, val, multiplier, color) in enumerate(configs):
        x = 0.8 + i * 4.2
        add_rect(slide, x, 1.5, 3.8, 3, LIGHT_GRAY)
        add_text(slide, x + 0.3, 1.6, 3.2, 0.8, label, size=14, color=GRAY)
        add_text(slide, x + 0.3, 2.3, 3.2, 0.8, val, size=44, color=color,
                 bold=True, font=FONT_MONO)
        add_text(slide, x + 0.3, 3.3, 3.2, 0.5, f"提升 {multiplier}", size=16,
                 color=color, bold=True)

    # 底部原因分析
    add_rect(slide, 0.8, 4.8, 11.7, 2, DEEP_BLUE)
    add_text(slide, 1.3, 4.9, 10, 0.4, "为什么预训练如此关键？", size=16, color=LEMON, bold=True)
    add_multiline(slide, 1.3, 5.4, 10, 1, [
        "编码器（ResNet-34）已在 ImageNet 学到通用视觉特征（边缘、纹理、形状）",
        "仅需微调解码器适应分割任务 · 小数据集（1464 张）场景下预训练是必需的",
    ], size=14, color=WHITE)
    add_page_number(slide, 8, TOTAL)

    # ================================================================
    # Slide 9: 核心发现 ③ 联动分析
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 12, 0.7, "核心发现 ③：分类与分割是互补关系",
             size=30, color=WHITE, bold=True, font=FONT_TITLE)

    # 散点图（大图）
    add_image(slide, ANALYSIS / "correlation_scatter.png", 0.3, 1.3, width=8.5)

    # 右侧
    add_rect(slide, 9.2, 1.3, 3.8, 5.5, LIGHT_GRAY)
    add_text(slide, 9.5, 1.4, 3.3, 0.3, "Spearman 秩相关", size=14, color=DEEP_BLUE, bold=True)

    add_text(slide, 9.5, 1.9, 3.3, 0.8, "r ≈ 0.016", size=36, color=RGBColor(0xCC, 0x33, 0x33),
             bold=True, font=FONT_MONO)
    add_text(slide, 9.5, 2.7, 3.3, 0.3, "极弱相关性", size=16, color=ORANGE, bold=True)

    add_multiline(slide, 9.5, 3.3, 3.3, 3, [
        "原因：",
        "• 分割模型质量有限",
        "  (mIoU 仅 0.615)",
        "• 覆盖率受背景干扰",
        "• 分类置信度高",
        "  ≠ 分割质量好",
        "",
        "15/20 类 |r|<0.1",
        "5 类无预测(null)",
    ], size=12, color=DARK_GRAY)
    add_page_number(slide, 9, TOTAL)

    # ================================================================
    # Slide 10: 边界与小目标分析
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 12, 0.7, "边界与小目标分析",
             size=32, color=WHITE, bold=True, font=FONT_TITLE)

    # 大图
    add_image(slide, ANALYSIS / "seg_boundary_smallobj_analysis.png", 0.3, 1.3, width=12.5)

    # 底部三个数字
    add_rect(slide, 0.8, 5.8, 3.6, 1, LEmon if False else LEMON)
    add_text(slide, 1.0, 5.85, 3.2, 0.4, "边界 IoU", size=12, color=DEEP_BLUE)
    add_text(slide, 1.0, 6.15, 3.2, 0.5, "0.458", size=28, color=DEEP_BLUE, bold=True, font=FONT_MONO)

    add_rect(slide, 4.8, 5.8, 3.6, 1, ORANGE)
    add_text(slide, 5.0, 5.85, 3.2, 0.4, "内部 IoU", size=12, color=WHITE)
    add_text(slide, 5.0, 6.15, 3.2, 0.5, "0.814", size=28, color=WHITE, bold=True, font=FONT_MONO)

    add_rect(slide, 8.8, 5.8, 3.8, 1, DEEP_BLUE)
    add_text(slide, 9.0, 5.85, 3.4, 0.4, "边界缺口", size=12, color=LEMON)
    add_text(slide, 9.0, 6.15, 3.4, 0.5, "0.356", size=28, color=LEMON, bold=True, font=FONT_MONO)

    add_page_number(slide, 10, TOTAL)

    # ================================================================
    # Slide 11: Grad-CAM
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 12, 0.7, "Grad-CAM 可视化",
             size=32, color=WHITE, bold=True, font=FONT_TITLE)

    add_image(slide, ANALYSIS / "gradcam" / "gradcam_samples.png", 0.3, 1.3, width=12.5)

    add_text(slide, 0.8, 6.0, 12, 0.5,
             "分类模型关注区域与分割 GT 高度重合 → 共享底层视觉特征",
             size=14, color=DEEP_BLUE, bold=True)
    add_page_number(slide, 11, TOTAL)

    # ================================================================
    # Slide 12: 消融总结
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 12, 0.7, "消融实验总结",
             size=32, color=WHITE, bold=True, font=FONT_TITLE)

    # 左列：分类
    add_rect(slide, 0.8, 1.5, 5.5, 4.5, LIGHT_GRAY)
    add_text(slide, 1.1, 1.6, 5, 0.3, "分类消融", size=16, color=DEEP_BLUE, bold=True)
    add_multiline(slide, 1.1, 2.1, 5, 3.5, [
        "损失函数    BCE > Focal",
        "数据增强    提升微小 (+0.001)",
        "模型架构    ResNet > EffNet",
        "",
        "最优：ResNet-50 + BCE + Aug",
        "      mAP = 0.851",
    ], size=14, color=DARK_GRAY, font=FONT_MONO)

    # 右列：分割
    add_rect(slide, 7, 1.5, 5.5, 4.5, LIGHT_GRAY)
    add_text(slide, 7.3, 1.6, 5, 0.3, "分割消融", size=16, color=DEEP_BLUE, bold=True)
    add_multiline(slide, 7.3, 2.1, 5, 3.5, [
        "预训练      177 倍提升！",
        "模型架构    DeepLabV3 > U-Net",
        "训练数据    未下载 SBD",
        "",
        "最优：DeepLabV3 + Pretrain",
        "      Global mIoU = 0.615",
    ], size=14, color=DARK_GRAY, font=FONT_MONO)

    # 底部核心结论
    add_rect(slide, 0.8, 6.2, 11.7, 0.8, DEEP_BLUE)
    add_text(slide, 1.3, 6.3, 10.5, 0.5,
             "核心：预训练是分割决定性因素  ·  Global mIoU 是正确指标  ·  分类与分割互补非因果",
             size=14, color=LEMON, bold=True)
    add_page_number(slide, 12, TOTAL)

    # ================================================================
    # Slide 13: 改进方向
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 1.2, DEEP_BLUE)
    add_text(slide, 0.8, 0.25, 12, 0.7, "改进方向",
             size=32, color=WHITE, bold=True, font=FONT_TITLE)

    improvements = [
        ("数据", "加入 SBD (~10K 张)\n根本原因：1464 张训练图不足", LEMON),
        ("模型", "SegFormer / Mask2Former\nBoundary Loss 优化边界", ORANGE),
        ("训练", "100+ epochs + warmup\n模型集成 + CRF 后处理", MID_BLUE),
    ]
    for i, (title, desc, color) in enumerate(improvements):
        x = 0.8 + i * 4.2
        add_rect(slide, x, 1.5, 3.8, 3.5, color)
        add_text(slide, x + 0.3, 1.7, 3.2, 0.5, title, size=22, color=DEEP_BLUE if color == LEMON else WHITE,
                 bold=True, font=FONT_TITLE)
        add_multiline(slide, x + 0.3, 2.4, 3.2, 2, desc.split("\n"),
                      size=14, color=DEEP_BLUE if color == LEMON else WHITE)

    # 底部总结
    add_rect(slide, 0.8, 5.5, 11.7, 1.5, LIGHT_GRAY)
    add_text(slide, 1.3, 5.6, 10.5, 1.2,
             "本研究完成了 8 组消融实验，验证了 Global mIoU 的正确性、预训练的关键性、"
             "以及分类-分割的互补关系。在仅 1464 张训练图的条件下，DeepLabV3 达到 0.615 Global mIoU。",
             size=14, color=DARK_GRAY)
    add_page_number(slide, 13, TOTAL)

    # ================================================================
    # Slide 14: 致谢
    # ================================================================
    slide = add_blank_slide(prs)
    add_rect(slide, 0, 0, 13.333, 7.5, DEEP_BLUE)
    add_rect(slide, 0, 3.2, 13.333, 0.06, LEMON)

    add_text(slide, 1, 2.0, 11, 1, "谢谢", size=60, color=WHITE, bold=True,
             font=FONT_TITLE, align=PP_ALIGN.CENTER)
    add_text(slide, 1, 3.8, 11, 0.8, "欢迎提问与指导", size=24, color=LEMON,
             font=FONT_BODY, align=PP_ALIGN.CENTER)
    add_text(slide, 1, 5.5, 11, 0.5, "深度学习大作业 · 2026 年 6 月",
             size=14, color=RGBColor(0x80, 0x90, 0xA0), font=FONT_BODY, align=PP_ALIGN.CENTER)
    add_page_number(slide, 14, TOTAL)

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPT_PATH))
    print(f"PPT v2 已保存: {PPT_PATH}")
    print(f"共 {len(prs.slides)} 页")


if __name__ == "__main__":
    make_ppt()
