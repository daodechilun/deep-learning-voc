"""从 HTML 版内容生成 PPTX 版本 —— 瑞士国际主义风格。"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
ANALYSIS = OUTPUT_DIR / "analysis"
PPT_PATH = OUTPUT_DIR / "答辩PPT.pptx"

# 配色（与 HTML 一致）
WHITE = RGBColor(0xFA, 0xFA, 0xF8)
BLACK = RGBColor(0x0A, 0x0A, 0x0A)
DARK = RGBColor(0x0A, 0x0A, 0x0A)
IKB = RGBColor(0x00, 0x2F, 0xA7)
LEMON = RGBColor(0xFF, 0xD5, 0x00)
RED = RGBColor(0xE7, 0x4C, 0x3C)
GREY = RGBColor(0x73, 0x73, 0x73)
LIGHT_GREY = RGBColor(0xF0, 0xF0, 0xEE)

FONT = "Inter"
MONO = "JetBrains Mono"


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def rect(slide, l, t, w, h, color):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    return s


def txt(slide, l, t, w, h, text, size=14, color=BLACK, bold=False, font=FONT, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font
    p.alignment = align
    return tf


def multi(slide, l, t, w, h, lines, size=14, color=BLACK, font=FONT):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.name = font
        p.space_after = Pt(size * 0.3)
    return tf


def img(slide, path, l, t, w=None, h=None):
    if not Path(path).exists():
        txt(slide, l, t, 3, 1, f"[Missing: {Path(path).name}]", size=12, color=RED)
        return
    kw = {"left": Inches(l), "top": Inches(t)}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    slide.shapes.add_picture(str(path), **kw)


def page_num(slide, n, total):
    txt(slide, 12, 7, 1, 0.3, f"{n}/{total}", size=10, color=GREY, font=MONO, align=PP_ALIGN.RIGHT)


def make():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    T = 14

    # === Slide 1: Cover (dark) ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 7.5, DARK)
    txt(s, 0.8, 0.5, 4, 0.4, "方向 B · 图像分类 + 语义分割", size=14, color=IKB, font=MONO)
    txt(s, 0.8, 1.5, 8, 2, "多类别目标分类\n与语义分割", size=52, color=WHITE, bold=True)
    txt(s, 0.8, 3.5, 6, 0.5, "基于深度学习的消融实验与联动分析 · Pascal VOC 2012", size=16, color=RGBColor(0xA0, 0xA0, 0xA0))
    # KPIs
    for i, (val, label) in enumerate([("0.851", "分类 mAP"), ("0.615", "分割 Global mIoU"), ("8", "消融实验组")]):
        x = 0.8 + i * 3.5
        txt(s, x, 5, 3, 0.8, val, size=36, color=IKB, bold=True, font=MONO)
        txt(s, x, 5.7, 3, 0.3, label, size=13, color=GREY)
    txt(s, 0.8, 6.8, 5, 0.3, "深度学习大作业 · 2026 年 6 月", size=12, color=GREY, font=MONO)
    page_num(s, 1, T)

    # === Slide 2: TOC ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "目录", size=32, color=WHITE, bold=True)
    chapters = [
        ("01", "研究背景与方法"), ("02", "分类消融实验"), ("03", "分割消融实验"),
        ("04", "三个核心发现"), ("05", "边界分析 · Grad-CAM · 结论"),
    ]
    for i, (num, title) in enumerate(chapters):
        y = 1.6 + i * 1.1
        rect(s, 0.8, y, 0.8, 0.8, LEMON if i % 2 == 0 else IKB)
        txt(s, 0.85, y + 0.15, 0.7, 0.5, num, size=22, color=BLACK if i % 2 == 0 else WHITE, bold=True, font=MONO, align=PP_ALIGN.CENTER)
        txt(s, 1.9, y + 0.15, 8, 0.5, title, size=20, color=BLACK, bold=True)
    page_num(s, 2, T)

    # === Slide 3: Background ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "研究背景与目标", size=32, color=WHITE, bold=True)
    txt(s, 0.8, 1.5, 5.5, 1, "分类回答图像中有何物，分割回答物体在哪里。\n本研究探索：分类置信度越高，分割覆盖率是否越大？", size=15, color=BLACK)
    rect(s, 0.8, 3, 5.5, 1.5, LIGHT_GREY)
    txt(s, 1.1, 3.1, 5, 0.3, "分类任务", size=14, color=IKB, bold=True)
    multi(s, 1.1, 3.5, 5, 0.8, ["20 类多标签 · Sigmoid + BCE", "ResNet-50 / EfficientNet-B0 · 4 组消融"], size=13, color=BLACK)
    rect(s, 7, 3, 5.5, 1.5, LIGHT_GREY)
    txt(s, 7.3, 3.1, 5, 0.3, "分割任务", size=14, color=IKB, bold=True)
    multi(s, 7.3, 3.5, 5, 0.8, ["21 类语义分割 · CE + Dice", "U-Net / DeepLabV3 · 4 组消融"], size=13, color=BLACK)
    rect(s, 0.8, 5.5, 11.7, 1.2, DARK)
    for i, (m, task) in enumerate([("mAP", "分类"), ("P/R/F1", "分类"), ("Global mIoU", "分割"), ("Dice", "分割")]):
        x = 1.2 + i * 2.9
        txt(s, x, 5.65, 2.5, 0.5, m, size=22, color=LEMON, bold=True, font=MONO)
        txt(s, x, 6.15, 2.5, 0.3, task, size=12, color=GREY)
    page_num(s, 3, T)

    # === Slide 4: Dataset ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "数据集：Pascal VOC 2012", size=32, color=WHITE, bold=True)
    for i, (val, label) in enumerate([("17,125", "JPEGImages"), ("2,913", "分割 Masks"), ("20", "物体类别"), ("21", "分割类别")]):
        x = 0.8 + i * 3
        txt(s, x, 1.5, 2.5, 0.8, val, size=36, color=IKB, bold=True, font=MONO)
        txt(s, x, 2.3, 2.5, 0.3, label, size=13, color=GREY)
    rect(s, 0.8, 3.2, 5.5, 3, LIGHT_GREY)
    txt(s, 1.1, 3.3, 5, 0.3, "数据划分", size=16, color=IKB, bold=True)
    multi(s, 1.1, 3.8, 5, 2, ["分类：train 5,717 / val 5,823", "分割：train 1,464 / val 1,449", "无 SBD 增强集"], size=14, color=BLACK)
    rect(s, 7, 3.2, 5.5, 3, LIGHT_GREY)
    txt(s, 7.3, 3.3, 5, 0.3, "数据增强", size=16, color=IKB, bold=True)
    multi(s, 7.3, 3.8, 5, 2, ["RandomResizedCrop + HorizontalFlip", "Rotation ±15° + ColorJitter", "ElasticTransform（仅分割）"], size=14, color=BLACK)
    page_num(s, 4, T)

    # === Slide 5: Classification ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "分类消融实验", size=32, color=WHITE, bold=True)
    img(s, ANALYSIS / "cls_per_class_ap.png", 0.3, 1.3, w=7.5)
    txt(s, 8.5, 1.5, 4, 0.8, "0.851", size=48, color=IKB, bold=True, font=MONO)
    txt(s, 8.5, 2.3, 4, 0.3, "mAP · ResNet-50 + BCE", size=14, color=BLACK)
    rect(s, 8.5, 2.8, 3, 0.04, IKB)
    txt(s, 8.5, 3, 4, 0.6, "0.833", size=36, color=BLACK, bold=True, font=MONO)
    txt(s, 8.5, 3.6, 4, 0.3, "F1 macro", size=13, color=GREY)
    multi(s, 8.5, 4.2, 4, 1.5, ["Precision 0.877 vs Recall 0.796", "→ 存在不平衡", "", "BCE > Focal · 增强提升微小"], size=12, color=GREY)
    page_num(s, 5, T)

    # === Slide 6: Segmentation ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "分割消融实验", size=32, color=WHITE, bold=True)
    img(s, ANALYSIS / "seg_per_class_iou.png", 0.3, 1.3, w=7.5)
    txt(s, 8.5, 1.5, 4, 0.8, "0.615", size=48, color=IKB, bold=True, font=MONO)
    txt(s, 8.5, 2.3, 4, 0.3, "Global mIoU · DeepLabV3", size=14, color=BLACK)
    rect(s, 8.5, 2.8, 3, 0.04, IKB)
    txt(s, 8.5, 3, 4, 0.6, "×177", size=36, color=IKB, bold=True, font=MONO)
    txt(s, 8.5, 3.6, 4, 0.3, "预训练提升倍数", size=13, color=GREY)
    multi(s, 8.5, 4.2, 4, 1.5, ["无预训练 0.003 → 有预训练 0.531", "Global mIoU ≠ Per-image", "(0.615 vs 0.042)"], size=12, color=GREY)
    page_num(s, 6, T)

    # === Slide 7: Finding 1 (dark) ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 7.5, DARK)
    txt(s, 0.8, 0.5, 4, 0.3, "核心发现 ①", size=14, color=GREY, font=MONO)
    txt(s, 0.8, 1, 10, 0.8, "Global mIoU 才是正确指标", size=36, color=WHITE, bold=True)
    txt(s, 1, 2.2, 4, 0.3, "Per-image mIoU", size=14, color=GREY, font=MONO)
    txt(s, 1, 2.5, 4, 1, "0.042", size=56, color=RED, bold=True, font=MONO)
    txt(s, 1, 4, 4, 0.3, "Global mIoU", size=14, color=GREY, font=MONO)
    txt(s, 1, 4.3, 4, 1, "0.615", size=56, color=IKB, bold=True, font=MONO)
    txt(s, 7, 2.5, 5, 1, "14.6×", size=56, color=LEMON, bold=True, font=MONO)
    txt(s, 7, 3.5, 5, 0.3, "差异倍数", size=16, color=GREY)
    multi(s, 7, 4.2, 5, 2, ["Per-image：多数图片不含多数类别", "→ 大量 0 值拉低均值", "", "Global：全局累积 TP/FP/FN", "→ 反映真实分割质量"], size=13, color=RGBColor(0xA0, 0xA0, 0xA0))
    page_num(s, 7, T)

    # === Slide 8: Finding 2 ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "预训练是分割的决定性因素", size=32, color=WHITE, bold=True)
    configs = [("U-Net 无预训练", "0.003", RED), ("U-Net 有预训练", "0.531", IKB), ("DeepLabV3 预训练", "0.615", IKB)]
    for i, (label, val, color) in enumerate(configs):
        x = 0.8 + i * 4.2
        rect(s, x, 1.5, 3.8, 3, LIGHT_GREY)
        txt(s, x + 0.3, 1.7, 3.2, 0.3, label, size=14, color=GREY, font=MONO)
        txt(s, x + 0.3, 2.3, 3.2, 0.8, val, size=44, color=color, bold=True, font=MONO)
    rect(s, 0.8, 5, 11.7, 1.5, IKB)
    txt(s, 1.3, 5.2, 10, 1, "编码器（ResNet-34）已在 ImageNet 学到通用视觉特征 · 仅需微调解码器 · 小数据集（1464 张）场景下预训练是必需的", size=14, color=WHITE)
    page_num(s, 8, T)

    # === Slide 9: Finding 3 ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "分类与分割是互补关系", size=32, color=WHITE, bold=True)
    img(s, ANALYSIS / "correlation_scatter.png", 0.3, 1.3, w=7.5)
    txt(s, 8.5, 1.5, 4, 0.8, "0.016", size=48, color=RED, bold=True, font=MONO)
    txt(s, 8.5, 2.3, 4, 0.3, "Spearman r · 极弱相关", size=14, color=BLACK)
    rect(s, 8.5, 2.8, 3, 0.04, RED)
    multi(s, 8.5, 3.2, 4, 3, ["分割模型质量有限", "(mIoU=0.615)", "覆盖率受背景干扰", "分类置信度高 ≠ 分割好", "", "15/20 类 |r|<0.1", "5 类无预测 (null)"], size=12, color=GREY)
    page_num(s, 9, T)

    # === Slide 10: Boundary ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "边界与小目标分析", size=32, color=WHITE, bold=True)
    img(s, ANALYSIS / "seg_boundary_smallobj_analysis.png", 0.3, 1.3, w=12.5)
    for i, (label, val, color) in enumerate([("边界 IoU", "0.458", RED), ("内部 IoU", "0.814", IKB), ("边界缺口", "0.356", LEMON)]):
        x = 0.8 + i * 4.2
        rect(s, x, 5.8, 3.8, 1, LIGHT_GREY)
        txt(s, x + 0.3, 5.85, 3.2, 0.3, label, size=12, color=GREY)
        txt(s, x + 0.3, 6.15, 3.2, 0.5, val, size=28, color=color, bold=True, font=MONO)
    page_num(s, 10, T)

    # === Slide 11: Grad-CAM (dark) ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 7.5, DARK)
    txt(s, 0.8, 0.5, 4, 0.3, "Grad-CAM", size=14, color=GREY, font=MONO)
    txt(s, 0.8, 1, 10, 0.8, "分类与分割共享视觉特征", size=36, color=WHITE, bold=True)
    img(s, ANALYSIS / "gradcam" / "gradcam_samples.png", 0.5, 2, w=12)
    page_num(s, 11, T)

    # === Slide 12: Summary ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "消融实验总结", size=32, color=WHITE, bold=True)
    rect(s, 0.8, 1.5, 5.5, 4, LIGHT_GREY)
    txt(s, 1.1, 1.6, 5, 0.3, "分类消融", size=16, color=IKB, bold=True)
    multi(s, 1.1, 2.1, 5, 3, ["损失函数 → BCE > Focal", "数据增强 → 提升微小 (+0.001)", "模型架构 → ResNet > EffNet", "", "最优：ResNet-50 + BCE", "mAP = 0.851"], size=14, color=BLACK, font=MONO)
    rect(s, 7, 1.5, 5.5, 4, LIGHT_GREY)
    txt(s, 7.3, 1.6, 5, 0.3, "分割消融", size=16, color=IKB, bold=True)
    multi(s, 7.3, 2.1, 5, 3, ["预训练 → 177 倍提升！", "模型架构 → DeepLabV3 > U-Net", "训练数据 → 未下载 SBD", "", "最优：DeepLabV3 + Pretrain", "Global mIoU = 0.615"], size=14, color=BLACK, font=MONO)
    rect(s, 0.8, 5.8, 11.7, 1, DARK)
    txt(s, 1.3, 5.9, 10, 0.7, "预训练是分割决定性因素 · Global mIoU 是正确指标 · 分类与分割互补非因果", size=14, color=LEMON, bold=True)
    page_num(s, 12, T)

    # === Slide 13: Future ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 1.2, IKB)
    txt(s, 0.8, 0.25, 10, 0.7, "改进方向", size=32, color=WHITE, bold=True)
    txt(s, 0.8, 1.3, 10, 0.5, "根本原因：1464 张训练图不足", size=18, color=BLACK)
    for i, (title, desc, color) in enumerate([
        ("数据", "加入 SBD (~10K 张)\nMixup / CutMix 增强\n类别平衡采样", IKB),
        ("模型", "SegFormer / Mask2Former\nBoundary Loss 优化边界\n多尺度特征融合", DARK),
        ("训练", "100+ epochs + warmup\n模型集成 + CRF 后处理\n小目标加权 Dice Loss", LIGHT_GREY),
    ]):
        x = 0.8 + i * 4.2
        rect(s, x, 2, 3.8, 3.5, color)
        txt_color = WHITE if color in (IKB, DARK) else BLACK
        txt(s, x + 0.3, 2.2, 3.2, 0.4, title, size=22, color=txt_color, bold=True)
        multi(s, x + 0.3, 2.8, 3.2, 2.5, desc.split("\n"), size=14, color=txt_color)
    txt(s, 0.8, 6, 11.7, 0.5, "在仅 1464 张训练图条件下，DeepLabV3 达到 0.615 Global mIoU · 加入 SBD 可大幅提升", size=13, color=GREY, align=PP_ALIGN.CENTER)
    page_num(s, 13, T)

    # === Slide 14: Thanks ===
    s = blank(prs)
    rect(s, 0, 0, 13.333, 7.5, IKB)
    txt(s, 1, 2.5, 11, 1.5, "谢谢", size=60, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    txt(s, 1, 4.2, 11, 0.5, "欢迎提问与指导", size=24, color=RGBColor(0xCC, 0xDD, 0xFF), align=PP_ALIGN.CENTER)
    txt(s, 1, 5.5, 11, 0.3, "深度学习大作业 · 2026 年 6 月", size=14, color=RGBColor(0x80, 0x90, 0xA0), align=PP_ALIGN.CENTER, font=MONO)
    page_num(s, 14, T)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPT_PATH))
    print(f"PPTX 已保存: {PPT_PATH}")
    print(f"共 {len(prs.slides)} 页")


if __name__ == "__main__":
    make()
