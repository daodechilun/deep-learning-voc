"""修复答辩 PPT 审查问题。"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
PPT_PATH = ROOT / "outputs" / "答辩PPT.pptx"
ANALYSIS = ROOT / "outputs" / "analysis"

C_ACCENT = RGBColor(0x16, 0x54, 0x8E)
C_TEXT = RGBColor(0x33, 0x33, 0x33)
C_RED = RGBColor(0xE7, 0x4C, 0x3C)
C_GRAY = RGBColor(0x66, 0x66, 0x66)


def get_text_shapes(slide):
    """获取 slide 中所有含文本的 shape。"""
    shapes = []
    for shape in slide.shapes:
        if shape.has_text_frame:
            shapes.append(shape)
    return shapes


def find_text_shape(slide, keyword):
    """找到包含指定关键词的文本 shape。"""
    for shape in slide.shapes:
        if shape.has_text_frame:
            for p in shape.text_frame.paragraphs:
                if keyword in p.text:
                    return shape
    return None


def append_text_to_shape(shape, text, size=12, color=C_GRAY, bold=False, new_para=True):
    """向 shape 的 text_frame 追加文本。"""
    tf = shape.text_frame
    if new_para:
        p = tf.add_paragraph()
    else:
        p = tf.paragraphs[-1]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    return p


def fix_ppt():
    prs = Presentation(str(PPT_PATH))
    slides = list(prs.slides)

    # ============================================================
    # Fix 1 (🔴): Slide 8 — 嵌入 PR 曲线图
    # ============================================================
    slide8 = slides[7]  # 0-indexed
    pr_path = ANALYSIS / "cls_pr_curves.png"
    if pr_path.exists():
        # 删除"PR 曲线图需运行可视化脚本生成"文本
        for shape in list(slide8.shapes):
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    if "运行可视化脚本" in p.text or "需运行" in p.text:
                        # 清空该文本
                        p.text = ""
        # 添加 PR 曲线图片
        slide8.shapes.add_picture(
            str(pr_path), Inches(0.3), Inches(1.2), width=Inches(12.5)
        )
        print("[Fix 1] Slide 8: PR 曲线图已嵌入")
    else:
        print("[Fix 1] WARNING: PR 曲线图不存在")

    # ============================================================
    # Fix 2 (🔴): Slide 16 — 补充 null 类别说明
    # ============================================================
    slide16 = slides[15]
    # 找到联动分析的内容文本框
    shape16 = find_text_shape(slide16, "Spearman")
    if shape16:
        # 在末尾追加说明
        append_text_to_shape(shape16, "", size=8)
        append_text_to_shape(shape16,
            "注：bicycle/bird/boat/motorbike/pottedplant 5 类因分割模型无预测，",
            size=11, color=C_RED)
        append_text_to_shape(shape16,
            "未参与 Spearman 计算。r≈0.016 为排除 null 后的 15 类平均。",
            size=11, color=C_RED)
        print("[Fix 2] Slide 16: null 类别说明已补充")

    # ============================================================
    # Fix 3 (🔴): Slide 9 — 分割表 E2 标注
    # ============================================================
    slide9 = slides[8]
    for shape in slide9.shapes:
        if shape.has_table:
            table = shape.table
            # 找到 E2 行（第 3 行，0-indexed = 2）
            for r in range(len(table.rows)):
                cell0 = table.cell(r, 0).text.strip()
                if "E2" in cell0:
                    # 在 Per-image mIoU 列（col 3）加注释
                    cell = table.cell(r, 3)
                    old_text = cell.text.strip()
                    cell.text = f"{old_text}\n(未收敛)"
                    for p in cell.text_frame.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(9)
                        if "未收敛" in p.text:
                            p.font.size = Pt(8)
                            p.font.color.rgb = C_RED
                    print("[Fix 3] Slide 9: E2 行已标注")
                    break

    # ============================================================
    # Fix 4 (🟡): Slide 12 — 表格加注释
    # ============================================================
    slide12 = slides[11]
    for shape in slide12.shapes:
        if shape.has_table:
            # 在表格下方追加注释（通过修改 shape 的 text_frame）
            pass
    # 找到"DeepLabV3 评估结果"文本框，在其后加注释
    shape12 = find_text_shape(slide12, "DeepLabV3 评估结果")
    if shape12:
        append_text_to_shape(shape12, "", size=6)
        append_text_to_shape(shape12,
            "注：各类 IoU 均为 Global 计算（先累积 TP/FP/FN 再算 IoU）",
            size=10, color=C_GRAY)
        print("[Fix 4] Slide 12: Global 计算注释已添加")

    # ============================================================
    # Fix 5 (🟡): Slide 14 — 边界分析补方法
    # ============================================================
    slide14 = slides[13]
    # 找到边界分析的结论文本
    shape14 = find_text_shape(slide14, "边界 IoU")
    if shape14:
        # 在开头插入方法说明
        tf = shape14.text_frame
        # 在第一个 paragraph 前插入
        from pptx.oxml.ns import qn
        first_p = tf.paragraphs[0]._p
        new_p = first_p.makeelement(qn('a:p'), {})
        r_elem = new_p.makeelement(qn('a:r'), {})
        rpr = r_elem.makeelement(qn('a:rPr'), {'lang': 'zh-CN', 'sz': '1000'})
        rpr_elem = rpr.makeelement(qn('a:solidFill'), {})
        srgb = rpr_elem.makeelement(qn('a:srgbClr'), {'val': '666666'})
        rpr_elem.append(srgb)
        rpr.append(rpr_elem)
        r_elem.append(rpr)
        t = r_elem.makeelement(qn('a:t'), {})
        t.text = "方法：形态学膨胀 3px - 腐蚀 3px 提取边界带，分别计算边界/内部 IoU"
        r_elem.append(t)
        new_p.append(r_elem)
        first_p.addprevious(new_p)
        print("[Fix 5] Slide 14: 边界分析方法说明已添加")

    # ============================================================
    # Fix 6 (🟡): Slide 5 — 分类结论补 F1 和 P/R 不平衡
    # ============================================================
    slide5 = slides[4]
    shape5 = find_text_shape(slide5, "ResNet-50 + BCE 最优")
    if shape5:
        append_text_to_shape(shape5, "", size=4)
        append_text_to_shape(shape5,
            "F1=0.8334（Precision 0.877 vs Recall 0.796，存在不平衡）",
            size=12, color=C_ACCENT)
        print("[Fix 6] Slide 5: F1 和 P/R 不平衡已补充")

    # ============================================================
    # Fix 7 (🟡): Slide 3 — 删除 ViT-B/16
    # ============================================================
    slide3 = slides[2]
    for shape in slide3.shapes:
        if shape.has_text_frame:
            for p in shape.text_frame.paragraphs:
                if "ViT" in p.text:
                    p.text = p.text.replace("ViT-B/16", "").replace(" / ", " / ").replace(" / ", " / ")
                    # 清理多余斜杠
                    txt = p.text
                    while "  " in txt:
                        txt = txt.replace("  ", " ")
                    p.text = txt.strip(" /")
                    print("[Fix 7] Slide 3: ViT-B/16 已删除")

    # ============================================================
    # Fix 8 (🟡): Slide 19 — 补充根本原因
    # ============================================================
    slide19 = slides[18]
    shape19 = find_text_shape(slide19, "加入 SBD")
    if shape19:
        # 在 SBD 那行后面补充
        for i, p in enumerate(shape19.text_frame.paragraphs):
            if "SBD" in p.text:
                # 在下一行插入说明
                from pptx.oxml.ns import qn
                new_p = p._p.makeelement(qn('a:p'), {})
                r_elem = new_p.makeelement(qn('a:r'), {})
                rpr = r_elem.makeelement(qn('a:rPr'), {'lang': 'zh-CN', 'sz': '1100'})
                rpr_elem = rpr.makeelement(qn('a:solidFill'), {})
                srgb = rpr_elem.makeelement(qn('a:srgbClr'), {'val': '16548E'})
                rpr_elem.append(srgb)
                rpr.append(rpr_elem)
                r_elem.append(rpr)
                t = r_elem.makeelement(qn('a:t'), {})
                t.text = "    → 根本原因：1464 张训练图严重不足，SBD 可提供 ~10K 张"
                r_elem.append(t)
                new_p.append(r_elem)
                p._p.addnext(new_p)
                print("[Fix 8] Slide 19: 根本原因已补充")
                break

    # ============================================================
    # Fix 9 (🟡): Slide 20 — 精简 Bug 列表
    # ============================================================
    slide20 = slides[19]
    for shape in slide20.shapes:
        if shape.has_text_frame:
            paragraphs = shape.text_frame.paragraphs
            # 找到"已修复 Bug"段落，替换为精简版
            for i, p in enumerate(paragraphs):
                if "已修复 Bug" in p.text:
                    p.text = "工程优化：O(N²)→O(1) 数据加载、U-Net 通道修正、albumentations 2.x 适配、Windows 多进程兼容"
                    p.font.size = Pt(12)
                    p.font.color.rgb = C_TEXT
                    # 删除后续的 bug 详情行
                    for j in range(i + 1, min(i + 4, len(paragraphs))):
                        if j < len(paragraphs) and ("O(N" in paragraphs[j].text or "U-Net" in paragraphs[j].text or "albumentations" in paragraphs[j].text):
                            paragraphs[j].text = ""
                    print("[Fix 9] Slide 20: Bug 列表已精简")
                    break

    # 保存
    prs.save(str(PPT_PATH))
    print(f"\n修复完成，已保存: {PPT_PATH}")


if __name__ == "__main__":
    fix_ppt()
