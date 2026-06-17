"""修复答辩PPT.html的图片和字体比例。
策略：逐行处理，避免大文件内存问题。
"""
import re
from pathlib import Path
import base64

ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = ROOT / "outputs" / "答辩PPT.html"
ANALYSIS_DIR = ROOT / "outputs" / "analysis"


def img_to_base64(img_path):
    data = Path(img_path).read_bytes()
    b64 = base64.b64encode(data).decode()
    return f"data:image/png;base64,{b64}"


def fix_html():
    content = HTML_PATH.read_text(encoding="utf-8")

    # ========== 1. 修复全局 CSS img 规则 ==========
    content = content.replace(
        "img{max-width:60%;max-height:55%;object-fit:contain}",
        "img{max-width:55%;max-height:50vh;object-fit:contain;margin:0 auto}"
    )

    # ========== 2. 统一替换所有 img 内联样式 ==========
    content = re.sub(
        r'<img\s+src="([^"]+)"\s+style="max-width:\d+%;max-height:\d+vh;object-fit:contain"\s*>',
        r'<img src="\1" style="width:55%;max-height:50vh;object-fit:contain">',
        content
    )

    # ========== 3. 重写联动分析页为左右并排 ==========
    scatter_b64 = img_to_base64(ANALYSIS_DIR / "correlation_scatter.png")
    bar_b64 = img_to_base64(ANALYSIS_DIR / "correlation_bar.png")

    # 找到包含 Spearman + 0.016 的 section（即联动分析页）
    # 用注释标记定位：Slide 9
    slide9_match = re.search(
        r'(<!-- ============ Slide 9.*?-->\s*<section class="slide">)(.*?)(</section>)',
        content, re.DOTALL
    )

    if slide9_match:
        new_section = f'''<section class="slide">
<div class="kicker accent">04 · 核心发现</div>
<h2 class="h-xl" style="margin-bottom:2vh">分类-分割联动分析</h2>
<div style="display:flex;gap:3vw;flex:1;align-items:flex-start">
<div style="flex:1;display:flex;flex-direction:column;align-items:center">
<div class="body-sm" style="margin-bottom:1vh;opacity:.6;text-align:center">分类置信度 vs 分割覆盖率</div>
<img src="{scatter_b64}" style="width:90%;max-height:48vh;object-fit:contain">
</div>
<div style="flex:1;display:flex;flex-direction:column;align-items:center">
<div class="body-sm" style="margin-bottom:1vh;opacity:.6;text-align:center">各类 Spearman 相关系数</div>
<img src="{bar_b64}" style="width:90%;max-height:48vh;object-fit:contain">
</div>
</div>
<div style="margin-top:2vh;text-align:center">
<div class="body" style="opacity:.7">Spearman r ≈ 0.016（15类平均，5类因无预测排除） · 极弱相关</div>
</div>
</section>'''
        content = content[:slide9_match.start()] + new_section + content[slide9_match.end():]
        print("[OK] slide 9 rewritten: side-by-side layout")
    else:
        print("[WARN] Slide 9 not found by comment, trying content match...")
        # 按 section 边界切分，找包含 Spearman+0.016 的块
        sec_starts = [m.start() for m in re.finditer(r'<section class="slide', content)]
        sec_ends = [m.start() for m in re.finditer(r'</section>', content)]
        found = False
        for s, e in zip(sec_starts, sec_ends):
            block = content[s:e + len('</section>')]
            if 'Spearman' in block and '0.016' in block:
                new_section = f'''<section class="slide">
<div class="kicker accent">04 · 核心发现</div>
<h2 class="h-xl" style="margin-bottom:2vh">分类-分割联动分析</h2>
<div style="display:flex;gap:3vw;flex:1;align-items:flex-start">
<div style="flex:1;display:flex;flex-direction:column;align-items:center">
<div class="body-sm" style="margin-bottom:1vh;opacity:.6;text-align:center">分类置信度 vs 分割覆盖率</div>
<img src="{scatter_b64}" style="width:90%;max-height:48vh;object-fit:contain">
</div>
<div style="flex:1;display:flex;flex-direction:column;align-items:center">
<div class="body-sm" style="margin-bottom:1vh;opacity:.6;text-align:center">各类 Spearman 相关系数</div>
<img src="{bar_b64}" style="width:90%;max-height:48vh;object-fit:contain">
</div>
</div>
<div style="margin-top:2vh;text-align:center">
<div class="body" style="opacity:.7">Spearman r ≈ 0.016（15类平均，5类因无预测排除） · 极弱相关</div>
</div>
</section>'''
                content = content[:s] + new_section + content[e + len('</section>'):]
                print("[OK] slide 9 rewritten (content match)")
                found = True
                break
        if not found:
            print("[FAIL] correlation slide not found!")

    # ========== 4. 写回 ==========
    HTML_PATH.write_text(content, encoding="utf-8")
    size_kb = HTML_PATH.stat().st_size / 1024
    print(f"[OK] HTML saved: {HTML_PATH}")
    print(f"   File size: {size_kb:.1f} KB")


if __name__ == "__main__":
    fix_html()
