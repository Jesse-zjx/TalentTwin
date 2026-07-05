"""打包 KDD Creative Track 提交物:md → PDF(中文可渲染)+ 代码 zip,命名合规。

产物写入 submission/:
  creative_<team>_report.pdf      ← REPORT.md   (需 ≤6 页正文,脚本会打印页数)
  creative_<team>_guide.pdf       ← guide.md    (复现指南)
  creative_<team>_disclosure.pdf  ← DISCLOSURE.md(一页 5 行披露表)
  creative_<team>_code.zip        ← 源码(排除 .gitignore 忽略项 / repos / results / 大产物)

纯 Python(markdown + fpdf2 + 系统自带 Droid CJK 字体),无需 pandoc/latex/系统库。
Docker 镜像导出另见 guide.md(docker save ... .tar.gz)。

  python scripts/build_submission.py            # team=team1474
  TEAM_ID=team0000 python scripts/build_submission.py
"""

import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fpdf import FPDF  # noqa: E402
from fpdf.enums import MethodReturnValue, XPos, YPos  # noqa: E402

TEAM = os.getenv("TEAM_ID", "team1474")
OUT = os.path.join(ROOT, "submission")
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"  # 中文(缺拉丁)


def _dejavu_dir() -> str:
    import matplotlib
    return os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")


_ASCII = re.compile(r"^[\x00-\x7F]*$")


def _inline(t: str) -> str:
    """去掉行内 markdown 标记(**、`、[t](u)→t (u)),保留可读文本。"""
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", t)
    t = t.replace("**", "").replace("`", "")
    t = re.sub(r"(?<!\*)\*(?!\*)", "", t)          # 单个 * 强调符
    return t


class DocPDF(FPDF):
    def __init__(self):
        super().__init__(format="A4")
        self.set_auto_page_break(True, margin=14)
        self.set_margins(15, 14, 15)
        dv = _dejavu_dir()
        # 主字体 DejaVu(拉丁 + 框线字符),缺失的中文由 Droid 回退补齐
        self.add_font("base", "", os.path.join(dv, "DejaVuSans.ttf"))
        self.add_font("base", "B", os.path.join(dv, "DejaVuSans-Bold.ttf"))
        self.add_font("mono", "", os.path.join(dv, "DejaVuSansMono.ttf"))
        self.add_font("cjk", "", CJK_FONT)
        self.add_font("cjk", "B", CJK_FONT)         # 粗体标题里的中文也要能回退
        self.set_fallback_fonts(["cjk"])            # 任一主字体缺字 → 用中文字体补
        self.add_page()

    def _sf(self, family, style, size):
        """强制重选字体:fpdf2 在整格纯中文回退后会把字体"粘"在中文字体上,而 set_font 有
        (family,style,size) 相同即提前返回的优化 → 直接 set_font("base") 变空操作,后续拉丁丢失。
        先切到一个不同字体再切回目标,绕过提前返回,保证主字体真正生效(拉丁走 DejaVu、中文回退 Droid)。"""
        self.set_font("mono" if family != "mono" else "base", "", size)
        self.set_font(family, style, size)

    # ---- 基础块(每块先回到左边距,避免 x 漂移导致宽度归零)----
    def _cell(self, h, text, size, style="", font="base", fill=False, indent=0.0):
        self.set_x(self.l_margin + indent)
        self._sf(font, style, size)
        self.multi_cell(self.w - self.l_margin - self.r_margin - indent, h, text,
                        new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=fill)

    def heading(self, level: int, text: str):
        size = {1: 17, 2: 14, 3: 12}.get(level, 11)
        self.ln(2)
        self._cell(size * 0.5 + 2, _inline(text), size, "B")
        self.ln(1)

    def para(self, text: str):
        self._cell(5, _inline(text), 9.5)

    def bullet(self, text: str, indent: float = 4):
        self._cell(5, "• " + _inline(text), 9.5, indent=indent)

    def code_block(self, lines):
        self.ln(1)
        self.set_fill_color(244, 244, 244)
        width = self.w - self.l_margin - self.r_margin
        self.set_x(self.l_margin)
        for ln in lines:
            font = "mono" if _ASCII.match(ln) else "base"
            # 按最长行估算字号,过宽则缩小,防止单字符放不下
            size = 7.6
            self._sf(font, "", size)
            while ln and self.get_string_width(ln) > width and size > 4.5:
                size -= 0.4
                self._sf(font, "", size)
            self.set_x(self.l_margin)
            self.multi_cell(width, 3.9, ln if ln else " ",
                            new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        self.ln(1)

    def hrule(self):
        self.ln(1.5)
        y = self.get_y()
        self.set_draw_color(200, 200, 200)
        self.line(15, y, self.w - 15, y)
        self.ln(1.5)

    def md_table(self, rows):
        """手绘 2 列表格:用 multi_cell 逐字符回退(拉丁走 DejaVu、中文走 Droid),
        不用 fpdf2.table()——后者遇中文会把整格切到中文字体,导致英文丢失。"""
        if not rows:
            return
        self.ln(1)
        lh = 4.3
        pad = 1.0
        usable = self.w - self.l_margin - self.r_margin
        ncol = len(rows[0])
        if ncol == 2:
            widths = [30, usable - 30]
        else:
            widths = [usable / ncol] * ncol
        for ri, r in enumerate(rows):
            cells = [_inline(c) for c in (list(r) + [""] * ncol)[:ncol]]
            header = ri == 0
            self._sf("base", "B" if header else "", 8)
            heights = [self.multi_cell(w - 2 * pad, lh, c, dry_run=True,
                                       output=MethodReturnValue.HEIGHT) or lh
                       for w, c in zip(widths, cells)]
            h = max(heights) + 2 * pad
            if self.get_y() + h > self.h - self.b_margin:
                self.add_page()
            y0, x0 = self.get_y(), self.l_margin
            for w, c in zip(widths, cells):
                if header:
                    self.set_fill_color(232, 232, 232)
                    self.rect(x0, y0, w, h, style="DF")
                else:
                    self.rect(x0, y0, w, h, style="D")
                self.set_xy(x0 + pad, y0 + pad)
                self._sf("base", "B" if header else "", 8)        # 绕过 fpdf2 字体粘滞,确保拉丁不丢
                self.multi_cell(w - 2 * pad, lh, c, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L")
                x0 += w
            self.set_y(y0 + h)
        self.ln(2)


def render(md_path: str, pdf_path: str) -> int:
    with open(md_path, encoding="utf-8") as f:
        raw = f.read().split("\n")
    pdf = DocPDF()
    i, n = 0, len(raw)
    while i < n:
        line = raw[i]
        s = line.strip()
        # 代码块
        if s.startswith("```"):
            j = i + 1
            buf = []
            while j < n and not raw[j].strip().startswith("```"):
                buf.append(raw[j])
                j += 1
            pdf.code_block(buf)
            i = j + 1
            continue
        # 表格(连续以 | 开头)
        if s.startswith("|"):
            block = []
            while i < n and raw[i].strip().startswith("|"):
                block.append(raw[i].strip())
                i += 1
            rows = []
            for b in block:
                cells = [c.strip() for c in b.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):  # 分隔行
                    continue
                rows.append(cells)
            pdf.md_table(rows)
            continue
        # 标题
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            pdf.heading(len(m.group(1)), m.group(2))
            i += 1
            continue
        if s in ("---", "***", "___"):
            pdf.hrule()
            i += 1
            continue
        if re.match(r"^([-*]|\d+\.)\s+", s):
            pdf.bullet(re.sub(r"^([-*]|\d+\.)\s+", "", s))
            i += 1
            continue
        if s.startswith(">"):
            pdf.para("  " + s.lstrip("> "))
            i += 1
            continue
        if not s:
            pdf.ln(2)
            i += 1
            continue
        pdf.para(s)
        i += 1
    pdf.output(pdf_path)
    return pdf.page


def build_zip(zip_path: str):
    skip_dirs = {".git", "repos", "results", "submission", "__pycache__", "backups",
                 ".pytest_cache", "node_modules", ".idea", ".vscode"}
    skip_ext = {".pyc", ".tar.gz", ".zip"}
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in skip_dirs and not d.endswith(".egg-info")]
            for fn in files:
                if os.path.splitext(fn)[1] in skip_ext or fn == ".env":  # 不打包密钥
                    continue
                fp = os.path.join(base, fn)
                if os.path.getsize(fp) > 5_000_000:            # 跳过 >5MB 大文件
                    continue
                z.write(fp, os.path.relpath(fp, ROOT))
                n += 1
    return n


def main() -> int:
    if not os.path.isfile(CJK_FONT):
        print(f"缺少 CJK 字体 {CJK_FONT}")
        return 2
    os.makedirs(OUT, exist_ok=True)
    jobs = [("REPORT.md", f"creative_{TEAM}_report.pdf", 6),
            ("guide.md", f"creative_{TEAM}_guide.pdf", None),
            ("DISCLOSURE.md", f"creative_{TEAM}_disclosure.pdf", 1)]
    for md, out, limit in jobs:
        pages = render(os.path.join(ROOT, md), os.path.join(OUT, out))
        warn = ""
        if limit and pages > limit:
            warn = f"  ⚠ 超出建议 {limit} 页,需精简!"
        print(f"  {out:<38} {pages} 页{warn}")
    zpath = os.path.join(OUT, f"creative_{TEAM}_code.zip")
    nz = build_zip(zpath)
    print(f"  creative_{TEAM}_code.zip{'':<20} {nz} 个文件, {os.path.getsize(zpath)//1024} KB")
    print(f"\n产物在 {OUT}/ ;视频 MP4 需另行录制(见 VIDEO_SCRIPT.md)。")
    print("Docker 镜像导出:docker build -f docker/Dockerfile -t creative_%s:v1 . && "
          "docker save creative_%s:v1 | gzip > submission/creative_%s_v1.tar.gz" % (TEAM, TEAM, TEAM))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
