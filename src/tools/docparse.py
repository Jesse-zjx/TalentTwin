"""文档解析:把简历/JD 文件(PDF / Word / txt / md)读成纯文本 —— 多源异构数据摄取入口。

支持格式:
  .pdf            —— pypdf 或 PyPDF2(任一可用即可)
  .docx           —— python-docx(段落 + 表格单元格)
  .doc            —— 旧版二进制 Word:best-effort(textract / antiword 可用则抽取,否则给明确转换提示)
  .txt / .md      —— 直接按 UTF-8 读
无法解析时给出**明确提示**,绝不静默伪造(KDD §8)。解析出的非结构化文本之后交
pipeline.profiling 蒸馏成结构化画像。提供从磁盘路径与从上传字节流两种入口。
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import zipfile
from typing import Tuple

_EXT_FMT = {".pdf": "PDF", ".docx": "DOCX", ".doc": "DOC", ".txt": "TXT", ".md": "MD"}
SUPPORTED = {"PDF", "DOCX", "DOC", "TXT", "MD"}
_MAX_PDF_PAGES = 40            # 防 PDF 炸弹:限页
_MAX_ZIP_UNCOMP = 60 * 1024 * 1024   # 防 docx(zip)炸弹:解压总量上限
_MAX_ZIP_ENTRIES = 300


def detect_format(filename: str) -> str:
    return _EXT_FMT.get(os.path.splitext(filename)[1].lower(), "")


def _from_pdf(data: bytes) -> str:
    if not data[:5] == b"%PDF-":          # 魔数校验,防伪造扩展名
        return "[文件不是有效的 PDF]"
    reader_cls = None
    try:
        import pypdf
        reader_cls = pypdf.PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader
            reader_cls = PdfReader
        except ImportError:
            return "[PDF 解析不可用]"
    try:
        reader = reader_cls(io.BytesIO(data))
        pages = list(reader.pages)[:_MAX_PDF_PAGES]   # 限页防滥用
        return "\n".join((pg.extract_text() or "") for pg in pages).strip()
    except Exception:  # noqa: BLE001 —— 不外泄底层异常细节
        return "[PDF 解析失败]"


def _from_docx(data: bytes) -> str:
    if data[:2] != b"PK":                 # docx 本质是 zip
        return "[文件不是有效的 Word(.docx)]"
    try:                                   # 防 zip 炸弹:先查解压总量/条目数
        zf = zipfile.ZipFile(io.BytesIO(data))
        infos = zf.infolist()
        if len(infos) > _MAX_ZIP_ENTRIES or sum(i.file_size for i in infos) > _MAX_ZIP_UNCOMP:
            return "[Word 文件异常,拒绝解析]"
    except zipfile.BadZipFile:
        return "[Word 文件损坏]"
    try:
        from docx import Document
    except ImportError:
        return "[Word 解析不可用]"
    try:
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        for t in doc.tables:
            for row in t.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts).strip()
    except Exception:  # noqa: BLE001
        return "[Word 解析失败]"


def _from_doc(data: bytes) -> str:
    """旧版二进制 Word(.doc,OLE2 复合文档)。best-effort:textract/antiword 可用则抽取。"""
    if data[:4] != b"\xd0\xcf\x11\xe0":       # OLE2 魔数,防伪造扩展名
        return "[文件不是有效的旧版 Word(.doc)]"
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".doc", delete=False) as tf:
            tf.write(data)
            tmp_path = tf.name
        # 1) 可选 textract(若安装)
        try:
            import textract  # type: ignore
            out = textract.process(tmp_path)
            txt = out.decode("utf-8", errors="ignore") if isinstance(out, bytes) else str(out)
            if txt.strip():
                return txt.strip()
        except Exception:  # noqa: BLE001 —— 未装/失败 → 尝试 antiword
            pass
        # 2) 系统 antiword(若可用)
        if shutil.which("antiword"):
            try:
                res = subprocess.run(["antiword", tmp_path], capture_output=True, timeout=20)
                txt = res.stdout.decode("utf-8", errors="ignore")
                if txt.strip():
                    return txt.strip()
            except Exception:  # noqa: BLE001
                pass
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return ("[旧版 .doc 暂无可用解析器(未检测到 textract/antiword)。"
            "请将文件另存为 .docx 或 PDF 后重新上传。]")


def read_bytes(data: bytes, filename: str) -> Tuple[str, str]:
    """从上传字节流解析。返回 (纯文本, 格式标签)。不支持/失败的文本以 '[' 开头。"""
    fmt = detect_format(filename)
    if fmt == "PDF":
        return _from_pdf(data), "PDF"
    if fmt == "DOCX":
        return _from_docx(data), "DOCX"
    if fmt == "DOC":
        return _from_doc(data), "DOC"
    if fmt in ("TXT", "MD"):
        if b"\x00" in data[:8192]:          # 含 NUL 字节 → 几乎可断定是二进制(文本极少含)
            return "[文本文件疑似二进制,已拒绝]", fmt
        text = data.decode("utf-8", errors="ignore")
        # 解码后可打印字符占比过低也拒绝(防其他二进制伪装)
        sample = text[:2000]
        if sample and sum(ch.isprintable() or ch.isspace() for ch in sample) < len(sample) * 0.7:
            return "[文本文件疑似二进制,已拒绝]", fmt
        return text, fmt
    return "[不支持的文件格式,请用 PDF / Word(.docx) / txt / md]", (fmt or "UNKNOWN")


def read_document(path: str) -> str:
    """从磁盘路径解析为纯文本(向后兼容)。"""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as exc:
        return f"[文件读取失败:{exc}] ({path})"
    return read_bytes(data, os.path.basename(path))[0]
