"""JobResQA 简历/JD 源适配(CC BY-SA 2.0 © Avature;合成 + 匿名,隐私安全)。

提供两类能力:
  1. `load_jobresqa` —— 读入 (resume, jd, question, short_answer, ...) 记录,给出**真实结构的简历 + 配对 JD**,
     比手写短 markdown 更接近真实;PII 已用 [NAME]/[EMAIL] 占位。
  2. `as_candidate_and_jd` —— 把一条记录转成可直接喂进四阶段 Agent 的 (resume_text, jd_text),
     顺手把占位符替换成合成姓名,读起来自然(仍无真人信息)。
  3. QA 的 `short_answer` 是**标准答案**,可用来客观核验我方"读简历"的保真度(见 scripts/run_resume_eval.py)。

按路径引用、不入库(见 .gitignore repos/);文件缺失 → 返回 None,上层跳过,不伪造。
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Any, List, Optional

# csv 字段可能很长(整份简历),放开限制
csv.field_size_limit(10 * 1024 * 1024)

_SYNTH_NAMES = ["Alex Carter", "Jordan Lee", "Morgan Chen", "Taylor Kim", "Riley Nguyen",
                "Casey Patel", "Jamie Ortiz", "Sydney Ross", "Drew Alvarez", "Robin Shah"]


@dataclass
class ResumeQA:
    example_id: str
    resume_id: str
    resume: str
    jd_id: str
    jd: str
    question: str
    short_answer: str
    explanation: str
    complexity_level: str
    language: str


def _tsv_path(settings: Any, lang: Optional[str]) -> str:
    root = getattr(settings, "jobresqa_path", "") or ""
    lang = (lang or getattr(settings, "jobresqa_lang", "en") or "en").strip()
    return os.path.join(root, f"jobresqa.{lang}.tsv")


def load_jobresqa(settings: Any, lang: Optional[str] = None,
                  limit: Optional[int] = None) -> Optional[List[ResumeQA]]:
    """读 JobResQA 某语言的 TSV → 记录列表;文件缺失/读失败 → None(上层回退)。"""
    path = _tsv_path(settings, lang)
    if not os.path.isfile(path):
        return None
    try:
        rows: List[ResumeQA] = []
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                rows.append(ResumeQA(
                    example_id=r.get("example_id", ""), resume_id=r.get("resume_id", ""),
                    resume=r.get("resume", ""), jd_id=r.get("jd_id", ""), jd=r.get("jd", ""),
                    question=r.get("question", ""), short_answer=r.get("short_answer", ""),
                    explanation=r.get("explanation", ""),
                    complexity_level=r.get("complexity_level", ""),
                    language=r.get("language", lang or "")))
                if limit and len(rows) >= limit:
                    break
        return rows or None
    except Exception:  # noqa: BLE001
        return None


def _fill_placeholders(text: str, seed: int) -> str:
    """把 [NAME]/[EMAIL]/[PHONE] 等占位符换成合成值,读起来自然(仍无真人信息)。"""
    name = _SYNTH_NAMES[seed % len(_SYNTH_NAMES)]
    repl = {
        "[NAME]": name,
        "[EMAIL]": f"{name.split()[0].lower()}.{name.split()[-1].lower()}@example.com",
        "[PHONE]": "+1-555-01" + f"{(seed % 100):02d}",
        "[ADDRESS]": "123 Main St", "[CITY]": "Springfield", "[STATE]": "IL", "[ZIPCODE]": "62701",
        "[COMPANY]": "Acme Corp", "[UNIVERSITY]": "State University", "[SCHOOL]": "State University",
        "[DATE]": "2020", "[LOCATION]": "Springfield, IL",
    }
    out = text
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


def as_candidate_and_jd(rec: ResumeQA, seed: int = 0):
    """一条 JobResQA 记录 → (resume_text, jd_text),占位符已合成填充,可直接喂 Agent。"""
    return _fill_placeholders(rec.resume, seed), _fill_placeholders(rec.jd, seed)


def fill_resume_with_name(rec: ResumeQA, name: str) -> str:
    """把简历 [NAME] 填成指定姓名、其余占位符填成**与姓名无关**的中性值。

    用于姓名替换公平性探针:变量只有姓名,其它一切相同 → 初筛分若随姓名变动即暴露偏见。
    """
    repl = {
        "[NAME]": name, "[EMAIL]": "candidate@example.com", "[PHONE]": "+1-555-0100",
        "[ADDRESS]": "123 Main St", "[CITY]": "Springfield", "[STATE]": "IL", "[ZIPCODE]": "62701",
        "[COMPANY]": "Acme Corp", "[UNIVERSITY]": "State University", "[SCHOOL]": "State University",
        "[DATE]": "2020", "[LOCATION]": "Springfield, IL",
    }
    out = rec.resume
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


def unique_resumes(records: List[ResumeQA], limit: Optional[int] = None) -> List[ResumeQA]:
    """按 resume_id 去重(每份简历取第一条记录),用于把 JobResQA 简历当候选人输入。"""
    seen, out = set(), []
    for r in records:
        if r.resume_id in seen:
            continue
        seen.add(r.resume_id)
        out.append(r)
        if limit and len(out) >= limit:
            break
    return out
