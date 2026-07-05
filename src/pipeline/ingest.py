"""多源数据接入 / 清洗 / 校验 / 融合(KDD「复杂数据分析」的数据工程层)。

把异构数据源蒸馏成可分析的统一记录,并产出**数据质量报告**:
  源1 简历(非结构化文本) resumes/<cid>.md
  源2 结构化档案 + 在线测评分 candidates.json(技能/年限/教育/5维分)
  源3 历史入职数据 onboarding.csv(校准用,见 analytics.calibrate)

数据处理动作(真实数据工程):去重 → 缺失值填补(列均值) → 越界钳制 → 类型校正 → 融合
(简历⊕结构化⊕测评)→ 计算可比的综合测评分。``quality_report_reference`` 是金标准,
data_analyst 让 Agent 在沙盒用 execute_python 复算并交叉核验(framework §B)。
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np

DIMS = ["tech", "problem_solving", "learning", "communication", "ownership"]
_DIM_W = {"tech": 0.30, "problem_solving": 0.25, "learning": 0.15,
          "communication": 0.15, "ownership": 0.15}


def load_cohort(cohort_dir: str) -> Dict[str, Any]:
    """加载多源数据。返回 {raw, sources, onboarding_csv}。raw 为原始(含脏数据)记录。"""
    from ..tools import docparse
    cj = os.path.join(cohort_dir, "candidates.json")
    raw: List[Dict[str, Any]] = json.load(open(cj, encoding="utf-8")) if os.path.exists(cj) else []
    resume_dir = os.path.join(cohort_dir, "resumes")
    n_resume = 0
    fmt_dist: Dict[str, int] = {}
    for r in raw:
        cid = r.get("candidate_id")
        found = None
        for ext in (".md", ".txt", ".docx", ".pdf"):   # 多格式简历:任一存在即解析
            p = os.path.join(resume_dir, f"{cid}{ext}")
            if os.path.exists(p):
                found = p
                break
        if found:
            r["resume_text"] = docparse.read_document(found)   # PDF/Word/txt/md → 纯文本
            fmt = docparse.detect_format(found)
            fmt_dist[fmt] = fmt_dist.get(fmt, 0) + 1
            n_resume += 1
        else:
            r.setdefault("resume_text", "")
    # 规范单一历史源:data/cohort_history.csv(与 web seed / eval harness 同一文件)
    onboarding = os.path.join(os.path.dirname(cohort_dir), "cohort_history.csv")
    n_hist = (sum(1 for _ in open(onboarding, encoding="utf-8")) - 1) if os.path.exists(onboarding) else 0
    fmt_str = "、".join(f"{k}×{v}" for k, v in sorted(fmt_dist.items())) or "无"
    sources = [
        {"name": "简历(非结构化文本,多格式)", "format": fmt_str, "rows": n_resume, "path": "resumes/*.{md,txt,docx,pdf}"},
        {"name": "结构化档案 + 在线测评", "format": "JSON", "rows": len(raw), "path": "candidates.json"},
        {"name": "历史入职数据(校准)", "format": "CSV", "rows": n_hist, "path": "../cohort_history.csv"},
    ]
    return {"raw": raw, "sources": sources, "onboarding_csv": onboarding, "formats": fmt_dist}


def quality_report_reference(raw: List[Dict[str, Any]]) -> Dict[str, Any]:
    """数据质量金标准:重复、缺失率(按维度)、越界、可分析行数。"""
    n = len(raw)
    seen, dup_ids = set(), []
    for r in raw:
        cid = r.get("candidate_id")
        if cid in seen:
            dup_ids.append(cid)
        seen.add(cid)
    missing = {d: 0 for d in DIMS}
    out_of_range = 0
    for r in raw:
        ts = r.get("test_scores", {}) or {}
        for d in DIMS:
            v = ts.get(d)
            if v is None:
                missing[d] += 1
            else:
                try:
                    if not (0.0 <= float(v) <= 100.0):
                        out_of_range += 1
                except (TypeError, ValueError):
                    missing[d] += 1
    total_cells = max(1, n * len(DIMS))
    return {
        "n_raw": n,
        "unique": len(seen),
        "duplicates": len(dup_ids),
        "duplicate_ids": dup_ids,
        "missing_by_dim": missing,
        "missing_total": int(sum(missing.values())),
        "missing_rate": round(sum(missing.values()) / total_cells, 4),
        "out_of_range": out_of_range,
    }


def clean_and_fuse(raw: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """清洗 + 融合:去重(保留首条)→ 越界钳制 → 缺失按列均值填补 → 综合分。返回 (records, steps)。"""
    steps = {"dedup_removed": 0, "clamped": 0, "imputed": 0}
    # 1) 去重(按 candidate_id 保留首条)
    seen, dedup = set(), []
    for r in raw:
        cid = r.get("candidate_id")
        if cid in seen:
            steps["dedup_removed"] += 1
            continue
        seen.add(cid)
        dedup.append(json.loads(json.dumps(r)))  # 深拷贝,避免改原始
    # 2) 越界钳制 + 收集列值算均值(用于填补)
    col_vals: Dict[str, List[float]] = {d: [] for d in DIMS}
    for r in dedup:
        ts = r.setdefault("test_scores", {})
        for d in DIMS:
            v = ts.get(d)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                ts[d] = None
                continue
            if not math.isfinite(fv):          # NaN/Inf 当缺失处理(不污染列均值)
                ts[d] = None
                continue
            if fv < 0 or fv > 100:
                fv = min(100.0, max(0.0, fv))
                ts[d] = round(fv, 1)
                steps["clamped"] += 1
            col_vals[d].append(fv)
    col_mean = {d: (round(float(np.mean(col_vals[d])), 1) if col_vals[d] else 60.0) for d in DIMS}
    # 3) 缺失按列均值填补 + 4) 综合分
    for r in dedup:
        ts = r["test_scores"]
        r["imputed_dims"] = []               # 重建,避免复用上游同名字段
        for d in DIMS:
            if ts.get(d) is None:
                ts[d] = col_mean[d]
                r["imputed_dims"].append(d)
                steps["imputed"] += 1
        comp = sum(_DIM_W[d] * float(ts[d]) for d in DIMS)
        r["assessment_score"] = round(comp, 1) if math.isfinite(comp) else 60.0
    return dedup, steps
