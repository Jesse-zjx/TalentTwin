"""阶段2:匹配筛选 —— 双画像(岗位↔候选人)显性硬需求对照 + 初筛门控。

两条判定路径:
- LLM 语义判定(默认,联网可用时):逐条 must-have 让模型基于语义等价判 matched/partial/missing
  (如"DataFrame 清洗经验"可满足"熟悉 pandas"),避免字面不匹配造成的误拒。
- token-overlap 回退(可复现、离线/失败兜底):逐条 must-have 判覆盖,给覆盖率与综合相似度。
低于阈值则不进入面试(节省成本——KDD 7.5)。
"""

from __future__ import annotations

import json
import re
from typing import List, Optional

from ..config import Settings
from ..schemas import CandidateProfile, MatchResult, RoleSpec
from ..tools.retrieval import tokenize


def _profile_tokens(profile: CandidateProfile) -> set:
    blob = " ".join(profile.skills + profile.experiences + profile.education
                     + profile.documents + [profile.summary])
    return set(t for t in tokenize(blob) if len(t) >= 2)  # len>=2 覆盖绝大多数技能词,避免单字噪声


def _profile_blob(profile: CandidateProfile, resume_text: str = "") -> str:
    """供 LLM 语义判定的简历文本:优先原文,回退结构化画像拼接。"""
    if resume_text and resume_text.strip():
        return resume_text.strip()[:3000]
    return " ".join(profile.skills + profile.experiences + profile.education
                    + [profile.summary]).strip()[:3000]


def _semantic_verdicts(role: RoleSpec, profile: CandidateProfile, resume_text: str,
                       settings: Settings, llm) -> Optional[List[dict]]:
    """让 LLM 逐条判断硬需求是否被满足(语义等价)。失败/离线返回 None 交回退。"""
    reqs = [r for r in role.must_have if r and r.strip()]
    if not reqs:
        return None
    blob = _profile_blob(profile, resume_text)
    if not blob:
        return None
    numbered = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(reqs))
    sys = ("你是严谨的招聘初筛助手。请基于**语义等价**逐条判断候选人简历是否满足岗位硬性要求,"
           "而非字面关键词匹配(例如'用 DataFrame 做数据清洗'可满足'熟悉 pandas';'带过团队'可满足'具备管理经验')。"
           "对每条要求给出 matched(明确满足)/partial(部分/相关但不充分)/missing(无证据)。"
           "只输出 JSON 数组,形如 [{\"i\":1,\"verdict\":\"matched\"}, ...],不要解释。")
    usr = f"【岗位硬性要求】\n{numbered}\n\n【候选人简历】\n{blob}"
    try:
        from ..llm import build_messages
        raw = llm.complete(
            build_messages(sys, usr),
            task="screen_match", temperature=0.0, max_tokens=500,
            retries=0, timeout=getattr(settings, "interview_llm_timeout", 30.0),
        )
    except Exception:  # noqa: BLE001 端点慢/挂/无 key → 回退 token 判定
        return None
    m = re.search(r"\[.*\]", raw or "", re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    by_idx = {}
    for o in arr if isinstance(arr, list) else []:
        try:
            i = int(o.get("i")) - 1
            v = str(o.get("verdict", "")).strip().lower()
            if 0 <= i < len(reqs) and v in ("matched", "partial", "missing"):
                by_idx[i] = v
        except Exception:  # noqa: BLE001
            continue
    if not by_idx:
        return None
    items: List[dict] = []
    for i, req in enumerate(reqs):
        items.append({"requirement": req, "verdict": by_idx.get(i, "missing"), "method": "llm"})
    return items


def match_requirements(role: RoleSpec, profile: CandidateProfile,
                       settings: Settings, resume_text: str = "", llm=None) -> MatchResult:
    ptoks = _profile_tokens(profile)

    # --- 路径A:LLM 语义判定(联网可用且非 mock) ---
    sem_items = None
    if llm is not None and (not settings.is_mock) and settings.has_llm_key:
        sem_items = _semantic_verdicts(role, profile, resume_text, settings, llm)

    if sem_items is not None:
        matched = sum(1 for it in sem_items if it["verdict"] == "matched")
        partial = sum(1 for it in sem_items if it["verdict"] == "partial")
        missing = sum(1 for it in sem_items if it["verdict"] == "missing")
        items = sem_items
    else:
        # --- 路径B:token-overlap 回退(确定性可复现) ---
        items = []
        matched = partial = missing = 0
        for req in role.must_have:
            rtoks = set(t for t in tokenize(req) if len(t) >= 2)
            if not rtoks:
                continue
            overlap = len(rtoks & ptoks) / len(rtoks)
            if overlap >= 0.6:
                verdict, matched = "matched", matched + 1
            elif overlap >= 0.25:
                verdict, partial = "partial", partial + 1
            else:
                verdict, missing = "missing", missing + 1
            items.append({"requirement": req, "verdict": verdict,
                          "overlap": round(overlap, 3), "method": "token"})

    total = matched + partial + missing
    if total > 0:
        coverage = (matched + 0.5 * partial) / total
    else:
        # JD 未解析出硬性要求 → 不可"无要求即通过";改用 JD 原文与画像的整体词重叠估覆盖
        jd_toks = set(t for t in tokenize(role.summary) if len(t) >= 2)
        coverage = (len(jd_toks & ptoks) / len(jd_toks)) if jd_toks else 0.0
    # 综合相似度:硬需求覆盖率 + 技能/经历整体词重叠
    nice_toks = set(t for r in role.nice_to_have for t in tokenize(r) if len(t) >= 2)
    nice_hit = (len(nice_toks & ptoks) / len(nice_toks)) if nice_toks else 0.0
    similarity = round(0.8 * coverage + 0.2 * nice_hit, 4)
    passed = similarity >= settings.match_gate_threshold

    return MatchResult(items=items, matched=matched, partial=partial, missing=missing,
                       total=total, coverage=round(coverage, 4), similarity=similarity,
                       passed_gate=passed)
