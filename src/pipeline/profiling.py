"""阶段1:画像生成 —— 多源非结构化数据理解(简历文档 + JD 文档 → 结构化画像)。

KDD 7.1/7.3:把非结构化文本(多数据源)蒸馏成可计算的结构化画像 + 隐性特质(带证据)。
mock 走确定性启发式(零网络可复现);deepseek 走 LLM 抽取(失败回退启发式)。
简历按葛韩杰方案抽取:基本信息/简介/教育/经历/技能/成果证明 + 隐性特质。
"""

from __future__ import annotations

import re
from typing import List, Optional

from ..config import Settings
from ..llm import LLMClient, build_messages
from ..schemas import CandidateProfile, RoleSpec, TraitSignal

_SKILL_VOCAB = [
    "python", "sql", "pandas", "numpy", "scipy", "spark", "hadoop", "hive", "flink",
    "airflow", "etl", "tableau", "powerbi", "excel", "pytorch", "tensorflow", "sklearn",
    "java", "go", "scala", "linux", "docker", "kubernetes", "git", "数据清洗", "数据分析",
    "数据建模", "机器学习", "深度学习", "可视化", "统计", "ab测试", "特征工程", "数据治理",
]
_EDU_MARKERS = ["本科", "硕士", "博士", "大学", "学院", "学士", "在读", "毕业"]
_ACH_MARKERS = ["获奖", "专利", "论文", "成果", "第一", "冠军", "竞赛", "证书", "开源",
                "star", "kaggle", "acm", "国家级", "省级", "奖学金", "发表"]
_TRAIT_MARKERS = {
    "collaboration": (["协作", "团队", "跨部门", "对齐", "配合"], "collaborative"),
    "ownership": (["负责", "主导", "推动", "owner", "落地", "上线"], "high"),
    "learning_agility": (["快速学习", "自学", "迁移", "举一反三", "钻研"], "high"),
    "communication_style": (["复盘", "汇报", "文档", "结构化", "同步"], "structured"),
}


def _scan(text: str, vocab: List[str]) -> List[str]:
    low = text.lower()
    return sorted({v for v in vocab if v.lower() in low})


def _lines(text: str) -> List[str]:
    return [ln.strip(" \t-*•·#") for ln in text.splitlines() if len(ln.strip()) >= 2]


def _basic_info(text: str) -> dict:
    info = {}
    m = re.search(r"[\w.+-]+@[\w.-]+\.\w+", text)
    if m:
        info["email"] = m.group(0)
    m = re.search(r"(1[3-9]\d{9})", text)
    if m:
        info["phone"] = m.group(1)
    return info


def parse_resume(text: str, candidate_id: str, name: str, settings: Settings,
                 llm: Optional[LLMClient] = None) -> CandidateProfile:
    lines = _lines(text)
    achievements = [ln for ln in lines if any(m in ln.lower() for m in _ACH_MARKERS)][:5]
    basic = _basic_info(text)
    years = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*年", text)
    if m:
        years = float(m.group(1))

    if settings.is_mock or llm is None:
        skills = _scan(text, _SKILL_VOCAB)
        edu = [ln for ln in lines if any(k in ln for k in _EDU_MARKERS)][:3]
        exps = [ln for ln in lines if re.search(r"\d{4}|年|实习|项目|负责|公司", ln)][:6]
        summary = next((ln for ln in lines if len(ln) >= 8 and "简历" not in ln), "")[:120]
        return CandidateProfile(
            candidate_id=candidate_id, name=name, summary=summary, skills=skills,
            experiences=exps, education=edu, documents=[text],
            basic_info=basic, achievements=achievements,
            traits=_extract_traits_heuristic(text),
            explicit={"years_experience": years} if years is not None else {})
    try:
        # 隐私:外送 LLM 前对简历做 PII 脱敏(本地 documents 仍留原文,供检索/接地)
        from ..privacy import mask_pii
        llm_text, pii = mask_pii(text, getattr(settings, "pii_masking", True))
        if pii:
            llm.note("privacy", f"简历外送 LLM 前已脱敏 PII:{pii}", **pii)
        data = llm.complete_json(build_messages(
            "你把简历抽取成结构化 JSON,字段齐全。只输出 JSON。",
            f"简历:\n{llm_text}\n\n输出 JSON:{{\"summary\":\"\",\"skills\":[],\"experiences\":[],"
            f"\"education\":[],\"achievements\":[],\"years_experience\":<数或null>}}"),
            endpoint=settings.judge, task="extract_profile")
        return CandidateProfile(
            candidate_id=candidate_id, name=name,
            summary=str(data.get("summary", ""))[:200],
            skills=[str(s) for s in (data.get("skills") or [])],
            experiences=[str(s) for s in (data.get("experiences") or [])],
            education=[str(s) for s in (data.get("education") or [])],
            achievements=[str(s) for s in (data.get("achievements") or achievements)],
            documents=[text], basic_info=basic, traits=_extract_traits_heuristic(text),
            explicit={"years_experience": data.get("years_experience", years)})
    except Exception:  # noqa: BLE001 —— 回退启发式
        s2 = Settings(); s2.mode = "mock"
        return parse_resume(text, candidate_id, name, s2)


def _extract_traits_heuristic(text: str) -> List[TraitSignal]:
    out: List[TraitSignal] = []
    for tid, (markers, value) in _TRAIT_MARKERS.items():
        hit = next((m for m in markers if m in text), None)
        if hit:
            idx = text.find(hit)
            quote = text[max(0, idx - 10): idx + 30].strip()
            out.append(TraitSignal(
                trait_id=tid, value=value, confidence=0.5, polarity="positive",
                evidence=[{"source": "resume", "quote": quote, "rationale": f"命中「{hit}」"}],
                inferred_from="resume"))
    return out


def _clean_title(title: str) -> str:
    """岗位名清洗:去 markdown/结尾括注(JD等)、多别名取第一个(展示更干净)。"""
    t = (title or "").strip().lstrip("#＃ ").strip()
    t = re.sub(r"[（(]\s*(jd|job\s*description|职位描述|岗位描述)\s*[)）]\s*$", "", t, flags=re.I).strip()
    t = re.split(r"\s*[/｜|、]\s*", t)[0].strip()
    return t[:40] or "岗位"


def _parse_jd_heuristic(text: str, role_id: str) -> RoleSpec:
    lines = _lines(text)
    title = _clean_title(lines[0]) if lines else "岗位"
    must = [ln for ln in lines if re.search(r"(精通|熟练|掌握|必须|要求|须|至少|\d+\s*年)", ln)][:6]
    nice = [ln for ln in lines if re.search(r"(加分|优先|nice|了解|熟悉)", ln)][:4]
    seniority = ("senior" if re.search(r"高级|资深|senior|lead|[5-9]\s*年", text)
                 else "junior" if re.search(r"初级|应届|junior|实习", text) else "mid")
    wm = {}
    if re.search(r"每周|周会|对齐", text):
        wm["sync_cadence"] = "weekly_alignment"
    if re.search(r"日报|每日", text):
        wm["reporting"] = "daily"
    if re.search(r"远程|混合|hybrid|remote", text):
        wm["remote"] = "hybrid"
    return RoleSpec(role_id=role_id, title=title, summary=text, must_have=must,
                    nice_to_have=nice, seniority=seniority, work_mode=wm)


def parse_jd(text: str, role_id: str, settings: Settings,
             llm: Optional[LLMClient] = None) -> RoleSpec:
    """JD 文本 → RoleSpec。mock 启发式;deepseek 真实 LLM 解析(失败回退)。"""
    if settings.is_mock or llm is None:
        return _parse_jd_heuristic(text, role_id)
    try:
        data = llm.complete_json(build_messages(
            "你把岗位 JD 解析成结构化 JSON。只输出 JSON。",
            f"JD:\n{text}\n\n输出 JSON:{{\"title\":\"\",\"must_have\":[],\"nice_to_have\":[],"
            f"\"seniority\":\"junior|mid|senior|lead\",\"work_mode\":{{}},\"team_context\":\"\"}}"),
            endpoint=settings.judge, task="parse_jd")
        return RoleSpec(role_id=role_id, title=_clean_title(str(data.get("title", ""))),
                        summary=text,
                        must_have=[str(s) for s in (data.get("must_have") or [])],
                        nice_to_have=[str(s) for s in (data.get("nice_to_have") or [])],
                        seniority=str(data.get("seniority", "mid")),
                        work_mode=data.get("work_mode") or {},
                        team_context=str(data.get("team_context", "")))
    except Exception:  # noqa: BLE001
        return _parse_jd_heuristic(text, role_id)


def fuse_profile(profile: CandidateProfile, transcript, settings: Settings) -> CandidateProfile:
    """面试后融合:用交互证据补强/修正隐性特质(inferred_from=fusion)。"""
    text = "\n".join(t.text for t in transcript.candidate_turns())
    fused = {t.trait_id: t for t in profile.traits}
    for tid, (markers, value) in _TRAIT_MARKERS.items():
        hit = next((m for m in markers if m in text), None)
        if hit:
            ev = {"source": "interview", "quote": hit, "rationale": "面试交互印证"}
            if tid in fused:
                fused[tid].confidence = min(1.0, fused[tid].confidence + 0.3)
                fused[tid].evidence.append(ev)
                fused[tid].inferred_from = "fusion"
            else:
                fused[tid] = TraitSignal(trait_id=tid, value=value, confidence=0.55,
                                         polarity="positive", evidence=[ev], inferred_from="interview")
    profile.traits = list(fused.values())
    profile.profile_version = "v0-fused"
    return profile
