"""验证与自纠：四类核验闭环(framework §F)。

1. 证据接地：有分必须有(已接地的)转写证据；
2. 代答守卫：检测面试官是否泄题/代答(影响测量效度)；
3. RAG 简历↔回答一致性：抽取候选人自述背景声明 → 检索简历证据 →
   判 supported/contradicted/unmentioned；矛盾升为 critical 并附检索片段，触发人工复核；
4. 置信度门控：低置信路由人工复核。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..config import Settings
from ..llm import LLMClient, build_messages
from ..schemas import (CandidateProfile, DimensionScore, InterviewTranscript,
                       TraceEvent, VerificationFinding)
from ..tools.retrieval import DocRetriever, tokenize

# 代答/泄题标志词
_LEAK_MARKERS = [
    "正确答案", "标准答案", "答案是", "你应该回答", "你应该说", "可以这样回答",
    "我来替你", "我帮你答", "提示一下答案", "其实就是", "也就是说应该",
    "正确的做法是", "正解是",
]
# 自述背景声明标志(mock 抽取用)
_CLAIM_MARKERS = [
    "我有", "我曾", "我负责", "我做过", "我主导", "我参与", "我带领", "我开发",
    "我设计", "我搭建", "我精通", "我熟练", "我毕业", "我在", "我使用", "经验",
    "我管理", "年经验", "我领导",
]


@dataclass
class VerifyResult:
    findings: List[VerificationFinding] = field(default_factory=list)
    overall_confidence: float = 0.0
    needs_human_review: bool = False
    has_critical: bool = False


def _parse_years(text: str) -> Optional[float]:
    """解析"经验时长(年)"取最大值。支持 X年 / X年半 / 半年 / X个月 / 英文 X(+) years。

    关键:排除像日历年份(1900~2100)的"年"匹配(如 2021年),避免把日期误读成 2021 年经验。
    """
    vals: List[float] = []
    if "半年" in text:
        vals.append(0.5)
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*年(半)?", text):
        v = float(m.group(1))
        if 1900 <= v <= 2100 and not m.group(2):   # 日历年份(且非"X年半")→ 跳过
            continue
        vals.append(v + (0.5 if m.group(2) else 0.0))
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*个?月", text):
        vals.append(float(m.group(1)) / 12.0)
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", text, re.I):
        vals.append(float(m.group(1)))
    return max(vals) if vals else None


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"[。！？!?\n;；]", text)
    return [p.strip() for p in parts if len(p.strip()) >= 4]


class Verifier:
    def __init__(self, settings: Settings, llm: Optional[LLMClient] = None):
        self.settings = settings
        self.llm = llm or LLMClient(settings)
        self.trace: List[TraceEvent] = []

    # ------------------------------------------------------------------ #
    def verify(
        self,
        transcript: InterviewTranscript,
        dimension_scores: List[DimensionScore],
        profile: Optional[CandidateProfile] = None,
    ) -> VerifyResult:
        findings: List[VerificationFinding] = []
        findings += self._check_evidence_grounding(dimension_scores)
        findings += self._check_answer_leak(transcript)
        if self.settings.enable_consistency and profile and profile.documents:
            findings += self._check_rag_consistency(transcript, profile)
        findings = self._dedup_findings(findings)   # 去重:同类同文的告警只留一条(避免重复扣分/刷屏)

        has_critical = any(f.severity == "critical" for f in findings)

        # 置信度门控
        overall_conf = self._aggregate_confidence(dimension_scores, findings)
        gate_triggered = overall_conf < self.settings.confidence_review_threshold
        if gate_triggered:
            findings.append(VerificationFinding(
                type="confidence_gate", severity="warning",
                message=f"总体置信度 {overall_conf:.2f} 低于阈值 "
                        f"{self.settings.confidence_review_threshold:.2f}，建议人工复核。",
            ))

        needs_review = has_critical or gate_triggered
        self.trace.append(TraceEvent(
            stage="verify", kind="verify",
            summary=f"核验完成：发现{len(findings)}项，critical={has_critical}，"
                    f"置信={overall_conf:.2f}，人工复核={needs_review}",
            detail={"n_findings": len(findings), "has_critical": has_critical},
        ))
        return VerifyResult(findings=findings, overall_confidence=overall_conf,
                            needs_human_review=needs_review, has_critical=has_critical)

    # --- 1. 证据接地 -------------------------------------------------- #
    def _check_evidence_grounding(self, scores: List[DimensionScore]) -> List[VerificationFinding]:
        out: List[VerificationFinding] = []
        for ds in scores:
            if not ds.evidence:
                out.append(VerificationFinding(
                    type="evidence_grounding", severity="warning", dimension=ds.dimension,
                    message=f"维度「{ds.dimension}」给出分数 {ds.score} 但缺少转写证据。"))
                continue
            for ev in ds.evidence:
                if not ev.grounded:
                    out.append(VerificationFinding(
                        type="evidence_grounding", severity="warning", dimension=ds.dimension,
                        turn_index=ev.turn_index,
                        message=f"维度「{ds.dimension}」的证据未接地：所引原话未出现在轮次"
                                f"{ev.turn_index}中。",
                        evidence_snippet=ev.quote[:80]))
        return out

    # --- 2. 代答守卫 -------------------------------------------------- #
    def _check_answer_leak(self, transcript: InterviewTranscript) -> List[VerificationFinding]:
        out: List[VerificationFinding] = []
        turns = transcript.turns
        for i, t in enumerate(turns):
            if t.speaker != "interviewer":
                continue
            if t.move == "teach":      # learn-then-apply 讲概念属题目设计,非泄题,跳过
                continue
            # (a) 标志词命中
            for mk in _LEAK_MARKERS:
                if mk in t.text:
                    out.append(VerificationFinding(
                        type="answer_leak", severity="warning", turn_index=t.index,
                        message=f"面试官轮次{t.index}疑似泄题/代答(命中「{mk}」)，影响测量效度。",
                        evidence_snippet=t.text[:80]))
                    break
            # (b) 候选人下一轮高度复述面试官 → 带节奏
            if i + 1 < len(turns) and turns[i + 1].speaker == "candidate":
                a, b = set(tokenize(t.text)), set(tokenize(turns[i + 1].text))
                if len(t.text) > 40 and a and b:
                    jacc = len(a & b) / len(a | b)
                    if jacc >= 0.6:
                        out.append(VerificationFinding(
                            type="answer_leak", severity="info", turn_index=t.index,
                            message=f"候选人轮次{turns[i+1].index}与面试官轮次{t.index}"
                                    f"高度重合(Jaccard={jacc:.2f})，疑似被带节奏。",
                            evidence_snippet=turns[i + 1].text[:80]))
        return out

    # --- 3. RAG 简历↔回答一致性 --------------------------------------- #
    def _extract_claims(self, transcript: InterviewTranscript) -> List[Dict]:
        """抽取候选人自述背景声明(带轮次)。"""
        claims: List[Dict] = []
        if self.settings.is_mock:
            for t in transcript.candidate_turns():
                for sent in _split_sentences(t.text):
                    if any(mk in sent for mk in _CLAIM_MARKERS):
                        claims.append({"turn_index": t.index, "claim": sent})
            return claims
        # deepseek：让 LLM 抽取事实性背景声明
        convo = "\n".join(f"[轮次{t.index}] {t.text}" for t in transcript.candidate_turns())
        try:
            data = self.llm.complete_json(build_messages(
                "你抽取候选人自述的**可核查事实性背景声明**(工作年限/项目/技能/学历等)。只输出 JSON。",
                f"转写(仅候选人)：\n{convo}\n\n"
                '只输出 JSON 数组：[{"turn_index": <int>, "claim": "<一句话声明>"}]'),
                endpoint=self.settings.judge, task="extract_claims")
            return [{"turn_index": int(d["turn_index"]), "claim": str(d["claim"])}
                    for d in data if isinstance(d, dict) and "claim" in d]
        except Exception as exc:  # noqa: BLE001
            self.trace.append(TraceEvent(stage="verify", kind="note",
                                         summary=f"LLM 抽取声明失败，回退启发式：{exc}"))
            out = []
            for t in transcript.candidate_turns():
                for sent in _split_sentences(t.text):
                    if any(mk in sent for mk in _CLAIM_MARKERS):
                        out.append({"turn_index": t.index, "claim": sent})
            return out

    # 资历/规模夸大类标志(强声明，简历无据时升级为警告)
    _SENIORITY = ["主导", "精通", "带领", "领导", "PB", "大规模", "分布式", "数十亿",
                  "千万", "百万", "专家", "资深", "架构", "负责人"]

    def _check_rag_consistency(self, transcript, profile: CandidateProfile) -> List[VerificationFinding]:
        retriever = DocRetriever(profile.documents,
                                 rerank=getattr(self.settings, "retrieval_rerank", ""),
                                 rerank_model=getattr(self.settings, "retrieval_rerank_model", ""))
        out: List[VerificationFinding] = []
        for c in self._extract_claims(transcript):
            claim = c["claim"]
            hits = retriever.retrieve(claim, top_k=3)
            best = hits[0] if hits else None
            best_score = best.score if best else 0.0
            snippet = best.text if best else ""

            claim_years = _parse_years(claim)
            parsed = [(_parse_years(h.text), h) for h in hits]
            parsed_years = [(y, h) for (y, h) in parsed if y is not None]
            resume_years = max((y for y, _ in parsed_years), default=None)
            is_strong = (claim_years is not None) or any(w in claim for w in self._SENIORITY)

            # 判定 supported / contradicted / unmentioned
            if claim_years is not None and resume_years is not None and \
                    claim_years > resume_years * 1.5 + 0.5:
                # 资历数值冲突 → 矛盾(critical)
                snippet = min(parsed_years, key=lambda t: t[0])[1].text
                out.append(VerificationFinding(
                    type="rag_consistency", severity="critical", turn_index=c["turn_index"],
                    message=f"简历↔回答矛盾：声明「{claim}」与简历资历不符"
                            f"(自述约{claim_years:.1f}年，简历最多约{resume_years:.2f}年)，触发人工复核。",
                    evidence_snippet=snippet[:120]))
            elif claim_years is not None and resume_years is not None:
                pass  # 资历数值一致，简历佐证 → supported，无需告警
            elif best_score >= 0.35:
                pass  # 关键词强重叠，简历印证 → supported
            elif is_strong and best_score < 0.18:
                # 强声明(资历/规模/精通)但简历几乎无据 → 警告(疑似夸大/造假)
                out.append(VerificationFinding(
                    type="rag_consistency", severity="warning", turn_index=c["turn_index"],
                    message=f"简历未印证强声明「{claim}」(检索匹配度 {best_score:.2f})，建议追问/核实。",
                    evidence_snippet=snippet[:120]))
            # 其余(普通声明、弱重叠)视为 unmentioned，不产生噪声告警
        return out

    # --- 4. 置信度门控 ------------------------------------------------ #
    @staticmethod
    def _dedup_findings(findings: List[VerificationFinding]) -> List[VerificationFinding]:
        """按 (type, message) 去重,保留首条并累计出现次数(重复只扣一次分、只展示一条)。"""
        seen: Dict[str, VerificationFinding] = {}
        counts: Dict[str, int] = {}
        for f in findings:
            key = f"{f.type}||{f.message}"
            counts[key] = counts.get(key, 0) + 1
            if key not in seen:
                seen[key] = f
        out: List[VerificationFinding] = []
        for key, f in seen.items():
            if counts[key] > 1 and "(共" not in f.message:
                f.message = f"{f.message}(共 {counts[key]} 处)"
            out.append(f)
        return out

    def _aggregate_confidence(self, scores: List[DimensionScore],
                              findings: List[VerificationFinding]) -> float:
        base = (sum(ds.confidence for ds in scores) / len(scores)) if scores else 0.0
        # 未接地证据/critical 扣分
        penalty = 0.0
        for f in findings:
            if f.severity == "critical":
                penalty += 0.25
            elif f.severity == "warning":
                penalty += 0.07
        return round(max(0.0, min(1.0, base - penalty)), 4)
