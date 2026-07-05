"""可解释决策报告(framework §G)。

汇总分数 + 证据 + 核验 → 推荐(advance/hold/reject，**用数据驱动阈值**) +
总体置信 + 是否人工复核 + 自然语言叙述。输出 AssessmentReport(JSON) 与 Markdown。

决策原则：
- 出现 critical 核验发现(如简历造假) → 绝不自动 advance，置 needs_human_review，推荐降为 hold；
- 否则按 0~100 总分相对数据驱动阈值带状判定：>=阈值→advance；<阈值-band→reject；居中→hold。
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

from ..config import Settings
from ..llm import LLMClient, build_messages
from ..schemas import (AssessmentReport, CalibrationResult, CandidateProfile,
                       CompetencyModel, DimensionScore, TraceEvent,
                       VerificationFinding)
from .verifier import VerifyResult


class Reporter:
    def __init__(self, settings: Settings, llm: Optional[LLMClient] = None):
        self.settings = settings
        self.llm = llm or LLMClient(settings)
        self.trace: List[TraceEvent] = []

    def build(
        self,
        *,
        profile: CandidateProfile,
        competency: CompetencyModel,
        dimension_scores: List[DimensionScore],
        total_0_100: float,
        ahp_cr: Optional[float],
        verify: VerifyResult,
        calibration: Optional[CalibrationResult],
        prior: Optional[Dict[str, Any]] = None,
    ) -> AssessmentReport:
        threshold = calibration.pass_threshold if calibration else 70.0
        std = calibration.std if (calibration and not math.isnan(calibration.std)) else 10.0
        band = max(3.0, 0.3 * std)

        # 带状判定
        if total_0_100 >= threshold:
            rec = "advance"
        elif total_0_100 < threshold - band:
            rec = "reject"
        else:
            rec = "hold"

        needs_review = verify.needs_human_review
        # critical → 不自动 advance，降为 hold 待人工复核
        if verify.has_critical and rec == "advance":
            rec = "hold"
        if needs_review and rec == "advance":
            rec = "hold"

        # 跨会话记忆:与同岗位历史对标(样本足够时)。仅作解释/漂移提示,不改动分数(保障公平)。
        if prior and prior.get("n", 0) >= 3 and prior.get("mean_total") is not None:
            hmean = float(prior["mean_total"])
            hstd = float(prior.get("std_total") or 0.0)
            delta = total_0_100 - hmean
            if abs(delta) >= max(12.0, 2.0 * hstd):
                verify.findings.append(VerificationFinding(
                    type="cohort_drift", severity="info",
                    message=f"相对同岗位历史(n={prior['n']}、均分{hmean:.1f})，本候选人总分 "
                            f"{total_0_100:.1f}（{'高' if delta > 0 else '低'}出 {abs(delta):.1f} 分），"
                            f"偏离较大,供人工参考。"))

        narrative = (self._narrative_llm if not self.settings.is_mock else self._narrative_template)(
            profile, competency, dimension_scores, total_0_100, threshold, rec, verify, prior
        )

        report = AssessmentReport(
            candidate_id=profile.candidate_id,
            candidate_name=profile.name,
            role=competency.role,
            dimension_scores=dimension_scores,
            total_score=total_0_100,
            max_total=100.0,
            recommendation=rec,
            confidence=verify.overall_confidence,
            needs_human_review=needs_review,
            findings=verify.findings,
            narrative=narrative,
            calibration=calibration,
            ahp_consistency_ratio=ahp_cr,
        )
        self.trace.append(TraceEvent(
            stage="report", kind="decision",
            summary=f"推荐={rec} 总分={total_0_100} 阈值={threshold} "
                    f"置信={verify.overall_confidence} 人工复核={needs_review}",
            detail={"recommendation": rec, "needs_human_review": needs_review}))
        return report

    # ------------------------------------------------------------------ #
    def _narrative_template(self, profile, competency, scores, total, threshold, rec, verify,
                            prior=None) -> str:
        rec_cn = {"advance": "建议进入下一轮", "hold": "暂缓/转人工复核", "reject": "暂不推荐"}[rec]
        lines = [
            f"候选人 {profile.name or profile.candidate_id} 应聘「{competency.role}」综合评估如下。",
            f"加权总分 {total:.1f}/100，数据驱动通过线 {threshold:.1f}，决策：{rec_cn}。",
        ]
        if prior and prior.get("n", 0) >= 3 and prior.get("mean_total") is not None:
            lines.append(f"(同岗位历史 {prior['n']} 人均分 {prior['mean_total']:.1f}、"
                         f"通过率 {prior.get('advance_rate', 0):.0%},本次相对历史"
                         f"{'偏高' if total >= prior['mean_total'] else '偏低'}。)")
        lines.append("各维度表现：")
        for ds in scores:
            ev = ds.evidence[0].quote if ds.evidence else "(无证据)"
            lines.append(f"  · {ds.dimension}：{ds.score}/{ds.max_score}，依据：「{ev[:40]}…」")
        crit = [f for f in verify.findings if f.severity == "critical"]
        if crit:
            lines.append("⚠ 关键核验发现(需人工复核)：")
            for f in crit:
                lines.append(f"  · {f.message}")
        warns = [f for f in verify.findings if f.severity == "warning"]
        if warns:
            lines.append(f"另有 {len(warns)} 项提醒(证据接地/代答/简历印证不足等)。")
        lines.append(f"总体置信度 {verify.overall_confidence:.2f}。")
        return "\n".join(lines)

    def _narrative_llm(self, profile, competency, scores, total, threshold, rec, verify,
                       prior=None) -> str:
        score_lines = "\n".join(
            f"- {ds.dimension}: {ds.score}/{ds.max_score} (置信{ds.confidence})，"
            f"证据：{ds.evidence[0].quote[:50] if ds.evidence else '无'}"
            for ds in scores)
        finding_lines = "\n".join(f"- [{f.severity}] {f.message}" for f in verify.findings) or "无"
        prior_line = ""
        if prior and prior.get("n", 0) >= 3 and prior.get("mean_total") is not None:
            prior_line = (f"\n同岗位历史对标：n={prior['n']}，均分={prior['mean_total']}，"
                          f"通过率={prior.get('advance_rate')}(可点评本次相对历史的高低,但不得据此改动分数)。")
        try:
            return self.llm.complete(build_messages(
                "你是招聘决策报告撰写者。基于给定的分数与核验结论，写一段中性、可解释、"
                "有据可循的中文决策叙述(150~250字)，不得编造未给出的事实。",
                f"岗位：{competency.role}\n候选人：{profile.name or profile.candidate_id}\n"
                f"加权总分(0~100)：{total}\n数据驱动通过线：{threshold}\n系统推荐：{rec}\n"
                f"总体置信度：{verify.overall_confidence}\n是否需人工复核：{verify.needs_human_review}\n"
                f"各维度：\n{score_lines}\n核验发现：\n{finding_lines}{prior_line}"),
                endpoint=self.settings.judge, task="narrative")
        except Exception as exc:  # noqa: BLE001
            self.trace.append(TraceEvent(stage="report", kind="note",
                                         summary=f"LLM 叙述失败，回退模板：{exc}"))
            return self._narrative_template(profile, competency, scores, total, threshold, rec, verify, prior)


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def report_to_json(report: AssessmentReport) -> str:
    return json.dumps(report.model_dump(), ensure_ascii=False, indent=2)


def report_to_markdown(report: AssessmentReport) -> str:
    rec_cn = {"advance": "✅ 进入下一轮", "hold": "⏸ 暂缓/人工复核", "reject": "❌ 暂不推荐"}
    md = [
        f"# 评估报告 · {report.candidate_name or report.candidate_id}",
        f"**岗位**：{report.role}　|　**候选人ID**：{report.candidate_id}",
        "",
        f"## 决策：{rec_cn.get(report.recommendation, report.recommendation)}",
        f"- 加权总分：**{report.total_score:.1f} / {report.max_total:.0f}**",
        f"- 总体置信度：{report.confidence:.2f}",
        f"- 是否需人工复核：{'是 ⚠' if report.needs_human_review else '否'}",
    ]
    if report.calibration:
        cal = report.calibration
        vc = "—" if (cal.validity_correlation is None or math.isnan(cal.validity_correlation)) else f"{cal.validity_correlation:.3f}"
        md += [
            f"- 数据驱动通过线：{cal.pass_threshold:.1f}（历史 n={cal.n}，均值 {cal.mean:.1f}，"
            f"评分效度 r={vc}，工具核验：{'一致 ✓' if cal.verified else '回退参考'}）",
        ]
    if report.ahp_consistency_ratio is not None:
        md.append(f"- AHP 一致性比率 CR：{report.ahp_consistency_ratio:.3f}"
                  f"（{'通过' if report.ahp_consistency_ratio < 0.1 else '偏高需校核'}）")

    md += ["", "## 维度得分（含转写证据）"]
    for ds in report.dimension_scores:
        md.append(f"### {ds.dimension}：{ds.score} / {ds.max_score}（置信 {ds.confidence}）")
        if ds.evidence:
            for ev in ds.evidence:
                flag = "✓接地" if ev.grounded else "✗未接地"
                md.append(f"- [轮次{ev.turn_index} {flag}]「{ev.quote}」—— {ev.rationale}")
        else:
            md.append("- （无证据）")

    md += ["", "## 核验发现"]
    if report.findings:
        for f in report.findings:
            sev = {"critical": "🔴", "warning": "🟡", "info": "⚪"}.get(f.severity, "")
            loc = f"（轮次{f.turn_index}）" if f.turn_index is not None else ""
            md.append(f"- {sev} **{f.type}**{loc}：{f.message}")
            if f.evidence_snippet:
                md.append(f"  > 片段：{f.evidence_snippet}")
    else:
        md.append("- 无异常")

    md += ["", "## 决策叙述", report.narrative]
    return "\n".join(md)
