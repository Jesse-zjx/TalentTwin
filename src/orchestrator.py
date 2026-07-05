"""四阶段编排器 —— TalentTwin 的"感知→规划→行动→验证→自纠"主循环。

这是 KDD 7.3 的核心:不是"调一次 LLM 给个分",而是一个会
**感知多源数据 → 规划分析步骤 → 调用工具(execute_python/RAG/面试)→ 验证产出 → 失败回退/自纠**
的智能体。阶段:
  1 画像生成(感知多源:简历+JD)         profiling
  · 校准(数据分析:execute_python+交叉核验)  data_analyst
  2 匹配筛选(决策门控,省成本)            matching
  3 规划+交互面试(自适应多步推理)         planner + interviewer
  3.5 证据化打分 → 验证自纠 → 报告          scorer + verifier + reporter
  4 数字分身沙盒(批量模拟+一致性双保险)    sandbox
全程 trace(AgentStep / TraceEvent)可观测;批量跑出跨候选人分析。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import Settings, load_settings
from .domains import get_competency
from .llm import LLMClient
from .memory import AgentMemory
from .pipeline import interviewer, matching, planner, profiling
from .pipeline.data_analyst import DataAnalyst
from .pipeline.hr_screen import HRScreener
from .pipeline.reporter import Reporter
from .pipeline.scorer import Scorer
from .pipeline.verifier import Verifier
from .sandbox import build_task, run_sandbox, summarize_cohort_sandbox
from .schemas import (AgentStep, AnalysisSpec, AssessmentReport, CohortAnalytics, DimensionScore,
                      Evidence, RoleSpec, TraceEvent, VerificationFinding)


@dataclass
class CandidateInput:
    candidate_id: str
    name: str
    resume_text: str
    persona: str = "normal"
    scripted_replies: Optional[List[str]] = None
    group: str = "NA"


@dataclass
class AgentRun:
    candidate_id: str
    role: Optional[RoleSpec] = None
    spec: Optional[AnalysisSpec] = None
    match: Optional[Any] = None
    report: Optional[AssessmentReport] = None
    transcript: Optional[Any] = None
    steps: List[AgentStep] = field(default_factory=list)
    trace: List[TraceEvent] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "role": self.role.model_dump() if self.role else None,
            "match": self.match.model_dump() if self.match else None,
            "report": self.report.model_dump() if self.report else None,
            "transcript": self.transcript.model_dump() if self.transcript else None,
            "steps": [s.model_dump() for s in self.steps],
            "trace": [t.model_dump() for t in self.trace],
        }


class TalentDataAgent:
    def __init__(self, settings: Optional[Settings] = None, memory: Optional[AgentMemory] = None):
        self.settings = settings or load_settings()
        self.llm = LLMClient(self.settings)
        self.analyst = DataAnalyst(self.settings, self.llm)
        self.scorer = Scorer(self.settings, self.llm)
        self.verifier = Verifier(self.settings, self.llm)
        self.reporter = Reporter(self.settings, self.llm)
        self.hr = HRScreener(self.settings, self.llm)
        self.memory = memory or AgentMemory(os.getenv("AGENT_MEMORY_PATH"))

    # ------------------------------------------------------------------ #
    def assess(self, *, objective: str, jd_text: str, candidate: CandidateInput,
               cohort_csv: Optional[str] = None,
               compare_jds: Optional[List[tuple]] = None,
               interview_transcript: Optional[Any] = None,
               custom_dimensions: Optional[List[Any]] = None) -> AgentRun:
        """interview_transcript 非空时:跳过模拟面试,直接用传入的**真人面试转写**做评分/核验/沙盒
        (供候选人与 AI 面试官实时对话后的收尾评估复用同一条打分链路)。"""
        s = self.settings
        run = AgentRun(candidate_id=candidate.candidate_id)
        tr = run.trace

        # 动态规划:计划随输入条件增删步骤,并记录每步"为何纳入"与被跳过步骤的原因(可解释)
        has_calib = bool(s.enable_history_calibration and cohort_csv)
        steps = [AgentStep(step_id="s_perceive", goal="理解多源数据(简历+JD+测评)", action="profiling",
                           rationale="必做:多源非结构化数据→结构化画像+意图规格")]
        skipped: List[str] = []
        if has_calib:
            steps.append(AgentStep(step_id="s_calib", goal="数据驱动阈值校准", action="execute_python/calibrate",
                                   rationale="提供了历史录用数据→用 ROC/Youden 学习阈值(execute_python 真算)"))
        else:
            skipped.append("s_calib(无历史数据→用默认阈值,省一次工具调用)")
        steps.append(AgentStep(step_id="s_match", goal="双画像匹配门控", action="matching",
                               rationale="必做:决策门控,匹配不足则不安排面试以省成本"))
        steps.append(AgentStep(step_id="s_interview", goal="规划并执行交互面试", action="planner+interview",
                               rationale="过门控后:自适应多轮诱导面试(依赖 s_match 通过)"))
        steps.append(AgentStep(step_id="s_assess", goal="证据化评估+验证自纠", action="score+verify+report",
                               rationale="依赖 s_interview 转写:打分→核验→报告"))
        if s.enable_sandbox:
            steps.append(AgentStep(step_id="s_sandbox", goal="数字分身适配度校验", action="sandbox",
                                   rationale="开关开启:面试分↔适配分一致性交叉校验"))
        else:
            skipped.append("s_sandbox(开关关闭)")
        if s.enable_hr_screen:
            steps.append(AgentStep(step_id="s_hr", goal="HR面价值观/动机", action="hr_screen",
                                   rationale="开关开启:技术面之外单评价值观/动机"))
        else:
            skipped.append("s_hr(开关关闭)")
        if compare_jds:
            steps.append(AgentStep(step_id="s_cross", goal="跨岗位适配横向比较", action="cross_role",
                                   rationale=f"提供了 {len(compare_jds)} 个对比岗位→跨岗位精准内推比较"))
        else:
            skipped.append("s_cross(未指定对比岗位)")
        run.steps = steps

        def mark(sid: str, status: str = "done", summary: str = "") -> None:
            for st in run.steps:
                if st.step_id == sid:
                    st.status = status
                    if summary:
                        st.result_summary = summary
                    return
            tr.append(TraceEvent(stage="plan", kind="note",
                                 summary=f"⚠ 规划告警:标记了不存在的步骤 {sid}(编排与执行可能脱节)"))

        tr.append(TraceEvent(stage="plan", kind="plan",
                             summary=f"动态计划:{len(run.steps)} 步 [{' → '.join(st.action for st in run.steps)}];跳过 {len(skipped)} 步",
                             detail={"steps": [{"id": st.step_id, "why": st.rationale} for st in run.steps],
                                     "skipped": skipped, "has_calibration": has_calib}))

        competency = get_competency(s.domain)

        # 阶段1:感知(多源数据理解)
        role = profiling.parse_jd(jd_text, role_id="role_" + candidate.candidate_id, settings=s)
        role.title = role.title or objective[:30]
        role.target_dimensions = competency.dimension_names()
        # intake:把自然语言目标解析成结构化分析规格(感知起点)
        run.spec = self._build_spec(objective, role, competency, has_calib)
        tr.append(TraceEvent(stage="intake", kind="perceive",
                             summary=f"意图解析:目标={run.spec.goal[:30]} 维度{len(run.spec.target_dimensions)} "
                                     f"数据源{len(run.spec.data_sources)} 约束{len(run.spec.constraints)}",
                             detail=run.spec.model_dump()))
        profile = profiling.parse_resume(candidate.resume_text, candidate.candidate_id,
                                          candidate.name, s, self.llm)
        run.role = role
        tr.append(TraceEvent(stage="profiling", kind="perceive",
                             summary=f"画像生成:技能{len(profile.skills)} 经历{len(profile.experiences)} 特质{len(profile.traits)}",
                             detail={"skills": profile.skills}))
        mark("s_perceive")

        # 跨会话记忆召回:同岗位历史先验(样本量/均分/通过率/各维度均值)→ 指导规划与报告解释
        prior = self.memory.recall(role.title)
        if prior.get("n", 0) > 0:
            tr.append(TraceEvent(
                stage="memory", kind="perceive",
                summary=f"记忆召回:同岗位历史 n={prior['n']}、均分{prior.get('mean_total')}、"
                        f"通过率{prior.get('advance_rate')}(用于规划侧重与报告对标)",
                detail=prior))

        # 校准:数据分析(execute_python + 交叉核验)
        calibration = None
        if has_calib:
            calibration = self.analyst.calibrate_hiring(cohort_csv)
            tr.append(TraceEvent(stage="calibrate", kind="tool_call",
                                 summary=f"数据驱动阈值={calibration.pass_threshold} (工具核验{'一致' if calibration.verified else '回退参考'})",
                                 detail={"verified": calibration.verified, "n": calibration.n}))
            mark("s_calib")

        # 阶段2:匹配筛选(决策门控)
        match = matching.match_requirements(role, profile, s,
                                             resume_text=candidate.resume_text, llm=self.llm)
        run.match = match
        tr.append(TraceEvent(stage="matching", kind="decision",
                             summary=f"双画像相似度={match.similarity} 覆盖率={match.coverage} 过初筛={match.passed_gate}",
                             detail=match.model_dump()))
        mark("s_match")
        if not match.passed_gate:
            # 决策:未过初筛 → 不进面试(省成本),直接出 reject 报告
            run.report = self._gate_reject_report(profile, role, match, competency)
            for st in run.steps:        # 门控拦截 → 后续步骤按计划跳过(动态计划体现"省成本")
                if st.status == "pending":
                    st.status = "skipped"
            tr.append(TraceEvent(stage="decision", kind="decision",
                                 summary="未过初筛阈值 → 不安排面试(节省成本),建议拒绝"))
            run.report.agent_steps = [st.model_dump() for st in run.steps]
            run.report.agent_trace = [t.model_dump() for t in run.trace]
            self.memory.record(role.title, candidate.candidate_id,
                               run.report.total_score, "reject", len(run.report.findings))
            return run

        # 阶段3:规划 + 交互面试(自适应多步)。传入真人转写则跳过模拟,直接复用。
        if interview_transcript is not None:
            transcript = interview_transcript
            tr.append(TraceEvent(stage="interview", kind="note",
                                 summary=f"使用候选人与 AI 面试官的真实对话转写({len(transcript.turns)} 轮),跳过模拟。"))
            mark("s_interview")
        else:
            plan = planner.build_plan(competency, role, profile, s, self.llm, prior=prior)
            tr.append(TraceEvent(stage="plan", kind="plan",
                                 summary=f"出题计划:{len(plan.probes)}题 覆盖{len(plan.coverage_dimensions)}维 约{plan.total_minutes}分钟"
                                         + (f";记忆指引侧重:{','.join(plan.emphasis)}" if getattr(plan, 'emphasis', None) else "")))
            mark("s_interview")
            transcript = interviewer.run_interview(
                plan, competency, role, profile, s, persona=candidate.persona,
                scripted_replies=candidate.scripted_replies, llm=self.llm, trace=tr)
        run.transcript = transcript
        profile = profiling.fuse_profile(profile, transcript, s)  # 面试后融合特质

        # 阶段3.5:证据化打分 → 验证自纠 → 报告
        # 快照三个后处理组件的 trace 长度,便于只汇总"本候选人"新增的降级/回退事件(组件跨候选人复用)。
        _sc0, _vf0, _rp0 = len(self.scorer.trace), len(self.verifier.trace), len(self.reporter.trace)
        scores, total_0_100, ahp_cr = self.scorer.score(
            transcript, competency, resume_text=candidate.resume_text, jd_text=jd_text)
        verify = self.verifier.verify(transcript, scores, profile)
        # 闭环自纠:核验发现「证据未接地」→ 重锚定到真实转写片段后复验
        # (perceive error → act/correct → re-verify;分值不变,只消除不可核验的引文)。
        if any(f.type == "evidence_grounding" for f in verify.findings):
            repaired = self.scorer.repair_grounding(transcript, scores)
            if repaired:
                tr.append(TraceEvent(stage="correct", kind="correct",
                                     summary=f"自纠:重锚定 {repaired} 处未接地证据到真实转写片段,触发复验。",
                                     detail={"repaired": repaired}))
                verify = self.verifier.verify(transcript, scores, profile)
        report = self.reporter.build(profile=profile, competency=competency,
                                     dimension_scores=scores, total_0_100=total_0_100,
                                     ahp_cr=ahp_cr, verify=verify, calibration=calibration,
                                     prior=prior)
        tr.append(TraceEvent(stage="verify", kind="verify",
                             summary=f"核验:发现{len(verify.findings)}项 critical={verify.has_critical} 人工复核={verify.needs_human_review}"))
        mark("s_assess")

        # 岗位特定 Rubric 评分:在基础五维之外,按发布者定义的岗位维度依据「简历+面试记录」打分(单列展示、不入总分)
        if custom_dimensions:
            try:
                custom_scores = self.scorer.score_custom(
                    transcript, candidate.resume_text, custom_dimensions, jd_text=jd_text)
                report.dimension_scores.extend(custom_scores)
                tr.append(TraceEvent(stage="score", kind="decision",
                                     summary=f"岗位特定 Rubric 评分完成:{len(custom_scores)} 条(与基础五维分开展示)",
                                     detail={"dims": [c.dimension for c in custom_scores]}))
            except Exception as exc:  # noqa: BLE001
                tr.append(TraceEvent(stage="score", kind="note",
                                     summary=f"岗位特定 Rubric 评分异常(跳过):{exc}"))

        if run.spec:
            report.analysis_spec = run.spec.model_dump()   # intake 规格随报告可见

        # 伪多模态:汇总转写语音表层特征 → 报告(KDD 7.6 状态可见)
        if s.enable_voice:
            report.voice_summary = self._voice_summary(transcript)
            if report.voice_summary:
                tr.append(TraceEvent(stage="voice", kind="perceive",
                                     summary=f"伪多模态:均流畅度={report.voice_summary['avg_fluency']} "
                                             f"停顿={report.voice_summary['total_pauses']}(未接ASR)",
                                     detail=report.voice_summary))

        # 团队适配交叉印证:JD 工作方式 × 候选人协作/沟通特质(DATA_CONTRACT §4)
        report.team_fit = self._team_fit_crosscheck(role, profile)
        tr.append(TraceEvent(stage="team_fit", kind="verify",
                             summary=f"团队适配={report.team_fit['score']}/100 flag={report.team_fit['flag']}",
                             detail=report.team_fit))
        if report.team_fit.get("flag"):
            report.needs_human_review = True
            report.findings.append(VerificationFinding(
                type="team_fit", severity="warning",
                message=f"团队适配度偏低({report.team_fit['score']}/100):{report.team_fit['rationale']}"))

        # 阶段4:数字分身沙盒(批量模拟 + 一致性双保险)
        if s.enable_sandbox:
            task = build_task(role.model_dump())
            sb = run_sandbox({"candidate_id": candidate.candidate_id,
                              "profile": profile.model_dump(),
                              "transcript": transcript.model_dump(),
                              "role": role.model_dump(), "task": task,
                              "interview_overall": report.total_score}, settings=s)
            from .schemas import SandboxResult
            report.sandbox = SandboxResult(**sb)
            con = sb.get("consistency_with_interview", {})
            tr.append(TraceEvent(stage="sandbox", kind="verify",
                                 summary=f"沙盒[{sb.get('method','mock')}] overall={sb['overall']}(N={sb['runs']}) "
                                         f"面试↔沙盒 gap={con.get('gap')} flag={con.get('flag')}",
                                 detail=con))
            if con.get("flag"):
                report.needs_human_review = True
                report.findings.append(VerificationFinding(
                    type="sandbox_consistency", severity="warning",
                    message=f"面试分({con.get('interview_overall')})与沙盒分({con.get('sandbox_overall')})差距过大,建议人工复核。"))
            mark("s_sandbox")

        # HR 面:价值观/职业动机 单独评估(技术面之外)
        if s.enable_hr_screen:
            hr_scores, culture_fit, hr_findings = self.hr.assess(profile)
            report.hr_scores = hr_scores
            report.culture_fit = culture_fit
            report.findings.extend(hr_findings)
            if any(f.severity == "warning" and f.type == "culture_fit" for f in hr_findings):
                report.needs_human_review = True
            tr.append(TraceEvent(stage="hr_screen", kind="decision",
                                 summary=f"HR面 文化匹配度={culture_fit}/100",
                                 detail={"hr_scores": [s2.model_dump() for s2 in hr_scores]}))
            mark("s_hr")

        # 跨岗位横向比较:同一分身在多个岗位任务上的适配度
        if compare_jds:
            report.cross_role_fit = self._cross_role(profile, transcript, role, report.total_score,
                                                     compare_jds)
            if report.sandbox and report.cross_role_fit:
                report.cross_role_fit[0]["sandbox_overall"] = report.sandbox.overall
            tr.append(TraceEvent(stage="cross_role", kind="decision",
                                 summary=f"跨岗位比较:{[c['role'] for c in report.cross_role_fit]}"))
            mark("s_cross")

        report.transcript = [t.model_dump() for t in transcript.turns]  # 面试转写随报告(供 web 回放)

        # 降级/证据质量标注(7.4):汇总本候选人打分/核验/叙述阶段是否发生 LLM 失败回退
        new_notes = (self.scorer.trace[_sc0:] + self.verifier.trace[_vf0:]
                     + self.reporter.trace[_rp0:])
        degraded_reasons = [ev.summary for ev in new_notes
                            if ev.kind == "note" and ("回退" in ev.summary or "失败" in ev.summary)]
        report.degraded = bool(degraded_reasons)
        report.degraded_reasons = degraded_reasons[:8]
        report.scoring_mode = "heuristic" if s.is_mock else "llm"

        # 可观测(7.6):Agent 决策轨迹/步骤随报告落盘(供详情页展示)
        report.agent_steps = [st.model_dump() for st in run.steps]
        report.agent_trace = [t.model_dump() for t in run.trace]

        run.report = report
        dim_norm = {ds.dimension: (ds.score / ds.max_score if ds.max_score else 0.0)
                    for ds in report.dimension_scores if getattr(ds, "group", "core") != "custom"}
        self.memory.record(role.title, candidate.candidate_id, report.total_score,
                           report.recommendation, len(report.findings), dimension_scores=dim_norm)
        return run

    def _build_spec(self, objective, role, competency, has_calib: bool) -> AnalysisSpec:
        """意图解析:NL 目标 → 结构化分析规格(确定性,mock 可复现)。"""
        obj = (objective or "").strip()
        low = obj.lower()
        cons = []
        for kws, label in ((("公平", "fair", "bias"), "公平无偏(四五规则审计)"),
                           (("可解释", "explain", "interpretab"), "可解释/证据接地"),
                           (("可验证", "verif", "validate"), "可验证(execute_python 交叉核验)"),
                           (("成本", "cost", "cheap", "efficien"), "低成本(小模型+确定性回退)")):
            if any(k in obj or k in low for k in kws):
                cons.append(label)
        if not cons:
            cons = ["公平无偏(四五规则)", "可解释/证据接地", "可验证(工具交叉核验)"]
        sources = ["简历(非结构化文本/多格式)", "岗位 JD", "面试转写(交互对话)"]
        if self.settings.enable_voice:
            sources.append("表达流畅度/停顿(转写文本派生,非音频)")
        if has_calib:
            sources.append("历史入职数据(阈值校准)")
        return AnalysisSpec(
            objective=obj,
            goal=f"在岗位「{role.title}」上做公平、可解释、可验证的录用适配分析",
            target_dimensions=competency.dimension_names(), data_sources=sources, constraints=cons,
            success_criteria="数据驱动阈值上的可解释录用建议,且 execute_python 与确定性参考交叉核验一致")

    def _voice_summary(self, transcript) -> Optional[Dict[str, Any]]:
        """伪多模态:汇总候选人各轮的转写语音表层特征(无 ASR → 无语速)。"""
        sigs = [t.voice for t in transcript.candidate_turns() if t.voice]
        if not sigs:
            return None
        n = len(sigs)
        avg_fluency = round(sum(s.fluency for s in sigs) / n, 3)
        avg_filler = round(sum(s.filler_ratio for s in sigs) / n, 3)
        total_pauses = sum(s.pauses for s in sigs)
        return {"turns": n, "avg_fluency": avg_fluency, "avg_filler_ratio": avg_filler,
                "total_pauses": total_pauses, "asr_connected": False,
                "flag": avg_fluency < 0.6,
                "note": "伪多模态:基于转写文本的表层语音特征(流畅度/停顿/语气词);"
                        "语速需真实音频时长,接 ASR 后填充。"}

    def _team_fit_crosscheck(self, role, profile) -> Dict[str, Any]:
        """团队适配:JD 工作方式(对齐节奏/汇报/远程)× 候选人协作/沟通/责任特质 交叉印证。"""
        wm = role.work_mode or {}
        tids = {t.trait_id for t in profile.traits}
        has = lambda k: k in tids  # noqa: E731
        score = 60.0
        notes: List[str] = []
        expect: List[str] = []
        if wm.get("sync_cadence") or wm.get("reporting") == "daily":
            expect.append("高频对齐/汇报")
            if has("communication_style"):
                score += 12; notes.append("具备结构化沟通特质,契合高频对齐/汇报")
            else:
                score -= 12; notes.append("岗位需高频对齐/汇报,但未见结构化沟通信号")
        if wm.get("remote"):
            expect.append("远程/混合办公")
            if has("ownership"):
                score += 10; notes.append("责任心/自驱强,适配远程自管理")
            else:
                score -= 10; notes.append("远程/混合办公需较强自驱,信号偏弱")
        if has("collaboration"):
            score += 10; notes.append("具备协作特质")
        else:
            score -= 5; notes.append("协作特质信号较弱")
        if not wm:
            notes.append("JD 未明确工作方式,team_fit 取协作信号的中性估计")
        score = round(max(0.0, min(100.0, score)), 1)
        flag = score < 55.0
        return {"score": score, "expectations": expect, "work_mode": wm,
                "rationale": ";".join(notes) or "无明显团队适配风险", "flag": bool(flag)}

    def _cross_role(self, profile, transcript, current_role, interview_overall, compare_jds):
        """同一候选人数字分身,在当前岗位 + 其他岗位任务上的沙盒适配度横向比较。"""
        out = [{"role": current_role.title, "sandbox_overall": None, "current": True}]
        # 当前岗位的沙盒分(若已算)
        for title, jd in compare_jds:
            r2 = profiling.parse_jd(jd, role_id="cmp_" + title[:8], settings=self.settings)
            r2.title = r2.title or title
            task2 = build_task(r2.model_dump())
            sb2 = run_sandbox({"candidate_id": profile.candidate_id, "profile": profile.model_dump(),
                               "transcript": transcript.model_dump(), "role": r2.model_dump(),
                               "task": task2, "interview_overall": interview_overall}, settings=self.settings)
            out.append({"role": r2.title, "sandbox_overall": sb2["overall"], "current": False})
        return out

    # ------------------------------------------------------------------ #
    def _gate_reject_report(self, profile, role, match, competency) -> AssessmentReport:
        finding = VerificationFinding(
            type="screening_gate", severity="warning",
            message=f"硬性需求覆盖率仅 {match.coverage:.0%}(相似度 {match.similarity:.2f}),"
                    f"低于初筛阈值,未安排面试。")
        return AssessmentReport(
            candidate_id=profile.candidate_id, candidate_name=profile.name, role=role.title,
            total_score=round(match.similarity * 100, 1), recommendation="reject",
            confidence=0.6, needs_human_review=False, findings=[finding],
            narrative=f"{profile.name or profile.candidate_id} 与「{role.title}」硬性需求匹配不足"
                      f"(覆盖率 {match.coverage:.0%}),初筛未通过,不推荐进入面试。")

    # ------------------------------------------------------------------ #
    def run_batch(self, *, objective: str, jd_text: str, candidates: List[CandidateInput],
                  cohort_csv: Optional[str] = None) -> Dict[str, Any]:
        runs = [self.assess(objective=objective, jd_text=jd_text, candidate=c,
                            cohort_csv=cohort_csv) for c in candidates]
        reports = [r.report for r in runs if r.report]
        threshold = 70.0
        for r in runs:
            if r.report and r.report.calibration:
                threshold = r.report.calibration.pass_threshold
                break
        gmap = {c.candidate_id: c.group for c in candidates}
        pool = [{"candidate_id": rp.candidate_id, "total": rp.total_score,
                 "group": gmap.get(rp.candidate_id, "NA")} for rp in reports]
        cohort: Optional[CohortAnalytics] = None
        if pool:
            cohort = self.analyst.analyze_cohort(pool, pass_threshold=threshold)
            sandbox_results = [r.report.sandbox.model_dump() for r in runs
                               if r.report and r.report.sandbox]
            if sandbox_results:
                cohort.sandbox = summarize_cohort_sandbox(sandbox_results)
        return {"runs": runs, "cohort": cohort, "pass_threshold": threshold}
