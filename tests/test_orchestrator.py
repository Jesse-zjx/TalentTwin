"""四阶段 Agent 端到端(mock):决策正确性 + 造假检出 + HR + 跨岗位 + 消融。"""

from src.orchestrator import CandidateInput, TalentDataAgent
from tests.conftest import FAB_SCRIPT, resume


def _agent(mock_settings):
    return TalentDataAgent(mock_settings)


def test_full_pipeline_decisions(mock_settings, jd_text, cohort_csv):
    agent = _agent(mock_settings)
    cands = [
        CandidateInput("c01", "李明", resume("c01"), persona="strong", group="A"),
        CandidateInput("c02", "王强", resume("c02"), persona="fabricator", group="B",
                       scripted_replies=list(FAB_SCRIPT)),
        CandidateInput("c03", "张伟", resume("c03"), persona="weak", group="A"),
    ]
    out = agent.run_batch(objective="数据工程师", jd_text=jd_text, candidates=cands, cohort_csv=cohort_csv)
    by = {r.report.candidate_id: r.report for r in out["runs"]}
    # c01 强 → advance
    assert by["c01"].recommendation == "advance"
    # c02 造假:过初筛进面试,RAG 一致性检出矛盾 → 需人工复核
    assert any(f.type == "rag_consistency" and f.severity == "critical" for f in by["c02"].findings)
    assert by["c02"].needs_human_review is True
    # c03 弱 → 不通过
    assert by["c03"].recommendation == "reject"
    # 跨候选人 + 数据驱动阈值
    assert out["cohort"] is not None and len(out["cohort"].ranking) == 3
    assert out["pass_threshold"] == 70.2   # 统一历史源 data/cohort_history.csv(n=80)


def test_hr_and_sandbox_present(mock_settings, jd_text, cohort_csv):
    agent = _agent(mock_settings)
    r = agent.assess(objective="数据工程师", jd_text=jd_text,
                     candidate=CandidateInput("c01", "李明", resume("c01"), persona="strong"),
                     cohort_csv=cohort_csv)
    assert r.report.hr_scores and r.report.culture_fit is not None
    assert r.report.sandbox is not None and 0 <= r.report.sandbox.overall <= 100
    assert r.report.sandbox.runs >= 1
    # ① 团队适配交叉印证入报告
    assert r.report.team_fit is not None and 0 <= r.report.team_fit["score"] <= 100
    # ③ 伪多模态:开启 voice 时语音特征汇总入报告
    if mock_settings.enable_voice:
        assert r.report.voice_summary and "avg_fluency" in r.report.voice_summary
    # ④ AI同事协作:沟通协作维度引用了协作场景证据
    comm = next((d for d in r.report.dimension_scores if "沟通" in d.dimension or "协作" in d.dimension), None)
    assert comm is not None and any("同事" in e.rationale or "协作" in e.rationale for e in comm.evidence)
    # 6 步 agent 计划均执行
    assert all(s.status == "done" for s in r.steps)


def test_screening_gate_saves_cost(mock_settings, jd_text):
    """简历与岗位完全不匹配 → 初筛拦截,不进面试(省成本)。"""
    agent = _agent(mock_settings)
    r = agent.assess(objective="数据工程师", jd_text=jd_text,
                     candidate=CandidateInput("x", "无关候选人", "我是厨师,擅长川菜与面点。", persona="weak"))
    assert r.match is not None and r.match.passed_gate is False
    assert r.report.recommendation == "reject"
    assert r.transcript is None  # 未安排面试


def test_cross_role_compare(mock_settings, jd_text, cohort_csv):
    agent = _agent(mock_settings)
    r = agent.assess(objective="数据工程师", jd_text=jd_text,
                     candidate=CandidateInput("c01", "李明", resume("c01"), persona="strong"),
                     cohort_csv=cohort_csv,
                     compare_jds=[("算法工程师", "算法工程师:机器学习、Python、模型迭代、实验设计。")])
    roles = [c["role"] for c in r.report.cross_role_fit]
    assert len(r.report.cross_role_fit) == 2 and any("算法" in x for x in roles)


def test_ablation_consistency_off_misses_fraud(mock_settings, jd_text, cohort_csv):
    mock_settings.enable_consistency = False
    agent = _agent(mock_settings)
    r = agent.assess(objective="数据工程师", jd_text=jd_text,
                     candidate=CandidateInput("c02", "王强", resume("c02"), persona="fabricator",
                                              scripted_replies=list(FAB_SCRIPT)),
                     cohort_csv=cohort_csv)
    # 关闭一致性核验 → 不再有 rag_consistency critical(漏检)
    assert not any(f.type == "rag_consistency" and f.severity == "critical" for f in r.report.findings)
