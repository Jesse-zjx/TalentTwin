"""招聘工作流 / 简历流转单测(mock):投递→初筛→面试→流转留痕→决策。"""

from src.recruitment import WorkflowEngine
from src.schemas import JobRequisition, Role, Stage, User
from tests.conftest import FAB_SCRIPT, resume


def _engine(mock_settings, cohort_csv):
    notes = []
    e = WorkflowEngine(mock_settings, notify=lambda who, t: notes.append((who, t)),
                       now=lambda: "2026-06-23T10:00:00")
    e.cohort_csv = cohort_csv
    e.add_user(User(user_id="hr01", name="HR", role=Role.HR))
    e.add_user(User(user_id="dep01", name="部门", role=Role.DEPARTMENT))
    return e, notes


def test_resume_flow_and_history(mock_settings, jd_text, cohort_csv):
    e, notes = _engine(mock_settings, cohort_csv)
    e.create_requisition(JobRequisition(req_id="req1", title="数据工程师", department="数据部",
                                        objective="招数据工程师", jd_text=jd_text, created_by="dep01"))
    e.submit_application("a1", "req1", "c01", "李明", resume("c01"), group="A", persona="strong")
    e.screen("a1", actor="hr01")
    assert e.apps["a1"].stage == Stage.SCREENING
    e.run_assessment("a1", actor="hr01")
    app = e.apps["a1"]
    assert app.report is not None
    # 流转留痕:submit/advance/route 等事件齐全
    actions = [h.action for h in app.history]
    assert "submit" in actions and "advance" in actions
    # AI 评估(AI 面试 + 沙盒)完成后落到「人工复试」,由人借助 AI 报告面试后再决策
    assert app.stage == Stage.HUMAN_INTERVIEW


def test_req_role_sandbox_binding_and_restore(mock_settings, jd_text, cohort_csv):
    """岗位绑定:关联注册表岗位的需求评估时切到对应真沙盒,且评估后还原全局默认(不串岗)。"""
    e, _ = _engine(mock_settings, cohort_csv)
    before = (e.agent.settings.sandbox_method, e.agent.settings.job_bench_dataset)
    req = JobRequisition(req_id="reqbio", title="生物统计师", department="研发部",
                         objective="招生物统计师", jd_text=jd_text,
                         role_id="biostatistician", created_by="dep01")
    snap = e._apply_req_sandbox(req)
    assert e.agent.settings.sandbox_method == "real_data"
    assert e.agent.settings.job_bench_dataset == "framingham"
    e._restore_sandbox(snap)
    assert (e.agent.settings.sandbox_method, e.agent.settings.job_bench_dataset) == before
    # 未绑定岗位的需求:不改动沙盒选择
    req2 = JobRequisition(req_id="req2", title="x", department="d", jd_text=jd_text, created_by="dep01")
    snap2 = e._apply_req_sandbox(req2)
    assert e.agent.settings.sandbox_method == before[0]
    e._restore_sandbox(snap2)


def test_fraud_routes_to_review_and_notifies(mock_settings, jd_text, cohort_csv):
    e, notes = _engine(mock_settings, cohort_csv)
    e.create_requisition(JobRequisition(req_id="req1", title="数据工程师", department="数据部",
                                        objective="招数据工程师", jd_text=jd_text, created_by="dep01"))
    e.submit_application("a2", "req1", "c02", "王强", resume("c02"), group="B",
                         persona="fabricator", scripted_replies=list(FAB_SCRIPT))
    e.screen("a2", actor="hr01")
    e.run_assessment("a2", actor="hr01")
    app = e.apps["a2"]
    assert app.report.needs_human_review is True
    # 触发了通知回调(需人工复核)
    assert any("人工复核" in t for _, t in notes)


def test_board_and_decide(mock_settings, jd_text, cohort_csv):
    e, _ = _engine(mock_settings, cohort_csv)
    e.create_requisition(JobRequisition(req_id="req1", title="数据工程师", department="数据部",
                                        jd_text=jd_text, created_by="dep01"))
    e.submit_application("a1", "req1", "c01", "李明", resume("c01"), persona="strong")
    e.screen("a1"); e.run_assessment("a1")
    board = e.board("req1")
    assert any(board[s.value] for s in Stage)  # 看板有卡片
    e.decide("a1", "hr01", "offer", "通过")
    assert e.apps["a1"].stage == Stage.OFFER and e.apps["a1"].status == "done"
