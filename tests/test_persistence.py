"""持久化:招聘工作流状态落 JSON,重启(新引擎)可恢复。"""

import os
import tempfile

from src.recruitment import WorkflowEngine
from src.schemas import JobRequisition, Stage
from tests.conftest import resume


def test_workflow_state_round_trip(mock_settings, jd_text, cohort_csv):
    path = os.path.join(tempfile.mkdtemp(), "state.json")
    e1 = WorkflowEngine(mock_settings, now=lambda: "2026-06-24T00:00:00", store_path=path)
    e1.cohort_csv = cohort_csv
    e1.create_requisition(JobRequisition(req_id="req1", title="数据工程师", department="数据部",
                                         objective="招数据工程师", jd_text=jd_text, created_by="dep01"))
    e1.submit_application("a1", "req1", "c01", "李明", resume("c01"), persona="strong")
    e1.screen("a1"); e1.run_assessment("a1")
    rec1 = e1.apps["a1"].report.recommendation
    assert os.path.exists(path)

    # 新引擎从同一文件加载 —— 重启不丢
    e2 = WorkflowEngine(mock_settings, store_path=path)
    assert "req1" in e2.reqs
    assert "a1" in e2.apps and e2.apps["a1"].report is not None
    assert e2.apps["a1"].report.recommendation == rec1
    assert e2.apps["a1"].stage == Stage.HUMAN_INTERVIEW
    # 候选人材料(简历文本)也持久化,可再评估
    assert e2._cand.get("a1", {}).get("resume_text")
