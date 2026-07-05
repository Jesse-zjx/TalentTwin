"""数字分身沙盒单测:任务派生 + 批量模拟 + 指标范围 + 一致性 + 大数定律。"""

from src.sandbox import build_task, run_sandbox, summarize_cohort_sandbox


def _payload(interview_overall=80.0):
    profile = {"candidate_id": "c", "skills": ["python", "sql"],
               "traits": [{"trait_id": "collaboration", "value": "collaborative"}]}
    transcript = {"turns": [{"speaker": "candidate", "text": "我先定位根因再设计方案做数据校验并复盘。" * 2},
                            {"speaker": "candidate", "text": "我会权衡两种做法选能根治的。"}]}
    role = {"title": "数据工程师", "summary": "数据清洗 ETL 分析"}
    return {"candidate_id": "c", "profile": profile, "transcript": transcript,
            "role": role, "task": build_task(role), "interview_overall": interview_overall}


def test_build_task_from_role():
    t = build_task({"title": "数据工程师", "summary": "数据 清洗 etl"})
    assert t["task_id"] and t["success_metrics"]


def test_run_sandbox_ranges_and_consistency():
    r = run_sandbox(_payload(interview_overall=80.0))
    assert 0 <= r["overall"] <= 100
    assert all(0 <= v <= 1 for v in r["metrics"].values())
    con = r["consistency_with_interview"]
    assert "gap" in con and "flag" in con
    assert r["runs"] >= 1


def test_law_of_large_numbers_runs():
    class S:  # 注入 runs
        sandbox_runs = 12
    r = run_sandbox(_payload(), settings=S())
    assert r["runs"] == 12
    # evidence 含确定性重采样说明(诚实标注,非真随机/大数定律)
    assert any("deterministic_resampling" in e.get("source", "") for e in r["evidence"])


def test_role_fit_differentiates_cross_role():
    """跨岗位:同一分身在'匹配岗位'与'不匹配岗位'上的沙盒适配度应不同。"""
    p = _payload()
    p["role"] = {"title": "数据工程师", "must_have": ["精通 Python 与 SQL", "数据清洗 ETL"]}
    fit_match = run_sandbox(p)["overall"]
    p2 = _payload()
    p2["role"] = {"title": "法务专员", "must_have": ["法律 合同 审核", "诉讼 合规 风控"]}
    fit_mismatch = run_sandbox(p2)["overall"]
    assert fit_match > fit_mismatch     # 技能匹配的岗位适配度更高


def test_cohort_sandbox_summary():
    rs = [run_sandbox(_payload(80.0)), run_sandbox(_payload(50.0))]
    s = summarize_cohort_sandbox(rs)
    assert s["checked"] and s["n"] == 2 and s["mean_gap"] is not None
