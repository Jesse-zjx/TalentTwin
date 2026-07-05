"""真沙盒·GDPevo 家族(method=gdpevo)测试 —— 全部离线(无网络、无真 LLM):

- load_gdp_task 能加载已供货的任务(env/data + prompt + answer + eval);缺失时优雅 None;
- _extract_report_json 取**顶层**报告而非 details 内层小对象;_score_from_report 兼容多种格式;
- _fallback_score 逐字段比对;
- FakeLLM 直接产出 gold dict → code_exec 真跑 → 上游 evaluate.py 判分 = 1.0(验证真实执行+评分闭环);
- llm=None → run_gdpevo 返回 None(上层回退)。
"""

import json

from src.config import load_settings
from src.sandbox.gdpevo import (_extract_report_json, _fallback_score, _score_from_report,
                                 load_gdp_task, run_gdpevo)


def test_extract_report_top_level_not_nested():
    # 顶层含 score;details 内层小对象不应被误取
    raw = '{"details": [{"key": "a", "matched": true, "weight": 3}], "score": 0.5}'
    d = _extract_report_json(raw)
    assert d is not None and d.get("score") == 0.5


def test_score_from_report_variants():
    assert _score_from_report({"score": 0.75}) == 0.75
    assert _score_from_report({"total_score": 1.0}) == 1.0
    assert _score_from_report({"earned_weight": 3, "total_weight": 4}) == 0.75
    assert abs(_score_from_report({"details": [
        {"matched": True, "weight": 3}, {"matched": False, "weight": 1}]}) - 0.75) < 1e-9
    assert _score_from_report({"nope": 1}) is None


def test_fallback_score_fieldwise():
    gold = {"ids": ["B", "A"], "n": 3, "amt": 10.0, "status": "ok"}
    pred = {"ids": ["A", "B"], "n": 3, "amt": 10.004, "status": "bad"}  # 集合相等、数值近似、枚举错
    r = _fallback_score(pred, gold)
    assert abs(r["score"] - 0.75) < 1e-9 and r["fallback"] is True


def test_load_gdp_task_missing_returns_none():
    s = load_settings()
    s.repo_root = "/nonexistent/xyz"
    assert load_gdp_task(s, "erp_expense_close") is None


def test_run_gdpevo_none_llm_returns_none():
    s = load_settings()
    assert run_gdpevo({"skill_depth": 0.5}, s, None) is None


class _GoldLLM:
    """强分身:直接产出与标准答案一致的 RESULT dict(验证 code_exec + 上游 evaluate.py 闭环)。"""

    def __init__(self, gold):
        self.gold = gold

    def complete(self, messages, endpoint=None, task="", max_tokens=None, retries=1):
        return "```python\nRESULT = " + json.dumps(self.gold, ensure_ascii=False) + "\n```"


def test_run_gdpevo_gold_full_marks_via_upstream_evaluator():
    s = load_settings()
    task = load_gdp_task(s, "erp_expense_close")
    if task is None:
        import pytest
        pytest.skip("GDPevo 任务未就绪,跳过")
    out = run_gdpevo({"skill_depth": 0.9, "ownership": "high"}, s, _GoldLLM(task.gold), task=task)
    assert out is not None
    assert out["overall"] == 100.0
    assert out["metrics"]["task_success_rate"] == 1.0
    assert out["scored_by"] == "upstream_rubric_evaluator"
    assert out["metrics"]["execution_completion_rate"] == 1.0
    # metrics 必须全为数值(SandboxResult.metrics 约束 Dict[str,float])
    assert all(isinstance(v, (int, float)) for v in out["metrics"].values())
    assert all(c["correct"] for c in out["per_case"])


def test_run_gdpevo_wrong_scores_low():
    s = load_settings()
    task = load_gdp_task(s, "erp_expense_close")
    if task is None:
        import pytest
        pytest.skip("GDPevo 任务未就绪,跳过")
    bad = {k: ([] if isinstance(v, list) else ("x" if isinstance(v, str) else 0)) for k, v in task.gold.items()}
    out = run_gdpevo({"skill_depth": 0.2}, s, _GoldLLM(bad), task=task)
    assert out is not None and out["overall"] < 100.0
