"""真沙盒(method=real)测试 —— 全部离线(无网络):

- 数据集缺失时 load_benchmark 优雅返回 None(上层回退);
- 确定性判分 _fuzzy_eq 口径;
- 用 FakeLLM 脚本化驱动工具使用循环 + TSR 聚合(合成 benchmark,不需数据集);
- 若本机存在 SOP-Bench 数据集:校验真实 mock 工具可加载、且不泄漏标准答案。
"""

import os

from src.config import load_settings
from src.sandbox import real_task
from src.sandbox.real_task import RealBenchmark, _fuzzy_eq, load_benchmark, run_real_sandbox


def test_fuzzy_eq():
    assert _fuzzy_eq("approve", "approve")
    assert _fuzzy_eq("awaiting_information", "awaiting information")   # 下划线/空格归一
    assert _fuzzy_eq("Escalate", "escalate")                          # 大小写
    assert not _fuzzy_eq("approve", "escalate")
    assert _fuzzy_eq("", "n/a")                                       # null 等价
    assert not _fuzzy_eq(None, "approve")


def test_load_benchmark_missing_returns_none():
    s = load_settings()
    s.sop_bench_path = "/nonexistent/path/xyz"
    s.sop_bench_name = "nope"
    assert load_benchmark(s) is None


class _FakeManager:
    def process_tool_call(self, name, tool_input):
        return {"ok": True, "echo": tool_input}


class _FakeLLM:
    """脚本化:每个案例先调用一次工具,再给出 final_output=approve。"""

    def __init__(self):
        self.script = [
            '{"thought":"fetch","tool":"lookup","tool_input":{"id":"x"}}',
            '{"thought":"decide","final_output":{"decision":"approve"}}',
        ]
        self.i = 0

    def complete(self, messages, endpoint=None, task="", max_tokens=None, retries=1):
        out = self.script[self.i % len(self.script)]
        self.i += 1
        return out


def _synthetic_bench():
    return RealBenchmark(
        name="synthetic", sop_text="SOP：读取数据后决策。", tool_specs=[],
        manager=_FakeManager(), output_field="decision", input_columns=["id"],
        cases=[{"inputs": {"id": "1"}, "expected": "approve"},     # FakeLLM 答 approve → 对
               {"inputs": {"id": "2"}, "expected": "escalate"}],   # FakeLLM 答 approve → 错
        allowed_values=["approve", "escalate"])


def test_run_real_sandbox_scored_end_to_end():
    s = load_settings()
    s.real_sandbox_cases = 2
    s.real_sandbox_max_tool_calls = 4
    twin = {"skill_depth": 0.8, "ownership": "high", "collaboration": "collaborative",
            "substantive_turns": 3, "n_turns": 4, "communication_fluency": 0.9}
    out = run_real_sandbox(twin, s, _FakeLLM(), bench=_synthetic_bench())
    assert out is not None
    assert out["n_cases"] == 2
    assert out["n_correct"] == 1                      # 只有 case0 命中
    assert out["overall"] == 50.0                     # TSR=0.5 → 50 分
    assert out["metrics"]["task_success_rate"] == 0.5
    assert out["per_case"][0]["correct"] and not out["per_case"][1]["correct"]
    assert out["per_case"][0]["tool_calls"] == 1      # 每案例恰好调用 1 次工具


def _dataset_dir():
    s = load_settings()
    root = s.sop_bench_path
    if not os.path.isabs(root):
        root = os.path.join(os.getcwd(), root)
    return os.path.join(root, s.sop_bench_name)


def test_real_dataset_loads_and_no_answer_leak():
    """仅当本机存在 SOP-Bench 数据集时运行:确认工具可加载且不泄漏 ground-truth。"""
    if not os.path.isdir(_dataset_dir()):
        import pytest
        pytest.skip("SOP-Bench 数据集未就绪,跳过")
    bench = load_benchmark(load_settings())
    assert bench is not None and bench.cases
    assert bench.output_field == "escalation_status"
    # 期望值都在允许集合内
    assert all(c["expected"].lower() in bench.allowed_values for c in bench.cases)
    # 调一个真实 mock 工具,确认返回里不含标准答案字段
    any_id = bench.cases[0]["inputs"].get("business_id")
    profile = bench.manager.process_tool_call("getBusinessProfile", {"business_id": any_id})
    assert isinstance(profile, dict)
    assert "escalation_status" not in {k.lower() for k in profile}
