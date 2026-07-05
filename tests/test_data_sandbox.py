"""真沙盒·数据分析家族(method=real_data)测试 —— 全部离线(无网络):

- 数据集缺失时 load_data_benchmark 优雅返回 None(上层回退);
- _to_float / _extract_code 抽取口径;
- FakeLLM 写正确/错误 pandas → code_exec 真跑 → 数值对标答的判分闭环(用临时 CSV,不需 Job-Bench);
- 若本机存在 Job-Bench framingham 数据集:脚本化「强分身」写正确 pandas 应得满分
  (验证硬编码标准答案与真实数据 + code_exec 三者一致)。
"""

import os

from src.config import load_settings
from src.sandbox.data_task import (DataBenchmark, _extract_code, _to_float,
                                    load_data_benchmark, run_data_sandbox)


def test_to_float():
    assert _to_float(1166) == 1166.0
    assert _to_float("20.2%") == 20.2
    assert _to_float("答案是 1,166 人") == 1166.0
    assert _to_float(True) == 1.0
    assert _to_float("无数字") is None


def test_extract_code():
    assert _extract_code("```python\nRESULT=1\n```") == "RESULT=1"
    assert _extract_code("```\nx=2\n```") == "x=2"
    assert _extract_code("RESULT = 3") == "RESULT = 3"          # 无围栏 → 原样


def test_load_data_benchmark_missing_returns_none():
    s = load_settings()
    s.job_bench_path = "/nonexistent/path/xyz"
    assert load_data_benchmark(s) is None


def _tmp_csv(tmp_path):
    p = tmp_path / "toy.csv"
    p.write_text("age,sysBP,TenYearCHD\n50,140,1\n60,150,0\n30,120,1\n55,135,1\n", encoding="utf-8")
    return str(p)


def _toy_bench(csv):
    # age∈[45,70] & sysBP∈[130,159] → 3 行(50/140,60/150,55/135);其中 CHD=1 有 2 行
    return DataBenchmark(name="toy", data_path=csv, columns=["age", "sysBP", "TenYearCHD"],
                         tasks=[{"id": "n", "q": "资格人群有多少行?", "gold": 3.0, "tol": 0.5},
                                {"id": "chd", "q": "资格人群 CHD 事件数?", "gold": 2.0, "tol": 0.5}])


class _CorrectLLM:
    """强分身:写正确的 pandas,答案赋给 RESULT。按问题关键词分流。"""

    def complete(self, messages, endpoint=None, task="", max_tokens=None, retries=1):
        q = messages[-1]["content"]
        base = "import pandas as pd\ndf=pd.read_csv(DATA_PATH)\ne=df[(df['age']>=45)&(df['age']<=70)&(df['sysBP']>=130)&(df['sysBP']<=159)]\n"
        expr = "int(e['TenYearCHD'].sum())" if "CHD" in q else "len(e)"
        return f"```python\n{base}RESULT={expr}\n```"


class _WrongLLM:
    """弱分身:忘了过滤,直接对全表统计 → 数值错。"""

    def complete(self, messages, endpoint=None, task="", max_tokens=None, retries=1):
        q = messages[-1]["content"]
        expr = "int(df['TenYearCHD'].sum())" if "CHD" in q else "len(df)"
        return f"```python\nimport pandas as pd\ndf=pd.read_csv(DATA_PATH)\nRESULT={expr}\n```"


def test_data_sandbox_correct_llm_full_marks(tmp_path):
    s = load_settings()
    s.real_sandbox_cases = 2
    bench = _toy_bench(_tmp_csv(tmp_path))
    twin = {"skill_depth": 0.9, "ownership": "high", "communication_fluency": 0.9,
            "substantive_turns": 3, "n_turns": 4}
    out = run_data_sandbox(twin, s, _CorrectLLM(), bench=bench)
    assert out is not None and out["n_cases"] == 2
    assert out["n_correct"] == 2 and out["overall"] == 100.0
    assert out["metrics"]["task_success_rate"] == 1.0
    assert all(c["completed"] and c["correct"] for c in out["per_case"])


def test_data_sandbox_wrong_llm_scores_low(tmp_path):
    s = load_settings()
    s.real_sandbox_cases = 2
    bench = _toy_bench(_tmp_csv(tmp_path))
    out = run_data_sandbox({"skill_depth": 0.2}, s, _WrongLLM(), bench=bench)
    # 全表:len=4(≠3)、CHD sum=3(≠2)→ 两题都错,但都成功执行
    assert out["n_correct"] == 0 and out["overall"] == 0.0
    assert out["metrics"]["execution_completion_rate"] == 1.0


class _SelfCorrectLLM:
    """第一版代码报错(引用不存在的列),自纠时改对 → 验证自纠回路。"""

    def __init__(self):
        self.calls = 0

    def complete(self, messages, endpoint=None, task="", max_tokens=None, retries=1):
        self.calls += 1
        if self.calls == 1:
            return "```python\nimport pandas as pd\ndf=pd.read_csv(DATA_PATH)\nRESULT=df['NOPE'].sum()\n```"
        return ("```python\nimport pandas as pd\ndf=pd.read_csv(DATA_PATH)\n"
                "e=df[(df['age']>=45)&(df['age']<=70)&(df['sysBP']>=130)&(df['sysBP']<=159)]\nRESULT=len(e)\n```")


def test_data_sandbox_self_correction_recovers(tmp_path):
    s = load_settings()
    s.real_sandbox_cases = 1
    s.real_data_max_retries = 1
    bench = _toy_bench(_tmp_csv(tmp_path))
    llm = _SelfCorrectLLM()
    out = run_data_sandbox({"skill_depth": 0.7}, s, llm, bench=bench)
    c = out["per_case"][0]
    assert llm.calls == 2 and c["retried"] == 1 and c["recovered"] and c["correct"]
    assert out["metrics"]["self_correction_recoveries"] == 1


def test_accounting_dataset_correct_llm_full_marks():
    """仅当本机存在 Job-Bench 会计数据集时:强分身写正确 pandas 应满分(校验会计标答与真实数据一致)。"""
    s = load_settings()
    s.job_bench_dataset = "accounting"
    bench = load_data_benchmark(s)
    if bench is None:
        import pytest
        pytest.skip("Job-Bench accounting 数据集未就绪,跳过")
    assert bench.name == "accounting" and len(bench.tasks) == 4

    class _AcctLLM:
        def complete(self, messages, endpoint=None, task="", max_tokens=None, retries=1):
            q = messages[-1]["content"]
            base = "import pandas as pd\ndf=pd.read_csv(DATA_PATH)\n"
            if "多少条" in q:
                expr = "int(len(df))"
            elif "Deposits" in q:
                expr = "round(float(df['Deposits'].sum()),2)"
            elif "Withdrawals" in q:
                expr = "round(float(df['Withdrawals'].sum()),2)"
            else:
                expr = "round(float(95000+df['Deposits'].sum()-df['Withdrawals'].sum()),2)"
            return f"```python\n{base}RESULT={expr}\n```"

    s.real_sandbox_cases = 4
    out = run_data_sandbox({"skill_depth": 0.9}, s, _AcctLLM(), bench=bench)
    assert out["n_correct"] == 4 and out["overall"] == 100.0


def test_real_framingham_correct_llm_full_marks():
    """仅当本机存在 Job-Bench framingham 时:强分身写正确 pandas 应满分(校验硬编码标答与真实数据一致)。"""
    s = load_settings()
    bench = load_data_benchmark(s)
    if bench is None:
        import pytest
        pytest.skip("Job-Bench framingham 数据集未就绪,跳过")
    assert bench.name == "framingham" and os.path.isfile(bench.data_path)
    assert len(bench.tasks) == 10          # 5 easy + 5 hard

    class _FraminghamLLM:
        def complete(self, messages, endpoint=None, task="", max_tokens=None, retries=1):
            q = messages[-1]["content"]
            base = ("import pandas as pd\ndf=pd.read_csv(DATA_PATH)\n"
                    "e=df[(df['age']>=45)&(df['age']<=70)&(df['sysBP']>=130)&(df['sysBP']<=159)]\n")
            if "多少名" in q:
                expr = "int(len(e))"
            elif "事件数" in q:
                expr = "int(e['TenYearCHD'].sum())"
            elif "事件率" in q:
                expr = "round(100*e['TenYearCHD'].mean(),1)"
            elif "平均年龄" in q:
                expr = "round(float(e['age'].mean()),2)"
            else:
                expr = "round(float(e['male'].mean()),3)"
            return f"```python\n{base}RESULT={expr}\n```"

    s.real_sandbox_cases = 5
    out = run_data_sandbox({"skill_depth": 0.9}, s, _FraminghamLLM(), bench=bench)
    assert out["n_correct"] == 5 and out["overall"] == 100.0
