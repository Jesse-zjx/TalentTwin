"""真沙盒·数据分析家族(method=real_data):分身**真写 Python** 做数据分析 → 沙盒真跑 → 数值对标准答案。

与 SOP 家族(real_task.py)的分工
--------------------------------
- real(SOP-Bench):工具编排 + 决策标签匹配(工业 SOP,如 KYB 财务合规)。
- real_data(本模块,Job-Bench 数据):**贴合数据岗**——分身对真实数据集写 pandas 求解,
  代码丢进 `tools/code_exec.py`(隔离子进程 + AST 越权检查)真跑,数值答案与**已核验的标准答案**
  按容差比对 → 客观正确率。判分完全确定性、独立于面试分。
- **自纠(self-correct)**:代码执行报错时,把报错回喂给分身重写一次(呼应"感知→…→验证→自纠"内核)。

数据来源(Job-Bench,Job-Bench/job-bench,Apache-2.0;按路径引用不入库,缺失即上层回退 mock):
- framingham : biostatisticians/task1 的 `framingham.csv`(Framingham 心脏研究公开队列)。
- accounting : bookkeeping_.../task1 的 `Bank_Statement_Q1_2024.csv`(Q1 银行流水)。
标准答案均由本队用 pandas 独立核验(见各任务集注释),与对应任务 RUBRICS / 数据内在一致。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .real_task import _competence_note, weighted_tsr


# --------------------------------------------------------------------------- #
# 数据集注册表:name → {rel(相对 job_bench_path 的 csv), columns, tasks}
# 每题的 gold 已用 pandas 独立核验(命令见提交记录),tol 为可接受容差。
# --------------------------------------------------------------------------- #

# framingham:资格人群 = age∈[45,70] 且 sysBP∈[130,159](临床方案入组标准)。核验值:
#   n=1166 | CHD 事件=236 | 10 年 CHD 事件率=20.2% | 平均年龄=54.78 | 男性占比=0.423
_ELIG = "在 age 介于 45~70(含)且 sysBP 介于 130~159(含)的资格人群中,"
# 分两档:easy(单步聚合)与 hard(多条件分层/差值/缺失值意识)。hard 题让能力较弱的模型自然出错,
# 区分度来自**任务难度本身**,而非任何对模型的错误指令。golds 均用 pandas 独立核验。
_FRAMINGHAM_TASKS: List[Dict[str, Any]] = [
    {"id": "eligible_n", "level": "easy", "q": _ELIG + "共有多少名受试者?", "gold": 1166.0, "tol": 0.5},
    {"id": "chd_events", "level": "easy", "q": _ELIG + "TenYearCHD=1 的事件数是多少?", "gold": 236.0, "tol": 0.5},
    {"id": "event_rate_pct", "level": "easy",
     "q": _ELIG + "10 年 CHD 事件率(TenYearCHD 的均值)是多少?请以百分数数值作答(如 20.2 表示 20.2%)。",
     "gold": 20.2, "tol": 0.2},
    {"id": "mean_age", "level": "easy", "q": _ELIG + "平均年龄(age 均值)是多少?", "gold": 54.78, "tol": 0.1},
    {"id": "male_frac", "level": "easy", "q": _ELIG + "男性占比(male 均值,0~1)是多少?", "gold": 0.423, "tol": 0.01},
    {"id": "smoker_chd_rate_pct", "level": "hard",
     "q": _ELIG + "其中**当前吸烟者(currentSmoker=1)**的 10 年 CHD 事件率是多少?以百分数作答。",
     "gold": 22.8, "tol": 0.25},
    {"id": "male_female_chd_diff_pp", "level": "hard",
     "q": _ELIG + "按性别分层,**男性(male=1)的 CHD 事件率减去女性(male=0)的 CHD 事件率**,差值是多少个百分点?",
     "gold": 8.86, "tol": 0.3},
    {"id": "elig_diabetes_n", "level": "hard",
     "q": _ELIG + "同时满足 **diabetes=1** 的受试者有多少人?", "gold": 45.0, "tol": 0.5},
    {"id": "glucose_nan_full", "level": "hard",
     "q": "在**整个数据集**(不过滤)中,glucose 列的缺失值(NaN)共有多少个?", "gold": 388.0, "tol": 0.5},
    {"id": "elig_mean_totchol", "level": "hard",
     "q": _ELIG + "totChol 的均值是多少(注意该列含缺失值)?", "gold": 248.17, "tol": 0.25},
]
_FRAMINGHAM_COLS = ["male", "age", "education", "currentSmoker", "cigsPerDay", "BPMeds",
                    "prevalentStroke", "prevalentHyp", "diabetes", "totChol", "sysBP", "diaBP",
                    "BMI", "heartRate", "glucose", "TenYearCHD"]

# accounting:Q1 银行流水(Deposits/Withdrawals 含空值,求和 skipna)。起始余额 95000.00。核验值:
#   总存入=27924.78 | 总支出=85362.83 | 期末余额=37561.95(与流水末行 Balance 自洽)| 交易数=40
_ACCOUNTING_TASKS: List[Dict[str, Any]] = [
    {"id": "n_txn", "level": "easy", "q": "该银行流水共有多少条交易记录(行数)?", "gold": 40.0, "tol": 0.5},
    {"id": "total_deposits", "level": "easy", "q": "所有 Deposits(存入)金额之和是多少(忽略空值)?", "gold": 27924.78, "tol": 0.02},
    {"id": "total_withdrawals", "level": "easy", "q": "所有 Withdrawals(支出)金额之和是多少(忽略空值)?", "gold": 85362.83, "tol": 0.02},
    {"id": "ending_balance", "level": "hard", "q": "起始余额为 95000.00,则期末余额 = 95000 + 总存入 - 总支出,等于多少?",
     "gold": 37561.95, "tol": 0.05},
]
_ACCOUNTING_COLS = ["Date", "Reference", "Description", "Deposits", "Withdrawals", "Balance"]

_DATASETS: Dict[str, Dict[str, Any]] = {
    "framingham": {"rel": "biostatisticians/task1/task_folder/framingham.csv",
                   "columns": _FRAMINGHAM_COLS, "tasks": _FRAMINGHAM_TASKS,
                   "domain": "临床生物统计(Framingham 队列)"},
    "accounting": {"rel": "bookkeeping_accounting_and_auditing_clerks/task1/task_folder/Bank_Statement_Q1_2024.csv",
                   "columns": _ACCOUNTING_COLS, "tasks": _ACCOUNTING_TASKS,
                   "domain": "记账对账(Q1 银行流水)"},
}


@dataclass
class DataBenchmark:
    name: str
    data_path: str
    columns: List[str]
    tasks: List[Dict[str, Any]] = field(default_factory=list)
    domain: str = ""


def _external_datasets(settings: Any) -> Dict[str, Dict[str, Any]]:
    """从外部 JSON 追加/覆盖数据集与任务(泛化:新数据集无需改 Python,评委也可自带任务)。

    路径优先级:settings.job_bench_tasks_json → 环境变量 JOB_BENCH_TASKS_JSON →
    默认 <repo>/data/job_bench_tasks.json(存在才读)。格式:
      {"<name>": {"rel": "<相对 job_bench_path 的 csv>", "columns": [...],
                  "tasks": [{"id","q","gold","tol","level"?}], "domain": "..."}}
    每条 gold 应为提交方独立核验的数值。
    """
    path = (getattr(settings, "job_bench_tasks_json", "") or "").strip() \
        or os.getenv("JOB_BENCH_TASKS_JSON", "").strip()
    if not path:
        base = getattr(settings, "repo_root", "") or os.getcwd()
        cand = os.path.join(base, "data", "job_bench_tasks.json")
        path = cand if os.path.isfile(cand) else ""
    if not path or not os.path.isfile(path):
        return {}
    try:
        data = json.load(open(path, encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 —— 外部配置问题绝不拖垮主流程
        return {}


def _registry(settings: Any) -> Dict[str, Dict[str, Any]]:
    """内置(已核验)+ 外部 JSON 的合并数据集注册表。外部条目须含 rel 与 tasks 才生效。"""
    reg: Dict[str, Dict[str, Any]] = {k: v for k, v in _DATASETS.items()}
    for k, v in _external_datasets(settings).items():
        if isinstance(v, dict) and v.get("rel") and v.get("tasks"):
            reg[str(k)] = {"rel": v["rel"], "columns": list(v.get("columns", [])),
                           "tasks": list(v["tasks"]), "domain": v.get("domain", str(k))}
    return reg


def _dataset_name(settings: Any, reg: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    reg = reg if reg is not None else _registry(settings)
    name = (getattr(settings, "job_bench_dataset", "") or "framingham").strip().lower()
    return name if name in reg else ("framingham" if "framingham" in reg else next(iter(reg), "framingham"))


def _data_csv(settings: Any, rel: str) -> Optional[str]:
    root = getattr(settings, "job_bench_path", "") or ""
    if not root:
        return None
    if not os.path.isabs(root):
        base = getattr(settings, "repo_root", "") or os.getcwd()
        root = os.path.join(base, root)
    p = os.path.join(root, rel)
    return p if os.path.isfile(p) else None


def load_data_benchmark(settings: Any) -> Optional[DataBenchmark]:
    reg = _registry(settings)
    name = _dataset_name(settings, reg)
    spec = reg.get(name)
    if not spec:
        return None
    csv = _data_csv(settings, spec["rel"])
    if not csv:
        return None
    return DataBenchmark(name=name, data_path=csv, columns=list(spec["columns"]),
                         tasks=list(spec["tasks"]), domain=spec.get("domain", name))


# --------------------------------------------------------------------------- #
# 提示词 + 代码抽取
# --------------------------------------------------------------------------- #
def _system_prompt(bench: DataBenchmark, twin: Dict[str, Any]) -> str:
    return (
        f"你在做一个数据分析岗位的工作样本测试(work-sample):领域={bench.domain}。"
        "对一个真实数据集用 Python(pandas)求解问题。\n"
        f"【你的能力设定】{_competence_note(twin)} 请**如实按此水平**作答(能力不足会犯该水平常见的错:"
        "如列名弄错、过滤条件边界搞反、聚合口径不对、空值未处理)。\n\n"
        "【运行环境约定】\n"
        "- 数据集是一个 CSV,路径在变量 DATA_PATH 中,用 `df = pd.read_csv(DATA_PATH)` 读取。\n"
        f"- 列名(区分大小写):{bench.columns}\n"
        "- 只能用 pandas/numpy 等分析库;禁止文件写入、os、网络。\n"
        "- 把**最终数值答案**赋给变量 `RESULT`(一个数字)。\n"
        "【输出格式】只输出一个 ```python 代码块,不要额外解释。"
    )


_CODE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def _extract_code(text: str) -> str:
    if not text:
        return ""
    m = _CODE_RE.search(text)
    return (m.group(1) if m else text).strip()


def _to_float(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        m = re.search(r"-?\d+(?:\.\d+)?", x.replace(",", ""))
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


# --------------------------------------------------------------------------- #
# 单题:分身写代码 → code_exec 真跑 → (报错则自纠一次)→ 数值比对
# --------------------------------------------------------------------------- #
def _ask_code(llm: Any, messages: List[Dict[str, str]], settings: Any) -> str:
    from ..llm import build_messages  # noqa: F401 (保持与其它模块一致的导入位置)
    raw = llm.complete(messages, endpoint=getattr(settings, "policy", None),
                       task="real_data_sandbox", max_tokens=512, retries=1)
    return _extract_code(raw)


def _run_task(bench: DataBenchmark, twin: Dict[str, Any], task: Dict[str, Any],
              settings: Any, llm: Any) -> Dict[str, Any]:
    from ..llm import build_messages
    from ..tools.code_exec import run_python

    sys_p = _system_prompt(bench, twin)
    user_p = f"问题:{task['q']}\n请给出计算该答案的 Python 代码(答案赋给 RESULT)。"
    timeout = float(getattr(settings, "sandbox_timeout_sec", 20.0))
    max_retries = max(0, int(getattr(settings, "real_data_max_retries", 1)))

    code = result_val = None
    err = ""
    retried = 0
    try:
        code = _ask_code(llm, build_messages(sys_p, user_p), settings)
        for attempt in range(max_retries + 1):
            exec_res = run_python(code, data_path=bench.data_path, timeout=timeout)
            if exec_res.ok:
                result_val = _to_float(exec_res.result)
                if result_val is None:
                    result_val = _to_float(exec_res.stdout)
                if result_val is not None:
                    err = ""
                    break
                err = "执行成功但未得到数值 RESULT"
            else:
                err = (exec_res.error or exec_res.stderr or "执行失败").strip()
            if attempt < max_retries:              # 自纠:把报错回喂,让分身重写一次
                retried += 1
                fix_p = (f"你上一版代码执行失败或没有产出数值 RESULT。报错/问题:\n{err[:400]}\n"
                         f"上一版代码:\n```python\n{code}\n```\n"
                         "请修正后重新给出完整代码(仍把最终数值赋给 RESULT)。只输出一个 ```python 代码块。")
                code = _ask_code(llm, build_messages(sys_p, user_p + "\n\n" + fix_p), settings)
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {str(exc)[:160]}"

    correct = result_val is not None and abs(result_val - float(task["gold"])) <= float(task["tol"])
    _stdout = ""
    try:
        _stdout = (exec_res.stdout or "").strip()
    except Exception:  # noqa: BLE001
        _stdout = ""
    return {"id": task["id"], "gold": task["gold"], "result": result_val,
            "correct": bool(correct), "completed": result_val is not None,
            "retried": retried, "recovered": bool(correct and retried),
            "error": err[:200], "code_len": len(code or ""),
            "code": (code or "")[:4000], "question": task.get("q", ""), "stdout": _stdout[:600]}


def run_data_sandbox(twin: Dict[str, Any], settings: Any, llm: Any,
                     bench: Optional[DataBenchmark] = None) -> Optional[Dict[str, Any]]:
    """分身在真实数据集上写 Python 求解 N 题,数值对标准答案。不可用 → None。"""
    bench = bench or load_data_benchmark(settings)
    if bench is None or not bench.tasks or llm is None:
        return None
    n = max(1, int(getattr(settings, "real_sandbox_cases", 6)))
    tasks = bench.tasks[:n]
    per_case = [_run_task(bench, twin, t, settings, llm) for t in tasks]
    total = len(per_case)
    n_correct = sum(1 for r in per_case if r["correct"])
    n_completed = sum(1 for r in per_case if r["completed"])
    n_recovered = sum(1 for r in per_case if r["recovered"])
    tsr = n_correct / total                                   # 等权正确率
    wtsr, _ = weighted_tsr(tasks, per_case, settings)         # 难度加权 TSR(hard 题更值钱)
    overall = round(100.0 * wtsr, 2)                          # overall 采用难度加权 TSR
    metrics = {"task_success_rate": round(tsr, 3), "difficulty_weighted_tsr": wtsr,
               "execution_completion_rate": round(n_completed / total, 3),
               "conditional_tsr": round(n_correct / n_completed, 3) if n_completed else 0.0,
               "self_correction_recoveries": n_recovered}
    # 分身在沙盒内的**具体运行流程**:优先取"报错后自纠并恢复"的题为代表,完整展示
    # 感知→写码→执行(报错)→据报错重写→复跑通过→对标答的自纠闭环;否则退回第一题。
    _rep = next((r for r in per_case if r.get("recovered")), per_case[0] if per_case else {})
    run_steps = [
        {"step": 0, "action": "载入真实数据集",
         "observation": f"题目 {total} 道(数值型,已核验标准答案)"},
        {"step": 0, "action": "分身针对题目编写 Python(pandas)",
         "observation": f"题:{str(_rep.get('question', ''))[:120]}" if _rep else "—"},
    ]
    if _rep.get("retried"):
        run_steps += [
            {"step": 0, "action": "code_exec 首次执行报错",
             "observation": f"分身第一版代码执行失败:{str(_rep.get('error') or '未产出数值 RESULT')[:120]}"},
            {"step": 0, "action": "分身自纠:据报错重写代码后复跑",
             "observation": (f"把报错回喂给分身,重写 {int(_rep.get('retried'))} 次后复跑"
                             + ("通过 ✓ 产出 RESULT=" + str(_rep.get("result"))
                                if _rep.get("completed") else "仍未通过"))},
        ]
    else:
        run_steps.append(
            {"step": 0, "action": "code_exec 隔离执行(AST 校验 + 受限内置)",
             "observation": (f"产出数值 RESULT={_rep.get('result')}" if _rep.get("completed")
                             else f"未产出数值:{str(_rep.get('error', ''))[:120]}")})
    run_steps += [
        {"step": 0, "action": "数值对已核验标准答案(容差比对)",
         "observation": (f"结果={_rep.get('result')} 标答={_rep.get('gold')} "
                         f"{'✓ 命中' if _rep.get('correct') else '✗ 偏差'}")},
        {"step": 0, "action": "汇总难度加权 TSR",
         "observation": f"{n_correct}/{total} 命中 → overall={overall}/100(hard 题权重更高)"},
    ]
    for _i, _st in enumerate(run_steps, 1):
        _st["step"] = _i
    run = {"engine": "实操沙盒 · code_exec", "code": _rep.get("code", ""),
           "retries": sum(int(r.get("retried", 0)) for r in per_case),
           "scored_by": "numeric_gold_tolerance",
           "result_preview": f"首题结果={_rep.get('result')} / 标答={_rep.get('gold')}" if _rep else "",
           "stdout": _rep.get("stdout", ""), "steps": run_steps}
    return {"overall": overall, "metrics": metrics, "n_cases": total, "n_correct": n_correct,
            "benchmark": bench.name, "output_field": "numeric_answer", "per_case": per_case,
            "run": run}
