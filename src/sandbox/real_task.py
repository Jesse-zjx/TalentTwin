"""真沙盒(method=real):数字分身在**真实业务任务**上做决策 → 与 ground-truth 逐条比对。

与 mock/sim 的本质区别
----------------------
- mock:overall 由面试证据线性派生(与面试分非独立,REPORT §7 已披露的短板)。
- sim :LLM 基于分身画像"估"四项指标(仍是主观估计)。
- real:分身(用候选人竞争力画像驱动的 LLM)在 **SOP-Bench** 真实任务上,读 SOP、
        调用 mock 工具、做出决策,产出与数据集**标准答案逐条比对** → 客观 Task Success Rate。
        打分是**真实/可判定**的;表现是"按分身竞争力水平模拟"的——如实标注,不夸大。

数据来源:SOP-Bench(amazon-science,CC-BY-NC-4.0)。按路径引用,不入库(见 .gitignore)。
每个 benchmark 目录含:sop.txt / toolspecs.json / tools.py(离线 mock 工具) /
test_set_with_outputs.csv(含标准答案列)。缺失时上层自动回退 mock/sim,保证零依赖可复现。

诚实定位:这是"LLM 按分身竞争力水平作答 + 确定性判分"的工作样本模拟(work-sample),
判分客观独立于面试分,故"面试分↔沙盒分一致性"成为真正的交叉验证。
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# --------------------------------------------------------------------------- #
# 难度加权:题目按 level 赋权(easy<medium<hard),难题答对更值钱 → 更贴近真实岗位区分度。
# 无 level 的题默认 easy(权重 1.0),故对未标注难度的基准零影响(向后兼容)。
# 可用 settings.sandbox_level_weights 覆盖(如 {"hard":3}),便于评委按岗位调权。
# --------------------------------------------------------------------------- #
_LEVEL_WEIGHT = {"easy": 1.0, "medium": 1.5, "hard": 2.0}


def case_weight(item: Any, settings: Any = None) -> float:
    lvl = (item.get("level", "easy") if isinstance(item, dict)
           else getattr(item, "level", "easy")) or "easy"
    lvl = str(lvl).lower()
    wmap = _LEVEL_WEIGHT
    ov = getattr(settings, "sandbox_level_weights", None) if settings is not None else None
    if isinstance(ov, dict) and ov:
        wmap = {**_LEVEL_WEIGHT, **{str(k).lower(): float(v) for k, v in ov.items()}}
    return float(wmap.get(lvl, 1.0))


def weighted_tsr(cases: List[Any], per_case: List[Dict[str, Any]], settings: Any = None):
    """返回 (难度加权 TSR, weights);对每条 per_case 就地补上 level/weight 便于前端解释。"""
    weights = [case_weight(c, settings) for c in cases]
    wsum = sum(weights) or 1.0
    wcorrect = sum(w for w, r in zip(weights, per_case) if r.get("correct"))
    for r, w, c in zip(per_case, weights, cases):
        r["weight"] = round(w, 2)
        r.setdefault("level", (c.get("level", "easy") if isinstance(c, dict)
                               else getattr(c, "level", "easy")) or "easy")
    return round(wcorrect / wsum, 3), weights


# --------------------------------------------------------------------------- #
# 一、数据集加载(按路径,缺失即优雅返回 None → 上层回退)
# --------------------------------------------------------------------------- #
@dataclass
class RealBenchmark:
    name: str
    sop_text: str
    tool_specs: List[Dict[str, Any]]
    manager: Any                       # 动态载入的 *Manager 实例(process_tool_call)
    output_field: str                  # 主决策字段(多字段时取第一个,用于展示/allowed_values)
    input_columns: List[str]
    cases: List[Dict[str, Any]] = field(default_factory=list)   # [{inputs, expected, expected_all}]
    allowed_values: List[str] = field(default_factory=list)
    output_fields: List[str] = field(default_factory=list)      # 全部决策字段(支持多输出 SOP)


def _bench_dir(settings: Any) -> Optional[str]:
    root = getattr(settings, "sop_bench_path", "") or ""
    name = getattr(settings, "sop_bench_name", "") or ""
    if not root or not name:
        return None
    # 相对路径按仓库根解析(config.repo_root 或 cwd)
    if not os.path.isabs(root):
        base = getattr(settings, "repo_root", "") or os.getcwd()
        root = os.path.join(base, root)
    d = os.path.join(root, name)
    return d if os.path.isdir(d) else None


def _load_tool_manager(tools_path: str):
    """动态导入 benchmark 的 tools.py,取其中的 *Manager 类实例(仅依赖 pandas,自包含)。"""
    mod_name = f"_sopbench_tools_{os.path.basename(os.path.dirname(tools_path))}"
    spec = importlib.util.spec_from_file_location(mod_name, tools_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载工具模块:{tools_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    for attr in dir(module):
        if attr.endswith("Manager") and not attr.startswith("_"):
            return getattr(module, attr)()
    raise ImportError(f"{tools_path} 中未找到 *Manager 类")


def load_benchmark(settings: Any) -> Optional[RealBenchmark]:
    """加载 SOP-Bench benchmark;任一环节缺失/失败 → 返回 None(上层回退,不抛)。"""
    d = _bench_dir(settings)
    if not d:
        return None
    try:
        import pandas as pd

        meta = json.load(open(os.path.join(d, "metadata.json"), encoding="utf-8"))
        out_cols = meta.get("output_columns") or []
        in_cols = meta.get("input_columns") or []
        if not out_cols:                # 至少要有一个决策字段;支持单/多输出 SOP
            return None
        output_field = out_cols[0]      # 主字段(展示 + allowed_values 归一)
        sop_text = open(os.path.join(d, "sop.txt"), encoding="utf-8").read()
        tool_specs = json.load(open(os.path.join(d, "toolspecs.json"), encoding="utf-8"))

        csv_path = os.path.join(d, "test_set_with_outputs.csv")
        if not os.path.exists(csv_path):
            csv_path = os.path.join(d, "data.csv")
        df = pd.read_csv(csv_path)
        present = [c for c in out_cols if c in df.columns]
        if not present:
            return None
        output_field = present[0]

        manager = _load_tool_manager(os.path.join(d, "tools.py"))

        cases: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            inputs = {c: row[c] for c in in_cols if c in df.columns}
            expected_all = {c: str(row[c]).strip() for c in present}
            cases.append({"inputs": inputs, "expected": expected_all.get(output_field, ""),
                          "expected_all": expected_all})
        allowed = sorted({c["expected"].lower() for c in cases if c["expected"]})
        return RealBenchmark(name=meta.get("name", os.path.basename(d)), sop_text=sop_text,
                             tool_specs=tool_specs, manager=manager, output_field=output_field,
                             input_columns=in_cols, cases=cases, allowed_values=allowed,
                             output_fields=present)
    except Exception:  # noqa: BLE001 —— 数据集问题绝不拖垮主流程
        return None


# --------------------------------------------------------------------------- #
# 二、提示词:分身按竞争力水平作答 + JSON 工具协议
# --------------------------------------------------------------------------- #
def _tools_summary(tool_specs: List[Dict[str, Any]]) -> str:
    lines = []
    for t in tool_specs:
        spec = t.get("toolSpec", t)
        name = spec.get("name", "")
        desc = (spec.get("description", "") or "").strip().split("\n")[0][:160]
        props = (((spec.get("inputSchema", {}) or {}).get("json", {}) or {}).get("properties", {}) or {})
        args = ",".join(props.keys())
        lines.append(f"- {name}({args}): {desc}")
    return "\n".join(lines)


def _competence_note(twin: Dict[str, Any]) -> str:
    """把分身竞争力画像翻译成**努力程度/尽责度**这一行为特质(诚实:这是一个被披露的能力模拟)。

    诚信设计:这里**只设定投入与细致程度**(一个真实的行为构念:conscientiousness),
    **不指示任何具体错误操作**。是否犯错完全交给"低投入 × 任务本身的陷阱"自然发生——
    判分仍由 code_exec 真跑 + 数值对标答客观完成,不存在写死的错误或结果。
    """
    sd = float(twin.get("skill_depth", 0.5) or 0.5)
    own = str(twin.get("ownership", "unknown"))
    collab = str(twin.get("collaboration", "unknown"))
    if sd >= 0.75:
        style = ("投入且细致:会通读要求、仔细核对每个约束与边界条件后再动手,交付前自检。")
    elif sd >= 0.5:
        style = ("基本称职:能完成主干,但投入中等,复杂或模糊之处偶有把握不足,不总会逐一复核。")
    else:
        style = ("投入较低、比较随意:倾向于快速给出答案,不太会仔细核对约束细节或复查边界情形,"
                 "遇到复杂要求容易只做个大概。请按这一投入水平如实作答,不要额外拔高细致程度。")
    extra = []
    if own == "high":
        extra.append("责任心强,会主动查全信息再决策")
    if collab == "collaborative":
        extra.append("遇到不确定倾向于按流程标注待补充信息而非武断")
    tail = ("；" + "、".join(extra)) if extra else ""
    return f"技术深度≈{sd:.2f}。作答投入度:{style}{tail}"


def _system_prompt(bench: RealBenchmark, twin: Dict[str, Any]) -> str:
    fields = bench.output_fields or [bench.output_field]
    fo_spec = ",".join(f'"{f}":"取值"' for f in fields)
    allowed_line = f"  {bench.output_field} 只能取:{bench.allowed_values}。\n"
    if len(fields) > 1:
        allowed_line += f"  final_output 必须同时给出全部决策字段:{fields}。\n"
    return (
        "你在参加一个岗位工作样本测试(work-sample):扮演一名合规/风控审查专员,"
        "严格依据下面的标准作业程序(SOP)处理一个业务案例。\n"
        f"【你的能力设定】{_competence_note(twin)}\n"
        "请**如实按上述能力水平**作答(能力不足就会犯该水平常见的错误),不要超水平发挥。\n\n"
        f"【SOP】\n{bench.sop_text.strip()}\n\n"
        f"【可用工具】(通过工具获取数据,勿凭空编造字段)\n{_tools_summary(bench.tool_specs)}\n\n"
        "【交互协议】每一步只输出一个 JSON 对象,二选一:\n"
        '  1) 调用工具:{"thought":"简述","tool":"工具名","tool_input":{...}}\n'
        f'  2) 给出最终决策:{{"thought":"简述","final_output":{{{fo_spec}}}}}\n'
        f"{allowed_line}"
        "只输出 JSON,不要额外文字。"
    )


# --------------------------------------------------------------------------- #
# 三、单案例:工具使用循环(用我们自己的 LLMClient 驱动)
# --------------------------------------------------------------------------- #
def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[start:i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def _run_case(bench: RealBenchmark, twin: Dict[str, Any], case: Dict[str, Any],
              settings: Any, llm: Any) -> Dict[str, Any]:
    from ..llm import build_messages

    intake = {k: (None if v is None else str(v)) for k, v in case["inputs"].items()}
    messages = [
        {"role": "system", "content": _system_prompt(bench, twin)},
        {"role": "user", "content": "案例受理数据(intake):\n" + json.dumps(intake, ensure_ascii=False)
                                    + "\n请开始处理。"},
    ]
    fields = bench.output_fields or [bench.output_field]
    max_calls = int(getattr(settings, "real_sandbox_max_tool_calls", 12))
    tool_calls = 0
    decision: Optional[str] = None
    decision_all: Dict[str, str] = {}
    completed = False
    for _ in range(max_calls + 2):
        raw = llm.complete(messages, endpoint=getattr(settings, "policy", None),
                           task="real_sandbox", max_tokens=512, retries=1)
        obj = _extract_json(raw)
        if not obj:
            messages.append({"role": "user", "content": '格式错误。只输出一个 JSON 对象。'})
            continue
        messages.append({"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)})
        if "final_output" in obj and isinstance(obj["final_output"], dict):
            fo = obj["final_output"]
            decision = str(fo.get(bench.output_field, "")).strip()
            decision_all = {f: str(fo.get(f, "")).strip() for f in fields}
            completed = True
            break
        tool = obj.get("tool")
        if tool and tool_calls < max_calls:
            tool_calls += 1
            try:
                result = bench.manager.process_tool_call(tool, obj.get("tool_input", {}) or {})
                obs = json.dumps(result, ensure_ascii=False, default=str)[:1200]
            except Exception as exc:  # noqa: BLE001 —— 工具报错回喂,给模型自纠机会
                obs = f'{{"error":"{type(exc).__name__}: {str(exc)[:160]}"}}'
            messages.append({"role": "user", "content": f"工具[{tool}]结果:{obs}"})
        else:
            messages.append({"role": "user",
                             "content": f'工具调用已达上限,请立即给出 final_output({bench.output_field})。'})
    exp_all = case.get("expected_all") or {}
    if len(fields) > 1 and exp_all:     # 多输出:全部字段都命中才算 correct
        correct = completed and all(_fuzzy_eq(decision_all.get(f), exp_all.get(f)) for f in fields)
    else:
        correct = completed and _fuzzy_eq(decision, case["expected"])
    return {"expected": case["expected"], "decision": decision, "completed": completed,
            "tool_calls": tool_calls, "correct": bool(correct),
            "expected_all": exp_all, "decision_all": decision_all}


# --------------------------------------------------------------------------- #
# 四、判分(确定性,与 SOP-Bench 判定口径一致:归一化 + 模糊匹配)
# --------------------------------------------------------------------------- #
_NULL = {"none", "null", "na", "n/a", "nan", "unknown", ""}


def _fuzzy_eq(pred: Optional[str], exp: Optional[str]) -> bool:
    p = (pred or "").lower().strip()
    e = (exp or "").lower().strip()
    if p in _NULL or e in _NULL:
        return p in _NULL and e in _NULL
    if p == e:
        return True
    pc = p.replace("_", " ").replace("-", " ")
    ec = e.replace("_", " ").replace("-", " ")
    return pc == ec or pc in ec or ec in pc


# --------------------------------------------------------------------------- #
# 五、对外入口
# --------------------------------------------------------------------------- #
def run_real_sandbox(twin: Dict[str, Any], settings: Any, llm: Any,
                     bench: Optional[RealBenchmark] = None) -> Optional[Dict[str, Any]]:
    """在真实任务上跑分身,返回 {overall, metrics, per_case, ...};不可用则 None。"""
    bench = bench or load_benchmark(settings)
    if bench is None or not bench.cases or llm is None:
        return None
    n = max(1, int(getattr(settings, "real_sandbox_cases", 6)))
    cases = bench.cases[:n]                     # 固定前 N 例:所有候选人同题,可比、公平
    per_case = [_run_case(bench, twin, c, settings, llm) for c in cases]
    total = len(per_case)
    n_correct = sum(1 for r in per_case if r["correct"])
    n_completed = sum(1 for r in per_case if r["completed"])
    tsr = n_correct / total                     # Task Success Rate(客观·等权)
    ecr = n_completed / total                   # Execution Completion Rate
    wtsr, _ = weighted_tsr(cases, per_case, settings)   # 难度加权 TSR(难题答对更值钱)
    avg_calls = round(sum(r["tool_calls"] for r in per_case) / total, 2)
    overall = round(100.0 * wtsr, 2)            # overall 采用难度加权 TSR
    metrics = {"task_success_rate": round(tsr, 3), "difficulty_weighted_tsr": wtsr,
               "execution_completion_rate": round(ecr, 3),
               "conditional_tsr": round(n_correct / n_completed, 3) if n_completed else 0.0,
               "avg_tool_calls": avg_calls}
    return {"overall": overall, "metrics": metrics, "n_cases": total,
            "n_correct": n_correct, "benchmark": bench.name, "output_field": bench.output_field,
            "per_case": per_case}
