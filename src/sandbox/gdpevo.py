"""真沙盒·GDPevo 家族(method=gdpevo):分身在**真实企业业务任务**上真写 Python → 沙盒真跑 →
产出结构化 JSON 答案 → 用 **GDPevo 上游自带评测器**(rubric 加权)客观打分。

在本仓的定位(第 4 个真实执行数据源)
------------------------------------
- real(SOP-Bench):工具编排 + 决策标签匹配(工业 SOP)。
- real_data(Job-Bench):对单表数据集写 pandas,数值对标答。
- **gdpevo(本模块)**:面向企业 CRM/ERP/Finance 的**多表、结构化输出**真实任务 —— 分身读多张业务表
  (`env/data/*.json` 注入沙盒),真写 Python 产出与 `answer_template.json` 同构的答案 dict,
  再由上游 `eval.sh`→`evaluate.py` 按 rubric 加权判分。判分确定性、独立于面试分。

数据来源:GDPevo(Apache-2.0),见 data/external/gdpevo/ATTRIBUTION.md(仅保留最小执行子集)。
原任务假设经 mock API 取数,我们改为把 env/data 直接作只读变量注入(业务语义等价),评测器未改。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .real_task import _competence_note


# --------------------------------------------------------------------------- #
# 任务注册表:name → 上游 task_group / split / idx + 元信息(domain/level/权重)
# --------------------------------------------------------------------------- #
_GDP_TASKS: Dict[str, Dict[str, Any]] = {
    "erp_expense_close": {
        "group": "task_group_005", "split": "train", "idx": "001", "level": "hard", "weight": 2.0,
        "domain": "ERP · 报销到应付(AP)关账复核",
        "brief": "对一批费用报销单,区分已结清/可留在关账批次/需负责人整改后才可放款,并给出应付未结余额与关账状态。",
    },
    "crm_lead_capture": {
        "group": "task_group_001", "split": "train", "idx": "001", "level": "hard", "weight": 2.0,
        "domain": "CRM · 会后线索交接审计",
        "brief": "审计会后 CRM 交接:核对赞助商状态与收入、识别合格非赞助商线索、排除无效记录,并给出跟进与 CRM 动作计数。",
    },
}

_DEFAULT_TASK = "erp_expense_close"


@dataclass
class GdpTask:
    name: str
    domain: str
    brief: str
    level: str
    weight: float
    prompt: str
    template: Dict[str, Any]
    data_vars: Dict[str, Any]            # 注入沙盒的业务表(变量名 → list/dict)
    gold: Dict[str, Any]
    eval_sh: str                         # 上游 eval.sh 绝对路径
    group_dir: str


# --------------------------------------------------------------------------- #
# 定位与加载
# --------------------------------------------------------------------------- #
def _gdp_root(settings: Any) -> str:
    base = getattr(settings, "repo_root", "") or os.getcwd()
    return os.path.join(base, "data", "external", "gdpevo", "task_groups")


def gdp_task_name(settings: Any) -> str:
    name = (getattr(settings, "gdpevo_task", "") or "").strip()
    return name if name in _GDP_TASKS else _DEFAULT_TASK


def load_gdp_task(settings: Any, name: Optional[str] = None) -> Optional[GdpTask]:
    name = name or gdp_task_name(settings)
    spec = _GDP_TASKS.get(name)
    if not spec:
        return None
    root = _gdp_root(settings)
    gdir = os.path.join(root, spec["group"])
    tdir = os.path.join(gdir, f"{spec['split']}_tasks", spec["idx"])
    prompt_p = os.path.join(tdir, "input", "prompt.txt")
    tmpl_p = os.path.join(tdir, "input", "payloads", "answer_template.json")
    gold_p = os.path.join(tdir, "output", "answer.json")
    eval_sh = os.path.join(tdir, "eval", "eval.sh")
    data_dir = os.path.join(gdir, "env", "data")
    if not (os.path.isfile(prompt_p) and os.path.isfile(tmpl_p) and os.path.isfile(gold_p)
            and os.path.isfile(eval_sh) and os.path.isdir(data_dir)):
        return None
    try:
        prompt = open(prompt_p, encoding="utf-8").read()
        template = json.load(open(tmpl_p, encoding="utf-8"))
        gold = json.load(open(gold_p, encoding="utf-8"))
        data_vars: Dict[str, Any] = {}
        for fn in sorted(os.listdir(data_dir)):
            if fn.endswith(".json") and fn != "manifest.json":
                data_vars[fn[:-5]] = json.load(open(os.path.join(data_dir, fn), encoding="utf-8"))
    except Exception:  # noqa: BLE001 —— 数据集损坏不拖垮主流程
        return None
    if not data_vars:
        return None
    return GdpTask(name=name, domain=spec["domain"], brief=spec["brief"],
                   level=spec.get("level", "hard"), weight=float(spec.get("weight", 2.0)),
                   prompt=prompt, template=template, data_vars=data_vars, gold=gold,
                   eval_sh=os.path.abspath(eval_sh), group_dir=os.path.abspath(gdir))


# --------------------------------------------------------------------------- #
# 提示词构造(把业务表 schema 讲清楚,让分身能写出可跑的 Python)
# --------------------------------------------------------------------------- #
def _schema_hint(data_vars: Dict[str, Any]) -> str:
    lines = []
    for name, v in data_vars.items():
        if isinstance(v, list):
            keys = list(v[0].keys())[:16] if v and isinstance(v[0], dict) else []
            lines.append(f"- `{name}`:list,共 {len(v)} 条记录;每条字段 = {keys}")
        elif isinstance(v, dict):
            lines.append(f"- `{name}`:dict,键 = {list(v.keys())[:16]}")
    return "\n".join(lines)


def _system_prompt(task: GdpTask, twin: Dict[str, Any]) -> str:
    schema = _schema_hint(task.data_vars)
    tmpl = json.dumps(task.template, ensure_ascii=False, indent=2)
    return (
        f"你在完成一个真实企业业务岗位的工作样本测试(work-sample):领域={task.domain}。\n"
        f"【你的能力设定】{_competence_note(twin)} 请**如实按此水平**作答(能力不足会犯该水平常见错误:"
        "口径搞反、边界条件遗漏、跨表关联错、金额单位/精度不对、状态枚举误判)。\n\n"
        "【运行环境约定】\n"
        "- 业务数据已作为只读 Python 变量注入(无需也禁止读文件/网络),可直接使用:\n"
        f"{schema}\n"
        "- 只能用 Python 标准分析能力(内置类型 + json/collections/itertools/datetime/decimal);"
        "禁止文件写入、os、网络、open。\n"
        "- 把**最终答案 dict**赋给变量 `RESULT`,其结构须与下面的答案模板一一对应(键名、类型、排序、单位均需遵守):\n"
        f"{tmpl}\n"
        "- 列表类字段按模板要求排序;金额/计数遵守模板的单位与精度说明。\n"
        "【输出格式】只输出一个 ```python 代码块,不要额外解释。"
    )


_CODE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def _extract_code(text: str) -> str:
    if not text:
        return ""
    m = _CODE_RE.search(text)
    return (m.group(1) if m else text).strip()


# --------------------------------------------------------------------------- #
# 评分:优先跑上游 eval.sh(faithful);解析失败则回退到通用逐字段比对
# --------------------------------------------------------------------------- #
def _extract_report_json(text: str) -> Optional[Dict[str, Any]]:
    """从(可能夹杂日志的)评测器 stdout 里抽出**顶层**报告 JSON 对象。

    评测器通常直接打印一个完整 JSON;先整体解析。失败再从每个 `{` 向后找平衡闭合,
    取第一个能解析**且含 score 类字段**的对象(避免误取 details 里的内层小对象)。
    """
    t = (text or "").strip()
    try:
        d = json.loads(t)
        if isinstance(d, dict):
            return d
    except Exception:  # noqa: BLE001
        pass
    _score_keys = ("score", "total_score", "overall_score", "final_score",
                   "earned_weight", "details", "results", "checks")
    for m in re.finditer(r"\{", t):
        chunk = t[m.start():]
        depth = 0
        for i, ch in enumerate(chunk):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        d = json.loads(chunk[:i + 1])
                    except Exception:  # noqa: BLE001
                        break
                    if isinstance(d, dict) and any(k in d for k in _score_keys):
                        return d
                    break
    return None


def _score_from_report(d: Dict[str, Any]) -> Optional[float]:
    for k in ("score", "total_score", "overall_score", "final_score"):
        v = d.get(k)
        if isinstance(v, (int, float)):
            return max(0.0, min(1.0, float(v)))
    ew, tw = d.get("earned_weight"), d.get("total_weight")
    if isinstance(ew, (int, float)) and isinstance(tw, (int, float)) and tw:
        return max(0.0, min(1.0, ew / tw))
    dets = d.get("details") or d.get("results") or d.get("checks")
    if isinstance(dets, list) and dets:
        tot = earned = 0.0
        for it in dets:
            w = float(it.get("weight", 1) or 1)
            ok = bool(it.get("matched", it.get("passed", it.get("correct", False))))
            tot += w
            earned += w if ok else 0.0
        if tot:
            return earned / tot
    return None


def _run_upstream_eval(task: GdpTask, pred: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """把预测写盘,跑上游 eval.sh(bash),解析归一化分数与逐字段明细。失败→None。"""
    fd, pred_path = tempfile.mkstemp(prefix="gdp_pred_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(pred, f, ensure_ascii=False)
        proc = subprocess.run(["bash", task.eval_sh, pred_path],
                              capture_output=True, text=True, timeout=60, cwd=task.group_dir)
        report = _extract_report_json((proc.stdout or "") + "\n" + (proc.stderr or ""))
        if not report:
            return None
        score = _score_from_report(report)
        if score is None:
            return None
        return {"score": score, "report": report}
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            os.remove(pred_path)
        except OSError:
            pass


def _match(a: Any, b: Any) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        try:
            return {json.dumps(x, sort_keys=True) for x in a} == {json.dumps(x, sort_keys=True) for x in b}
        except TypeError:
            return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(float(a), 2) == round(float(b), 2)
    return a == b


def _fallback_score(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    """通用逐字段比对(等权):上游评测器不可用时的稳健兜底。"""
    keys = list(gold.keys())
    per = []
    for k in keys:
        ok = isinstance(pred, dict) and k in pred and _match(pred.get(k), gold.get(k))
        per.append({"key": k, "matched": bool(ok)})
    earned = sum(1 for p in per if p["matched"])
    return {"score": earned / len(keys) if keys else 0.0, "details": per, "fallback": True}


# --------------------------------------------------------------------------- #
# 单次执行:分身写代码 → code_exec 真跑(注入业务表)→ (报错自纠一次)→ 上游评测
# --------------------------------------------------------------------------- #
def _ask_code(llm: Any, messages: List[Dict[str, str]], settings: Any) -> str:
    # 企业多表任务代码较长;推理型模型还会先消耗大量思考 token,预算过小会导致"只思考不输出"。
    budget = int(getattr(settings, "gdpevo_max_tokens", 0) or 8000)
    raw = llm.complete(messages, endpoint=getattr(settings, "policy", None),
                       task="gdpevo_sandbox", max_tokens=budget, retries=1)
    return _extract_code(raw)


def run_gdpevo(twin: Dict[str, Any], settings: Any, llm: Any,
               task: Optional[GdpTask] = None) -> Optional[Dict[str, Any]]:
    """分身在 GDPevo 真实企业任务上真写 Python 求解 → 上游 rubric 加权判分。不可用 → None(回退)。"""
    task = task or load_gdp_task(settings)
    if task is None or llm is None:
        return None
    from ..llm import build_messages
    from ..tools.code_exec import run_python

    sys_p = _system_prompt(task, twin)
    user_p = (f"任务说明(真实企业业务任务,原文):\n{task.prompt.strip()}\n\n"
              "请基于注入的业务表变量,写 Python 计算答案,并把答案 dict 赋给 RESULT(严格对齐答案模板)。")
    timeout = float(getattr(settings, "sandbox_timeout_sec", 25.0))
    max_retries = max(0, int(getattr(settings, "real_data_max_retries", 1)))
    extra = ["json", "collections", "itertools", "datetime", "decimal", "re", "math", "statistics"]

    code = _ask_code(llm, build_messages(sys_p, user_p), settings)
    result_obj: Optional[Dict[str, Any]] = None
    err = ""
    retried = 0
    for attempt in range(max_retries + 1):
        exec_res = run_python(code, inject=task.data_vars, extra_modules=extra, timeout=timeout)
        if exec_res.ok and isinstance(exec_res.result, dict):
            result_obj = exec_res.result
            err = ""
            break
        err = ("执行成功但 RESULT 非 dict" if exec_res.ok
               else (exec_res.error or exec_res.stderr or "执行失败").strip())
        if attempt < max_retries:
            retried += 1
            fix_p = (f"你上一版代码执行失败或 RESULT 不是与模板对齐的 dict。报错/问题:\n{err[:400]}\n"
                     f"上一版代码:\n```python\n{code}\n```\n"
                     "请修正后重新给出完整代码(仍把答案 dict 赋给 RESULT)。只输出一个 ```python 代码块。")
            code = _ask_code(llm, build_messages(sys_p, user_p + "\n\n" + fix_p), settings)

    pred = result_obj if isinstance(result_obj, dict) else {}
    scored = _run_upstream_eval(task, pred) if pred else None
    scored_by = "upstream_rubric_evaluator"
    if scored is None:                                   # 上游评测器不可用 → 通用兜底
        scored = _fallback_score(pred, task.gold)
        scored_by = "fieldwise_fallback"
    score = float(scored["score"])

    # 逐字段明细 → per_case(复用 real_data 的证据渲染)
    per_case: List[Dict[str, Any]] = []
    report = scored.get("report") or {}
    dets = (report.get("details") or report.get("results") or report.get("checks")
            or scored.get("details") or [])
    for it in (dets if isinstance(dets, list) else [])[:12]:
        key = str(it.get("key") or it.get("label") or it.get("field") or it.get("goal") or "field")
        ok = bool(it.get("matched", it.get("passed", it.get("correct", False))))
        per_case.append({"id": key, "level": task.level, "weight": float(it.get("weight", 1) or 1),
                         "result": "命中" if ok else "偏差", "gold": "rubric", "correct": ok,
                         "completed": bool(pred), "error": ""})
    if not per_case:                                     # 至少给一条总览证据
        per_case.append({"id": task.name, "level": task.level, "weight": task.weight,
                         "result": f"rubric得分={round(score, 3)}", "gold": "1.0",
                         "correct": score >= 0.999, "completed": bool(pred),
                         "error": err[:160]})

    n_cases = len(per_case)
    n_correct = sum(1 for c in per_case if c["correct"])
    overall = round(100.0 * score, 2)
    metrics = {                                          # 全部为 float(SandboxResult.metrics 约束)
        "task_success_rate": round(score, 3),           # 与 real_data 同字段名,便于一致性交叉校验
        "difficulty_weighted_tsr": round(score, 3),     # 上游 rubric 本身即加权
        "rubric_score": round(score, 3),
        "execution_completion_rate": 1.0 if pred else 0.0,
        "self_correction_recoveries": 1.0 if (retried and pred) else 0.0,
    }
    # 分身在沙盒内的**具体运行流程**(供招聘方展开查看:读表→写码→隔离执行→产出答案→上游判分)
    _vars = list(task.data_vars.keys()) if isinstance(task.data_vars, dict) else []
    _last_stdout = ""
    try:
        _last_stdout = (exec_res.stdout or "").strip()  # 最后一次执行的 stdout
    except Exception:  # noqa: BLE001
        _last_stdout = ""
    run_steps = [
        {"step": 1, "action": "读取真实企业业务任务与业务表",
         "observation": f"任务 {task.name}(域={task.domain});注入业务表变量:{', '.join(_vars) or '—'}"},
        {"step": 2, "action": "分身编写 Python 求解代码",
         "observation": f"生成代码 {len(code or '')} 字符" + (f";自纠 {retried} 次后可执行" if retried else "")},
        {"step": 3, "action": "code_exec 隔离执行(AST 校验 + 受限内置 + 注入业务表)",
         "observation": "执行成功,产出结构化 RESULT" if pred else f"执行未产出有效答案:{err[:120]}"},
        {"step": 4, "action": "产出结构化 JSON 答案",
         "observation": (json.dumps(pred, ensure_ascii=False)[:280] if pred else "无有效答案")},
        {"step": 5, "action": f"上游评测器按 rubric 加权判分({scored_by})",
         "observation": f"rubric 得分={round(score, 3)} → overall={overall}/100"},
    ]
    run = {"engine": "实操沙盒 · code_exec", "code": (code or "")[:4000],
           "retries": retried, "scored_by": scored_by,
           "result_preview": json.dumps(pred, ensure_ascii=False)[:1200] if pred else "",
           "stdout": _last_stdout[:1200], "steps": run_steps}
    return {"overall": overall, "metrics": metrics, "n_cases": n_cases, "n_correct": n_correct,
            "benchmark": task.name, "output_field": "answer_json",
            "per_case": per_case, "domain": task.domain, "code_len": len(code or ""),
            "run": run,
            "scored_by": scored_by}                       # 字符串放顶层,不塞进 float-only 的 metrics
