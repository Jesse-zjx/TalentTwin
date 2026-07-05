"""数字分身适配度评分:从面试证据派生分身画像,在岗位任务维度上算**确定性适配度**。

契约(稳定):
  build_task(role:dict) -> dict                  # 见 tasks.py
  run_sandbox(payload:dict, settings=None) -> dict
  summarize_cohort_sandbox(results:list) -> dict

诚实定位(KDD 合规,勿夸大):这是**基于面试证据的确定性适配度评分**,非真实环境执行、
非 LLM 驱动模拟。overall 由 4 个证据派生指标按权重线性合成;为稳健化做 N 次确定性重采样
(对同一基值叠加 hash 派生的小扰动再取均值,降低单点敏感性),**不是真随机/大数定律**。
overall 与面试分同量纲(0~100),用于"面试分↔适配度分一致性"交叉校验。真 LLM 驱动模拟为未来工作。
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional

from ..tools.retrieval import tokenize
from .digital_twin import build_twin
from .scenarios import build_scenario

_GAP_FLAG = 20.0
_METRIC_WEIGHTS = {"throughput": 0.2, "quality": 0.3,
                   "collaboration_quality": 0.2, "decision_quality": 0.3}


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def role_fit(role: Dict[str, Any], twin: Dict[str, Any]) -> float:
    """岗位匹配度 0~1:分身技能 与 岗位硬性要求/JD 的词重叠。让跨岗位适配度有区分度。"""
    rtoks: set = set()
    for r in (role.get("must_have") or []):
        rtoks |= {t for t in tokenize(r) if len(t) >= 2}
    if not rtoks:
        rtoks = {t for t in tokenize(role.get("summary", "")) if len(t) >= 2}
    if not rtoks:
        return 1.0
    ptoks = {t for t in tokenize(" ".join(twin.get("skills", []))) if len(t) >= 2}
    return round(len(rtoks & ptoks) / len(rtoks), 3)


def _base_metrics(twin: Dict[str, Any], rf: float = 1.0) -> Dict[str, float]:
    sd = twin["skill_depth"]
    sub = twin["substantive_turns"]
    collab = twin["collaboration"]
    own = twin["ownership"]
    fluency = twin["communication_fluency"]
    rscale = 0.7 + 0.6 * rf            # 岗位匹配度调制(rf=0→0.7, rf=1→1.3)
    return {
        "throughput": _clip(0.35 + 0.06 * sub + 0.10 * sd),
        "quality": _clip((0.30 + 0.50 * sd + (0.10 if own == "high" else 0.0)) * rscale),
        "collaboration_quality": _clip(0.50 + (0.20 if collab == "collaborative" else 0.0)
                                       + 0.20 * (fluency - 0.5)),
        "decision_quality": _clip((0.30 + 0.50 * sd + 0.04 * sub) * rscale),
    }


def _jitter(cid: str, run: int, key: str) -> float:
    """确定性小扰动 [-0.05,0.05](按 hash,而非随机,保证可复现)。"""
    h = int(hashlib.md5(f"{cid}|{run}|{key}".encode("utf-8")).hexdigest(), 16)
    return ((h % 1000) / 1000.0 - 0.5) * 0.10


def _llm_sim_metrics(twin: Dict[str, Any], role: Dict[str, Any], task: Dict[str, Any],
                     settings: Any) -> Optional[Dict[str, float]]:
    """method=sim:让 LLM 基于分身画像模拟其在任务上的表现,返回 4 项指标(0~1)。失败→None。"""
    try:
        from ..llm import LLMClient, build_messages
        llm = LLMClient(settings)
        sys_p = "你是业务主管,基于候选人能力画像,审慎模拟其在给定真实任务上的表现并打分。只输出 JSON。"
        user_p = (f"候选人数字分身:技能深度={twin.get('skill_depth')} 协作={twin.get('collaboration')} "
                  f"责任心={twin.get('ownership')} 沟通流畅度={twin.get('communication_fluency')} "
                  f"实质回合数={twin.get('substantive_turns')}。\n"
                  f"岗位:{role.get('title','')};任务:{task.get('title','')} —— {task.get('description','')}。\n"
                  "估计其完成该任务的四项指标(均 0~1):throughput(产出量)、quality(质量)、"
                  "collaboration_quality(协作)、decision_quality(决策)。\n"
                  '只输出 JSON:{"throughput":0~1,"quality":0~1,"collaboration_quality":0~1,"decision_quality":0~1}')
        data = llm.complete_json(build_messages(sys_p, user_p),
                                 endpoint=settings.judge, task="sandbox_sim", default=None)
        if not isinstance(data, dict):
            return None
        m = {}
        for k in _METRIC_WEIGHTS:
            m[k] = _clip(float(data[k]))
        return m
    except Exception:  # noqa: BLE001 —— 任何失败回退确定性
        return None


def _real_metrics(twin: Dict[str, Any], role: Dict[str, Any], task: Dict[str, Any],
                  settings: Any) -> Optional[Dict[str, Any]]:
    """method=real:分身在真实业务任务上做决策,客观判分。失败/数据集缺失 → None(回退)。"""
    try:
        from ..llm import LLMClient
        from .real_task import run_real_sandbox
        return run_real_sandbox(twin, settings, LLMClient(settings))
    except Exception:  # noqa: BLE001 —— 真沙盒任何异常都不拖垮主流程
        return None


def _real_data_metrics(twin: Dict[str, Any], role: Dict[str, Any], task: Dict[str, Any],
                       settings: Any) -> Optional[Dict[str, Any]]:
    """method=real_data:分身写 Python(code_exec 真跑)在真实数据集上求解,数值对标答。失败 → None。"""
    try:
        from ..llm import LLMClient
        from .data_task import run_data_sandbox
        return run_data_sandbox(twin, settings, LLMClient(settings))
    except Exception:  # noqa: BLE001
        return None


def _gdpevo_metrics(twin: Dict[str, Any], settings: Any) -> Optional[Dict[str, Any]]:
    """method=gdpevo:分身在 GDPevo 真实企业任务上真写 Python 产出结构化答案,上游 rubric 加权判分。失败 → None。"""
    try:
        from ..llm import LLMClient
        from .gdpevo import run_gdpevo
        return run_gdpevo(twin, settings, LLMClient(settings))
    except Exception:  # noqa: BLE001
        return None


def run_sandbox(payload: Dict[str, Any], settings: Optional[Any] = None) -> Dict[str, Any]:
    cid = payload.get("candidate_id", "")
    profile = payload.get("profile", {}) or {}
    transcript = payload.get("transcript", {}) or {}
    task = payload.get("task", {}) or {}
    role = payload.get("role", {}) or {}
    interview_overall = payload.get("interview_overall")
    runs = 8
    if settings is not None:
        runs = getattr(settings, "sandbox_runs", 8)

    twin = build_twin(profile, transcript)
    rf = role_fit(role, twin)
    base = _base_metrics(twin, rf)

    # 确定性重采样稳健化:N 次叠加 hash 派生小扰动取均值(非真随机),降低单点敏感性
    overalls: List[float] = []
    metric_sums = {k: 0.0 for k in base}
    for r in range(max(1, runs)):
        run_metrics = {k: _clip(v + _jitter(cid, r, k)) for k, v in base.items()}
        for k, v in run_metrics.items():
            metric_sums[k] += v
        overalls.append(100.0 * sum(_METRIC_WEIGHTS[k] * run_metrics[k] for k in run_metrics))
    n = len(overalls)
    metrics = {k: round(metric_sums[k] / n, 3) for k in metric_sums}
    heur_metrics = dict(metrics)            # 确定性启发式指标(timeline/一致性对照恒定用它)
    overall = round(sum(overalls) / n, 2)
    overall_std = round((sum((o - overall) ** 2 for o in overalls) / n) ** 0.5, 3)

    # 打分方式选择:real(真沙盒)→ sim(LLM 模拟)→ mock(确定性启发式,默认/回退)
    method, sim_note, heuristic_overall = "mock", None, overall
    real_info: Optional[Dict[str, Any]] = None
    want = (getattr(settings, "sandbox_method", "") or "").strip().lower() if settings is not None else ""
    not_mock = settings is not None and not getattr(settings, "is_mock", True)
    if want in ("real", "real_data", "gdpevo") and not_mock:
        if want == "real_data":
            real_info = _real_data_metrics(twin, role, task, settings)
        elif want == "gdpevo":
            real_info = _gdpevo_metrics(twin, settings)
        else:
            real_info = _real_metrics(twin, role, task, settings)
        if real_info:
            overall = real_info["overall"]      # 客观 (加权)正确率*100
            metrics = dict(real_info["metrics"])
            method = want
            kind = {"real_data": "数据分析实操沙盒", "gdpevo": "企业业务实操沙盒"}.get(want, "实操沙盒")
            sim_note = (f"{kind}[{real_info['benchmark']}]:{real_info['n_correct']}/{real_info['n_cases']} 命中 "
                        f"→ overall={overall} vs 确定性启发式 {heuristic_overall}")
    if method == "mock" and ((want == "sim") or (want == "" and not_mock)):
        sim_m = _llm_sim_metrics(twin, role, task, settings)
        if sim_m:
            sim_overall = round(100.0 * sum(_METRIC_WEIGHTS[k] * sim_m[k] for k in sim_m), 2)
            sim_note = (f"LLM 模拟 overall={sim_overall} vs 确定性启发式 {heuristic_overall} "
                        f"(差 {round(abs(sim_overall - heuristic_overall), 2)})")
            metrics = {k: round(sim_m[k], 3) for k in sim_m}
            overall = sim_overall
            method = "sim"

    # 场景化叙事层:用确定性启发式 4 指标(与打分方式解耦)在岗位真实工单上逐个判处置,
    # 产出可读的"遇到问题→处置→结果"轨迹。真沙盒(real/real_data)保留客观 TSR,此处仅作可读外壳。
    _role_key = (getattr(settings, "scenario_role", "") or "") if settings is not None else ""
    scn = build_scenario(role, heur_metrics, _jitter, cid, role_key=_role_key)
    # 时间线优先用场景轨迹(更贴近真实工作);为空时回退到通用 4 步。
    timeline = scn["timeline"] or [
        {"step": 0, "action": "接收工单/任务并排期", "observation": f"识别 {max(1, twin['substantive_turns'])} 个要点"},
        {"step": 1, "action": "在部分信息下做决策", "observation": f"decision_quality~{heur_metrics['decision_quality']}"},
        {"step": 2, "action": "与 AI 同事协调口径", "observation": f"collaboration~{heur_metrics['collaboration_quality']}"},
        {"step": 3, "action": "交付并自检/复盘", "observation": f"quality~{heur_metrics['quality']} throughput~{heur_metrics['throughput']}"},
    ]
    evidence = [
        {"source": "transcript", "detail": f"{twin['n_turns']} 候选人轮次,{twin['substantive_turns']} 条有实质内容"},
        {"source": "twin", "detail": f"协作={twin['collaboration']} 责任心={twin['ownership']} 流畅度={twin['communication_fluency']}"},
        {"source": "role_fit", "detail": f"岗位匹配度={rf}(调制 quality/decision)"},
        {"source": "deterministic_resampling", "detail": f"{n} 次确定性重采样取均值(非真随机),overall 均值={overall} σ={overall_std}"},
        {"source": "scenario", "detail": f"{scn['scenario']}:注入 {scn['incidents']['total']} 个现实业务问题,"
                                         f"妥善/基本解决 {scn['incidents']['resolved']},需升级/返工 {scn['incidents']['escalated']};"
                                         f"工单通过率 {scn['incidents']['task_pass_rate']}"},
    ]
    consistency: Dict[str, Any] = {}
    if interview_overall is not None:
        try:
            io = float(interview_overall)
        except (TypeError, ValueError):
            io = float("nan")
        if math.isfinite(io):
            gap = round(abs(io - overall), 2)
            consistency = {"interview_overall": round(io, 2), "sandbox_overall": overall,
                           "gap": gap, "flag": gap > _GAP_FLAG}
        else:  # 面试分非有限值:不静默放行,标记复核
            consistency = {"interview_overall": None, "sandbox_overall": overall,
                           "gap": None, "flag": True, "note": "面试分非有限值,标记人工复核"}

    if method == "sim":                       # 结构化输出:区分独立启发式 vs LLM 模拟,便于前端/评测使用
        consistency["scoring_method"] = "llm_sim"
        consistency["heuristic_overall"] = heuristic_overall
        consistency["sim_overall"] = overall
        consistency["sim_vs_heuristic_gap"] = round(abs(overall - heuristic_overall), 2)
    elif method in ("real", "real_data", "gdpevo") and real_info:  # 真沙盒:客观 TSR,独立于面试分 → 一致性成为真交叉验证
        consistency["scoring_method"] = "real_task_success"
        consistency["heuristic_overall"] = heuristic_overall
        consistency["benchmark"] = real_info["benchmark"]
        consistency["task_success_rate"] = real_info["metrics"]["task_success_rate"]
        if "difficulty_weighted_tsr" in real_info["metrics"]:
            consistency["difficulty_weighted_tsr"] = real_info["metrics"]["difficulty_weighted_tsr"]
        _field_label = {"real_data": "决策字段", "gdpevo": "结构化答案"}.get(method, "决策")
        evidence.append({"source": "real_task",
                         "detail": f"benchmark={real_info['benchmark']} {_field_label}={real_info['output_field']} "
                                   f"命中 {real_info['n_correct']}/{real_info['n_cases']}"})
        for i, c in enumerate(real_info.get("per_case", [])[:8]):
            lv = f"[{c.get('level', 'easy')}·权重{c.get('weight', 1)}] " if c.get("level") else ""
            if method in ("real_data", "gdpevo"):    # 数据/企业任务家族:字段/结果/标准答案
                mark = "✓" if c["correct"] else "✗"
                evidence.append({"source": "real_case",
                                 "detail": f"#{i} {lv}{c['id']}: 结果={c['result']} 标答={c['gold']} {mark}"
                                           + (f"(错误:{c['error']})" if c.get("error") else "")})
            else:                                 # SOP 家族:决策/期望/工具数
                evidence.append({"source": "real_case",
                                 "detail": f"#{i} {lv}: 决策={c['decision']} 期望={c['expected']} "
                                           f"{'✓' if c['correct'] else '✗'}(工具{c['tool_calls']}次)"})
    if sim_note:
        evidence.append({"source": "real_note" if method in ("real", "real_data", "gdpevo") else "sim_note",
                         "detail": sim_note})
    if method == "gdpevo":
        _sb = (real_info or {}).get("scored_by", "upstream_rubric_evaluator")
        _dom = (real_info or {}).get("domain", "")
        notes = [f"method=gdpevo:分身在真实企业业务任务({_dom})上真写 Python(code_exec 隔离执行、"
                 "注入真实业务表)产出结构化 JSON 答案,由上游评测器按 rubric 加权判分"
                 f"(scored_by={_sb});overall 为加权 rubric 正确率,判分确定性、独立于面试分。"]
    elif method == "real_data":
        notes = ["method=real_data:分身对真实数据真写 Python(code_exec 隔离执行),"
                 "数值答案与已核验标准答案按容差比对得客观正确率;overall 为按题目难度加权的 TSR"
                 "(hard 题更值钱),判分确定性、独立于面试分。表现按分身竞争力水平模拟(诚实标注)。"]
    elif method == "real":
        notes = ["method=real:分身在真实业务任务上做决策,与标准答案逐条比对;"
                 "overall 为按难度加权的 Task Success Rate;判分独立于面试分。表现为按分身竞争力水平模拟(诚实标注)。"]
    elif method == "sim":
        notes = [f"method=sim:LLM 驱动模拟打分,确定性启发式({heuristic_overall})作一致性对照。"]
    else:
        notes = [f"确定性重采样稳健化(N={n},σ={overall_std};非真随机/大数定律);指标源自面试交互证据,"
                 f"为相对适配信号,非真实环境执行、非 LLM 模拟。"]
    # 真沙盒(real/real_data/gdpevo):把分身在沙盒内的**具体运行流程**(写的代码 + 隔离执行 + 判分)
    # 一并带出,供招聘方在详情里展开查看"分身到底在沙盒里做了什么"。
    run_flow = (real_info or {}).get("run", {}) if (method in ("real", "real_data", "gdpevo") and real_info) else {}
    return {
        "candidate_id": cid, "task_id": task.get("task_id", "task"),
        "metrics": metrics, "overall": overall, "runs": n,
        "timeline": timeline, "evidence": evidence,
        "consistency_with_interview": consistency, "method": method,
        "notes": notes,
        "scenario": scn["scenario"], "tasks": scn["tasks"], "incidents": scn["incidents"],
        "run": run_flow,
    }


def summarize_cohort_sandbox(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    gaps = [r.get("consistency_with_interview", {}).get("gap") for r in results]
    gaps = [g for g in gaps if g is not None]
    flags = [r.get("candidate_id") for r in results
             if r.get("consistency_with_interview", {}).get("flag")]
    return {"checked": bool(results), "n": len(results),
            "mean_gap": round(sum(gaps) / len(gaps), 2) if gaps else None,
            "flags": flags}
