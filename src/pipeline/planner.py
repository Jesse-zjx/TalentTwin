"""阶段3a:面试出题规划 —— 由双画像生成探测计划(题量/时长/覆盖维度)。

KDD 7.3 自主规划:为每个能力维度生成探测意图(声明要诱导的推理,而非答案),并:
- 学习与成长维度 → **learn-then-apply 场景题**(先给一个新概念,再让候选人应用,测学习敏捷);
- 额外加一道 **复杂场景题**,一题同时覆盖技术能力 + 问题解决能力;
- 沟通协作维度 → 协作场景(配合 AI 同事)。
规划总时长落在 20~40 分钟。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..config import Settings
from ..llm import LLMClient, build_messages
from ..schemas import CandidateProfile, CompetencyModel, InterviewPlan, Probe, RoleSpec

# 记忆先验:某维度历史均值(0~1)低于此值 → 视为"历史普遍薄弱",本场重点考察(提升优先级)
_WEAK_DIM_THRESHOLD = 0.6

# learn-then-apply 用的"新概念"(按岗位挑选,先教再让应用)
_CONCEPTS = [
    (["数据", "data", "etl"], "幂等性(idempotency):同一数据处理操作执行多次,结果与执行一次一致,可安全重试。"),
    (["算法", "ml", "模型"], "数据漂移(data drift):线上数据分布随时间偏离训练分布,导致模型效果衰减。"),
]


def _concept_for(role: RoleSpec) -> str:
    blob = (role.title + " " + role.summary).lower()
    for kws, c in _CONCEPTS:
        if any(k in blob for k in kws):
            return c
    return _CONCEPTS[0][1]


def build_plan(competency: CompetencyModel, role: RoleSpec, profile: CandidateProfile,
               settings: Settings, llm: Optional[LLMClient] = None,
               prior: Optional[Dict[str, Any]] = None) -> InterviewPlan:
    if not competency.dimensions:        # 防御:空量规不应触发除零
        return InterviewPlan(probes=[], total_minutes=0.0, coverage_dimensions=[])
    target = set(role.target_dimensions or competency.dimension_names())
    gap_dims = set(profile.gaps or [])
    dim_names = competency.dimension_names()
    # 跨会话记忆:样本足够(n>=3)时,历史均值偏低的维度 → 本场重点考察(提升优先级)
    weak_dims: set = set()
    if prior and prior.get("n", 0) >= 3:
        weak_dims = {d for d, m in (prior.get("dim_means") or {}).items()
                     if m < _WEAK_DIM_THRESHOLD}
    probes = []
    behavioral = []   # 行为题(维度, Probe):稍后合并成一次 LLM 调用批量润色意图
    total = 0.0

    # 复杂场景题:一题覆盖 技术能力 + 问题解决能力(若两者都在量规中)
    tech = next((d for d in dim_names if "技术" in d), None)
    solve = next((d for d in dim_names if "问题" in d), None)
    if tech and solve:
        probes.append(Probe(
            dimension=tech, also_covers=[solve], kind="complex_scenario", priority=3,
            minutes=8.0,
            intent="给一个端到端复杂场景(脏数据+口径变更+时限),同时考察技术实现与问题拆解/权衡。",
            scenario_hook=f"场景:{role.title} 上线前夜,上游字段口径突然变更且数据有大量缺失,只剩 2 小时。"))
        total += 8.0

    for d in competency.dimensions:
        weight = d.weight or (1.0 / len(competency.dimensions))
        minutes = round(4.0 + 8.0 * weight, 1)
        priority = (1 + (1 if d.name in target else 0) + (1 if d.name in gap_dims else 0)
                    + (1 if d.name in weak_dims else 0))  # 记忆先验:历史薄弱维度加权重点考察
        kind = "behavioral"
        concept = ""
        intent = (f"诱导候选人就「{d.name}」给出基于亲身经历的具体推理"
                  f"(覆盖:{', '.join(d.sub_indicators[:2])}…),避免泛泛而谈。")
        hook = f"结合 {role.title} 的真实业务场景。"
        if "学习" in d.name:
            kind = "learn_apply"
            concept = _concept_for(role)
            intent = "先给候选人一个其大概率没用过的新概念,再让其结合自己的工作把该概念应用起来,考察学习速度与知识迁移。"
        elif "沟通" in d.name or "协作" in d.name:
            kind = "collaboration"
        p = Probe(dimension=d.name, intent=intent, scenario_hook=hook,
                  priority=priority, minutes=minutes, kind=kind, concept=concept)
        probes.append(p)
        if kind == "behavioral":
            behavioral.append((d, p))
        total += minutes

    # 出题意图润色:把所有行为维度合并成**一次** LLM 调用(N→1),大幅降低开场首题时延。
    # 意图仅作内部脚手架(真正的问题由面试官在提问时即时生成),失败则用启发式意图兜底。
    if behavioral and not settings.is_mock and llm is not None:
        try:
            spec = "\n".join(f"- {d.name}:{d.description}" for d, _ in behavioral)
            # 成本分层(7.5):出题意图属探索性简单任务 → 走便宜的 policy 端点(judge 只留给打分/核验)
            data = llm.complete_json(build_messages(
                "你为面试按维度各设计一道场景探测题的意图(不是答案)。只输出 JSON。",
                f"岗位:{role.title}。为下列每个维度给出考察意图与场景引子:\n{spec}\n"
                "输出 {\"dims\":[{\"dimension\":\"\",\"intent\":\"\",\"scenario_hook\":\"\"}]}"),
                endpoint=settings.policy, task="plan", max_tokens=1200)
            by = {str(x.get("dimension", "")).strip(): x for x in (data.get("dims") or [])}
            for d, p in behavioral:
                x = by.get(d.name)
                if x:
                    p.intent = str(x.get("intent") or p.intent) or p.intent
                    p.scenario_hook = str(x.get("scenario_hook") or p.scenario_hook) or p.scenario_hook
        except Exception:  # noqa: BLE001
            pass

    probes.sort(key=lambda p: -p.priority)
    coverage = []
    for p in probes:
        coverage.append(p.dimension)
        coverage += p.also_covers
    return InterviewPlan(probes=probes, total_minutes=round(total, 1),
                         coverage_dimensions=sorted(set(coverage)),
                         emphasis=sorted(d for d in weak_dims if d in dim_names))
