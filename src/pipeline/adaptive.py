"""阶段3c:自适应控制器 —— 每轮拿到候选人回答后实时决策下一步。

KDD 7.3 动态调整:检测参与度/是否跑题 → 低参与停留+脚手架;跑题拉回;正常推进到
下一未覆盖维度;全覆盖收尾。确定性启发式(可复现),deepseek 下可选 LLM 增强。
原则(来自 IntElicit):奖励候选人自己的推理,不代答、不带节奏。
"""

from __future__ import annotations

import re
from typing import Dict, List

from ..schemas import DialogueTurn, InterviewPlan
from ..tools.retrieval import tokenize

_FILLERS = ["嗯", "啊", "呃", "不知道", "不太清楚", "没做过", "说不好"]

# 具体性信号:量化(数字)+ 实证/推理行为词。回答"在题上、长度够"但缺这些 → 空泛,值得一次澄清追问。
_SPECIFIC_MARKERS = ["因为", "所以", "通过", "例如", "比如", "具体", "结果", "指标", "数据",
                     "根因", "方案", "权衡", "对齐", "校验", "设计", "优化", "定位", "上线",
                     "because", "so that", "for example", "result", "metric", "root cause"]


def detect_engagement(turn: DialogueTurn) -> str:
    t = turn.text
    if len(t) < 18 or any(f in t for f in _FILLERS):
        return "low"
    if len(t) >= 90:
        return "high"
    return "normal"


# 判定"充分作答"的字数阈值:回答足够长即视为在认真参与,不判跑题(避免误拉回好答)
_SUBSTANTIVE_CHARS = 30


def is_off_topic(turn: DialogueTurn, probe_text: str) -> bool:
    """仅当回答**又短又与问题几乎无交集**时才判跑题。

    诚信/体验权衡:详实回答(字数≥阈值)哪怕用词与问题不同,也视为在参与——
    只惩罚"我周末打篮球"这类又短又无关的真跑题,绝不因用词不同而反复拉回好答
    (见真机复现:强答被反复"重述")。判定同时用富参考(维度+意图+场景)提高覆盖。
    """
    a = set(tokenize(turn.text)); b = set(tokenize(probe_text))
    if not a or not b:
        return False
    if len(turn.text.strip()) >= _SUBSTANTIVE_CHARS:   # 充分作答 → 不判跑题
        return False
    return len(a & b) / max(1, len(b)) < 0.08


def needs_clarification(turn: DialogueTurn, probe_text: str) -> bool:
    """回答在题、长度足够(非低参与、非跑题),但**空泛、缺量化/具体细节** → 值得一次澄清追问。

    与 scaffold(低参与、答得太短)、redirect(跑题)区分:这里候选人在认真答但"讲不到点上"
    (无数字、少实证词)。命中即生成"请补充具体指标/例子"的澄清题(预算受调用方控制,避免死循环)。
    """
    t = (turn.text or "").strip()
    if len(t) < _SUBSTANTIVE_CHARS:      # 太短 → 交给 scaffold
        return False
    if len(t) >= 220:                    # 已足够详尽 → 不打断
        return False
    has_number = bool(re.search(r"\d", t))
    hits = sum(1 for m in _SPECIFIC_MARKERS if m in t)
    return (not has_number) and hits < 2


def decide_next(last_candidate: DialogueTurn, current_dim: str, probe_text: str,
                covered: List[str], plan: InterviewPlan) -> Dict[str, str]:
    """返回 {move, probe_dimension}。move ∈ advance|stay|scaffold|redirect|clarify|wrap_up。"""
    eng = detect_engagement(last_candidate)
    remaining = [p.dimension for p in plan.probes if p.dimension not in covered]
    if is_off_topic(last_candidate, probe_text):
        return {"move": "redirect", "probe_dimension": current_dim}
    if eng == "low":
        return {"move": "scaffold", "probe_dimension": current_dim}
    if needs_clarification(last_candidate, probe_text):
        return {"move": "clarify", "probe_dimension": current_dim}
    if not remaining:
        return {"move": "wrap_up", "probe_dimension": current_dim}
    return {"move": "advance", "probe_dimension": remaining[0]}
