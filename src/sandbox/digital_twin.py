"""数字分身构建:把(融合后)画像 + 面试交互证据蒸馏成可驱动模拟的"分身画像"。

分身不是简历复述,而是从**交互数据**还原的行为倾向(协作/责任心/学习/技术深度信号),
作为沙盒模拟的输入。信号均可追溯到证据(简历/转写),避免主观臆测。
"""

from __future__ import annotations

from typing import Any, Dict


def _trait(profile: Dict[str, Any], tid: str) -> str:
    for t in profile.get("traits", []) or []:
        if t.get("trait_id") == tid:
            return t.get("value", "")
    return ""


def build_twin(profile: Dict[str, Any], transcript: Dict[str, Any]) -> Dict[str, Any]:
    cand_turns = [t.get("text", "") for t in transcript.get("turns", [])
                  if t.get("role") == "candidate" or t.get("speaker") == "candidate"]
    n = len(cand_turns)
    avg_len = (sum(len(c) for c in cand_turns) / n) if n else 0.0
    substantive = sum(1 for c in cand_turns if len(c) >= 60)
    # 平均流畅度(伪多模态信号)
    fl = [t.get("voice", {}).get("fluency") for t in transcript.get("turns", [])
          if (t.get("speaker") == "candidate") and t.get("voice")]
    fluency = (sum(x for x in fl if x is not None) / len(fl)) if fl else 1.0

    return {
        "candidate_id": profile.get("candidate_id", ""),
        "skill_depth": round(min(1.0, 0.3 + 0.0015 * avg_len + 0.06 * substantive), 3),
        "collaboration": _trait(profile, "collaboration") or "unknown",
        "ownership": _trait(profile, "ownership") or "unknown",
        "learning_agility": _trait(profile, "learning_agility") or "unknown",
        "communication_fluency": round(fluency, 3),
        "n_turns": n,
        "substantive_turns": substantive,
        "skills": profile.get("skills", []),
    }
