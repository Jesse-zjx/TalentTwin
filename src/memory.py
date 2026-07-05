"""Agent 记忆:跨候选人情景记忆(cross-candidate learning)。

KDD 7.2 记忆机制:把每位候选人的评估结果沉淀,为后续候选人提供同岗位先验
(均值/通过率/评分漂移参考),支持跨会话学习。轻量(可持久化为 JSON)。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional


class AgentMemory:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.episodes: List[Dict[str, Any]] = []
        self.corrections: List[Dict[str, Any]] = []  # 人工纠正反馈(跨会话学习信号)
        if path and os.path.exists(path):
            try:
                data = json.load(open(path, encoding="utf-8"))
                if isinstance(data, dict):                 # 新格式:{episodes, corrections}
                    self.episodes = data.get("episodes", [])
                    self.corrections = data.get("corrections", [])
                elif isinstance(data, list):               # 兼容旧格式:裸 episodes 列表
                    self.episodes = data
            except Exception:  # noqa: BLE001
                self.episodes = []

    def _save(self) -> None:
        if not self.path:
            return
        try:
            json.dump({"episodes": self.episodes, "corrections": self.corrections},
                      open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        except Exception:  # noqa: BLE001
            pass

    def record(self, role: str, candidate_id: str, total: float,
               recommendation: str, n_findings: int,
               dimension_scores: Optional[Dict[str, float]] = None) -> None:
        self.episodes.append({"role": role, "candidate_id": candidate_id,
                              "total": round(total, 2), "recommendation": recommendation,
                              "n_findings": n_findings,
                              "dims": {k: round(float(v), 3) for k, v in (dimension_scores or {}).items()}})
        self._save()

    def record_correction(self, role: str, candidate_id: str, dimension: str,
                          old: float, new: float, actor: str) -> None:
        """记录人工纠正(HR/部门覆写维度分)→ 跨会话学习信号(可用于识别系统性偏差)。"""
        self.corrections.append({"role": role, "candidate_id": candidate_id, "dimension": dimension,
                                 "old": round(float(old), 2), "new": round(float(new), 2),
                                 "delta": round(float(new) - float(old), 2), "actor": actor})
        self._save()

    def recall(self, role: str) -> Dict[str, Any]:
        """同岗位历史先验:样本量/均分/标准差/通过率 + 各维度归一化均值(供规划/报告参考)。"""
        same = [e for e in self.episodes if e.get("role") == role]
        if not same:
            return {"n": 0}
        totals = [e["total"] for e in same]
        n = len(same)
        mean = sum(totals) / n
        var = sum((t - mean) ** 2 for t in totals) / n if n > 1 else 0.0
        adv = sum(1 for e in same if e.get("recommendation") == "advance")
        # 各维度历史均值(0~1 归一化):用于识别"历史区分度低/普遍薄弱"的维度
        dim_sum: Dict[str, float] = {}
        dim_cnt: Dict[str, int] = {}
        for e in same:
            for k, v in (e.get("dims") or {}).items():
                dim_sum[k] = dim_sum.get(k, 0.0) + float(v)
                dim_cnt[k] = dim_cnt.get(k, 0) + 1
        dim_means = {k: round(dim_sum[k] / dim_cnt[k], 3) for k in dim_sum}
        corr = [c for c in self.corrections if c.get("role") == role]
        out = {"n": n, "mean_total": round(mean, 2), "std_total": round(var ** 0.5, 2),
               "advance_rate": round(adv / n, 3), "dim_means": dim_means}
        if corr:
            # 人工纠正的维度平均偏差(正=人工普遍上调)→ 提示系统在该维度可能系统性偏严/偏松
            bias: Dict[str, List[float]] = {}
            for c in corr:
                bias.setdefault(c["dimension"], []).append(c["delta"])
            out["n_corrections"] = len(corr)
            out["correction_bias"] = {k: round(sum(v) / len(v), 2) for k, v in bias.items()}
        return out
