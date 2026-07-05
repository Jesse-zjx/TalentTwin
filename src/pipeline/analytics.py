"""确定性参考实现：面试前阈值校准 + 跨候选人群体分析。

这是交叉核验的"金标准"。data_analyst 让(LLM)在沙盒里真跑 Python，再把工具结果
与本模块的纯 Python 结果逐项比对；**决策关键数字永远展示本模块的参考值**，
``verified`` 仅表示工具独立计算是否一致(framework §B 关键设计)。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def calibrate_hiring_reference(df: pd.DataFrame) -> Dict[str, Any]:
    """从历史录用表算数据驱动阈值 + 均值方差 + 评分效度。

    - pass_threshold：用 ROC/Youden's J 选最优分割(预测 hired 与否的最大 TPR-FPR)，
      替代写死的分数线；
    - mean/std：面试分分布(ddof=1)；
    - validity_correlation：面试分 ↔ 入职评分 的 Pearson 相关(仅在有入职评分的子集上)。
    """
    scores = df["interview_score"].astype(float)
    hired = df["hired"].astype(int)
    P = int((hired == 1).sum())
    N = int((hired == 0).sum())

    if P == 0 or N == 0:
        # 历史只有单一类别(全 hired 或全未 hired)，ROC 无法区分 →
        # 回退到分布中位数作为中性阈值，并以 NaN 标注效度未定义。
        best_t = float(scores.median())
        best_j = float("nan")
    else:
        best_j, best_t = -2.0, float(scores.mean())
        for t in sorted(scores.unique()):
            pred = scores >= t
            tp = int(((pred) & (hired == 1)).sum())
            fp = int(((pred) & (hired == 0)).sum())
            tpr = tp / P
            fpr = fp / N
            j = tpr - fpr
            if j > best_j:
                best_j, best_t = j, float(t)

    mean = float(scores.mean())
    std = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0

    sub = df.dropna(subset=["onboarding_rating"]) if "onboarding_rating" in df.columns else df.iloc[0:0]
    if len(sub) >= 3 and sub["interview_score"].std() > 0 and sub["onboarding_rating"].std() > 0:
        corr = float(np.corrcoef(sub["interview_score"].astype(float),
                                 sub["onboarding_rating"].astype(float))[0, 1])
    else:
        corr = float("nan")

    return {
        "pass_threshold": round(best_t, 6),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "validity_correlation": (round(corr, 6) if not math.isnan(corr) else None),
        "n": int(len(df)),
        "youden_j": (round(float(best_j), 6) if not math.isnan(best_j) else None),
    }


def analyze_cohort_reference(
    candidates: List[Dict[str, Any]],
    pass_threshold: float,
) -> Dict[str, Any]:
    """跨候选人：排序 + z-score 校准(抗评分漂移) + 四五规则公平性。

    candidates: [{candidate_id, total, group}, ...]，total 为可比的总分(0~100)。
    """
    ids = [str(c["candidate_id"]) for c in candidates]
    totals = np.array([float(c["total"]) for c in candidates], dtype=float)
    mean = float(totals.mean()) if len(totals) else 0.0
    std = float(totals.std(ddof=1)) if len(totals) > 1 else 0.0

    z = {cid: (float((t - mean) / std) if std > 0 else 0.0) for cid, t in zip(ids, totals)}

    order = sorted(candidates, key=lambda c: float(c["total"]), reverse=True)
    ranking = [
        {
            "candidate_id": str(c["candidate_id"]),
            "total": round(float(c["total"]), 4),
            "z": round(z[str(c["candidate_id"])], 4),
            "rank": i + 1,
        }
        for i, c in enumerate(order)
    ]

    # 四五规则：各组录用率(total>=阈值)之比是否 >= 0.8
    counts: Dict[str, int] = {}
    selected: Dict[str, int] = {}
    for c in candidates:
        g = str(c.get("group", "NA"))
        counts[g] = counts.get(g, 0) + 1
        if float(c["total"]) >= pass_threshold:
            selected[g] = selected.get(g, 0) + 1
    rates = {g: (selected.get(g, 0) / counts[g] if counts[g] else 0.0) for g in counts}
    mx = max(rates.values()) if rates else 0.0

    fairness = {
        "pass_threshold": round(float(pass_threshold), 4),
        "group_counts": counts,
        "group_rates": {g: round(r, 4) for g, r in rates.items()},
    }
    if mx > 0:
        impact = min(rates.values()) / mx
        fairness["impact_ratio"] = round(impact, 4)
        fairness["four_fifths_pass"] = bool(impact >= 0.8)
    else:
        # 无候选人达到通过线 → 没有"录用"可审计，四五规则不适用(而非"通过")
        fairness["impact_ratio"] = None
        fairness["four_fifths_pass"] = None
        fairness["note"] = "无候选人达到通过线，四五规则不适用"

    return {
        "ranking": ranking,
        "zscores": {k: round(v, 4) for k, v in z.items()},
        "fairness": fairness,
        "mean": round(mean, 4),
        "std": round(std, 4),
    }


# =========================================================================== #
# 群体数据挖掘(金标准):无监督分群 + 驱动因素相关分析 + IQR 异常检测
# 全部纯 numpy、确定性(固定初始化、无随机种子依赖),mock 可复现。
# =========================================================================== #
def _silhouette(Z: "np.ndarray", labels: "np.ndarray", k: int) -> float:
    n = len(labels)
    if k <= 1 or n <= k:
        return 0.0
    sv = []
    for i in range(n):
        same = [j for j in range(n) if labels[j] == labels[i] and j != i]
        a = float(np.mean([np.linalg.norm(Z[i] - Z[j]) for j in same])) if same else 0.0
        b = float("inf")
        for c in range(k):
            if c == labels[i]:
                continue
            other = [j for j in range(n) if labels[j] == c]
            if other:
                b = min(b, float(np.mean([np.linalg.norm(Z[i] - Z[j]) for j in other])))
        if b == float("inf"):
            continue
        denom = max(a, b)
        sv.append((b - a) / denom if denom > 0 else 0.0)
    return float(np.mean(sv)) if sv else 0.0


def _kmeans_segment(X: "np.ndarray", ids: List[str], dim_names: List[str],
                    totals: "np.ndarray") -> Dict[str, Any]:
    """确定性 KMeans(Lloyd,按总分秩位选初始中心,无随机)→ 候选人分群画像。"""
    n, d = X.shape
    uniq = len({tuple(np.round(row, 3)) for row in X})   # 唯一点数:避免 k 超过可分簇数→空簇
    k = max(1, min(3, n, uniq))
    if k <= 1:
        return {"k": 1, "labels": {ids[i]: 0 for i in range(n)}, "names": {0: "单一群"},
                "sizes": {0: n}, "coords": {ids[i]: [0.0, 0.0] for i in range(n)}, "silhouette": 0.0}
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (X - mu) / sd
    order = np.argsort(-totals)
    init = [int(order[int(round(t * (n - 1) / (k - 1)))]) for t in range(k)] if k > 1 else [int(order[0])]
    C = Z[init].copy()
    labels = np.zeros(n, dtype=int)
    for it in range(25):
        d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(2)
        newl = d2.argmin(1)
        if it > 0 and bool((newl == labels).all()):
            labels = newl
            break
        labels = newl
        for c in range(k):
            m = labels == c
            if m.any():
                C[c] = Z[m].mean(0)
    names, sizes, coords = {}, {}, {}
    for c in range(k):
        m = labels == c
        sizes[int(c)] = int(m.sum())
        if m.any():
            top = dim_names[int(np.argmax(X[m].mean(0)))]
            names[int(c)] = f"{top}突出 · 均分{round(float(totals[m].mean()), 1)}"
        else:
            names[int(c)] = "(空簇)"
    for i, cid in enumerate(ids):
        coords[cid] = [round(float(Z[i, 0]), 3), round(float(Z[i, 1]) if d > 1 else 0.0, 3)]
    return {"k": int(k), "labels": {ids[i]: int(labels[i]) for i in range(n)},
            "names": names, "sizes": sizes, "coords": coords,
            "silhouette": round(_silhouette(Z, labels, k), 4)}


def mine_cohort_reference(records: List[Dict[str, Any]], dim_names: List[str]) -> Dict[str, Any]:
    """群体数据挖掘金标准:分群 + 维度→总分驱动相关 + IQR 异常离群。

    records: [{candidate_id, total, group, dims:{dim:score0_1}, crit:int, gap:float|None}]
    """
    n = len(records)
    if n == 0 or not dim_names:
        return {"n": n, "dims": dim_names, "drivers": [], "clusters": {}, "anomalies": {}}
    ids = [str(r["candidate_id"]) for r in records]
    X = np.array([[float(r.get("dims", {}).get(d, 0.0)) for d in dim_names] for r in records], dtype=float)
    totals = np.array([float(r["total"]) for r in records], dtype=float)

    drivers = []
    for j, d in enumerate(dim_names):
        col = X[:, j]
        c = (float(np.corrcoef(col, totals)[0, 1]) if n >= 2 and col.std() > 0 and totals.std() > 0 else 0.0)
        drivers.append({"dimension": d, "corr": round(c, 4)})
    drivers.sort(key=lambda x: -abs(x["corr"]))

    clusters = _kmeans_segment(X, ids, dim_names, totals)

    q1, q3 = float(np.percentile(totals, 25)), float(np.percentile(totals, 75))
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = []
    for i, cid in enumerate(ids):
        reasons = []
        if totals[i] < lo:
            reasons.append("总分显著偏低(IQR 下界外)")
        if totals[i] > hi:
            reasons.append("总分显著偏高(IQR 上界外)")
        if int(records[i].get("crit", 0)) > 0:
            reasons.append(f"{int(records[i]['crit'])} 项关键核验发现")
        g = records[i].get("gap")
        if g is not None and float(g) > 20:
            reasons.append(f"面试↔沙盒差距大(gap={round(float(g), 1)})")
        if reasons:
            outliers.append({"candidate_id": cid, "reasons": reasons})
    anomalies = {"q1": round(q1, 3), "q3": round(q3, 3), "iqr": round(iqr, 3),
                 "lower": round(lo, 3), "upper": round(hi, 3),
                 "outlier_ids": [o["candidate_id"] for o in outliers], "outliers": outliers}
    return {"n": n, "dims": dim_names, "drivers": drivers, "clusters": clusters, "anomalies": anomalies}
