"""数据分析师：让(LLM)在沙盒里真跑 Python，再与确定性参考交叉核验 + 回退。

体现 framework §B 的关键设计：
- agent **真写 Python 真跑**(execute_python)；
- 结果与确定性参考实现(analytics.py)**逐项交叉核验**；
- 不一致就**回退参考值**；
- **决策关键数字永远展示参考实现结果**，``verified`` 仅表示工具独立计算是否一致 ——
  绝不展示 LLM 算错的数字。

mock 模式：用"确定性参考分析代码"代替 LLM 产出的代码(代表 LLM 本应写出的代码)，
依然真跑沙盒 + 交叉核验 —— 零网络也能完整演示该机制，且 verified=True。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Any, Dict, List, Optional

import pandas as pd

from ..config import Settings
from ..llm import LLMClient, build_messages
from ..schemas import CalibrationResult, CodeExecResult, CohortAnalytics, TraceEvent
from ..tools.code_exec import run_python
from . import analytics

# --------------------------------------------------------------------------- #
# 确定性参考分析代码(mock 用，亦作 deepseek 的"标准答案"对照)
# --------------------------------------------------------------------------- #
_CALIB_CODE = '''
import pandas as pd, numpy as np
df = pd.read_csv(DATA_PATH)
scores = df["interview_score"].astype(float)
hired = df["hired"].astype(int)
P = int((hired == 1).sum()); N = int((hired == 0).sum())
best_j, best_t = -2.0, float(scores.mean())
for t in sorted(scores.unique()):
    pred = scores >= t
    tp = int(((pred) & (hired == 1)).sum()); fp = int(((pred) & (hired == 0)).sum())
    tpr = tp / P if P else 0.0
    fpr = fp / N if N else 0.0
    j = tpr - fpr
    if j > best_j:
        best_j, best_t = j, float(t)
sub = df.dropna(subset=["onboarding_rating"])
if len(sub) >= 3 and sub["interview_score"].std() > 0 and sub["onboarding_rating"].std() > 0:
    corr = float(np.corrcoef(sub["interview_score"].astype(float), sub["onboarding_rating"].astype(float))[0, 1])
else:
    corr = None
RESULT = {"pass_threshold": round(best_t, 6), "mean": round(float(scores.mean()), 6),
          "std": round(float(scores.std(ddof=1)), 6),
          "validity_correlation": (round(corr, 6) if corr is not None else None),
          "n": int(len(df))}
'''

_COHORT_CODE = '''
import pandas as pd, numpy as np
df = pd.read_csv(DATA_PATH)
PASS = float(PASS_THRESHOLD)
totals = df["total"].astype(float).values
mean = float(totals.mean()) if len(totals) else 0.0
std = float(totals.std(ddof=1)) if len(totals) > 1 else 0.0
ids = df["candidate_id"].astype(str).tolist()
z = {cid: (float((t - mean) / std) if std > 0 else 0.0) for cid, t in zip(ids, totals)}
order = df.sort_values("total", ascending=False).reset_index(drop=True)
ranking = []
for i in range(len(order)):
    cid = str(order.loc[i, "candidate_id"])
    ranking.append({"candidate_id": cid, "total": round(float(order.loc[i, "total"]), 4),
                    "z": round(z[cid], 4), "rank": i + 1})
counts = {}; sel = {}
for g, subdf in df.groupby("group"):
    g = str(g)
    counts[g] = int(len(subdf))
    sel[g] = int((subdf["total"].astype(float) >= PASS).sum())
rates = {g: (sel[g] / counts[g] if counts[g] else 0.0) for g in counts}
mx = max(rates.values()) if rates else 0.0
if mx > 0:
    impact_ratio = round(min(rates.values()) / mx, 4)
    four_fifths_pass = bool(min(rates.values()) / mx >= 0.8)
else:
    impact_ratio = None
    four_fifths_pass = None
RESULT = {"ranking": ranking, "zscores": {k: round(v, 4) for k, v in z.items()},
          "impact_ratio": impact_ratio,
          "group_rates": {k: round(v, 4) for k, v in rates.items()},
          "four_fifths_pass": four_fifths_pass}
'''

_QUALITY_CODE = '''
import pandas as pd, numpy as np
df = pd.read_csv(DATA_PATH)
dims = list(DIMS)
n_raw = int(len(df))
unique = int(df["candidate_id"].nunique())
missing = {}
oor = 0
for d in dims:
    col = pd.to_numeric(df[d], errors="coerce")   # 非数值/空 → NaN(与参考口径一致)
    missing[d] = int(col.isna().sum())
    oor += int(((col < 0) | (col > 100)).sum())
RESULT = {"n_raw": n_raw, "unique": unique, "duplicates": n_raw - unique,
          "missing_total": int(sum(missing.values())), "out_of_range": oor}
'''

_MINE_CODE = '''
import pandas as pd, numpy as np
df = pd.read_csv(DATA_PATH)
m = int(DIM_N)
totals = df["total"].astype(float).values
drivers = []
for j in range(m):
    col = df["d%d" % j].astype(float).values
    if len(col) >= 2 and col.std() > 0 and totals.std() > 0:
        c = float(np.corrcoef(col, totals)[0, 1])
    else:
        c = 0.0
    drivers.append({"j": j, "corr": round(c, 4)})
q1 = float(np.percentile(totals, 25)); q3 = float(np.percentile(totals, 75)); iqr = q3 - q1
lo = q1 - 1.5 * iqr; hi = q3 + 1.5 * iqr
ids = df["candidate_id"].astype(str).tolist()
out = []
for i in range(len(ids)):
    crit = int(df["crit"].iloc[i]) if "crit" in df.columns else 0
    flag = bool(totals[i] < lo) or bool(totals[i] > hi) or crit > 0
    if "gap" in df.columns:
        try:
            g = float(df["gap"].iloc[i])
            if g == g and g > 20: flag = True   # g==g 排除 NaN
        except Exception:
            pass
    if flag: out.append(ids[i])
RESULT = {"drivers": drivers, "outlier_ids": out}
'''

_CALIB_SPEC = (
    "你是资深数据分析师。给定一个 CSV(路径在变量 DATA_PATH)，列含 "
    "interview_score(面试分)、onboarding_rating(入职评分，未录用者为空)、hired(0/1)。"
    "请用 pandas/numpy 写 Python 代码，计算并把结果赋给变量 RESULT(dict)：\n"
    "- pass_threshold：用 ROC/Youden's J(最大化 TPR-FPR) 选出区分 hired 的最优分割阈值；\n"
    "- mean、std(ddof=1)：interview_score 的均值与样本标准差；\n"
    "- validity_correlation：在有 onboarding_rating 的子集上，interview_score 与 "
    "onboarding_rating 的 Pearson 相关(样本<3 或方差为 0 则为 None)；\n"
    "- n：行数。\n"
    "只输出 Python 代码(可放在 ```python 围栏内)，不要解释。可用 DATA_PATH。"
)


def _isclose(a: Optional[float], b: Optional[float], rel: float, abs_: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)
    except (TypeError, ValueError):
        return False


class DataAnalyst:
    def __init__(self, settings: Settings, llm: Optional[LLMClient] = None):
        self.settings = settings
        self.llm = llm or LLMClient(settings)
        self.trace: List[TraceEvent] = []

    # ------------------------------------------------------------------ #
    def _gen_calib_code(self) -> str:
        """产出校准分析代码：mock 用参考模板；deepseek 让 LLM 写、失败回退模板。"""
        if self.settings.is_mock:
            return _CALIB_CODE
        try:
            raw = self.llm.complete(
                build_messages("你只输出可执行的 Python 代码。", _CALIB_SPEC),
                endpoint=self.settings.judge, task="calibrate_code",
            )
            from ..llm import extract_json  # 复用：先尝试剥代码围栏
            import re
            m = re.search(r"```(?:python)?\s*(.*?)```", raw, re.DOTALL)
            code = (m.group(1) if m else raw).strip()
            return code or _CALIB_CODE
        except Exception as exc:  # noqa: BLE001
            self.trace.append(TraceEvent(stage="calibrate", kind="note",
                                         summary=f"LLM 生成代码失败，回退参考模板：{exc}"))
            return _CALIB_CODE

    def calibrate_hiring(self, csv_path: str) -> CalibrationResult:
        # 历史数据缺失/空 → 返回中性校准,不让上层 500
        if not csv_path or not os.path.exists(csv_path):
            return CalibrationResult(pass_threshold=70.0, mean=70.0, std=0.0,
                                     validity_correlation=None, n=0,
                                     verified=False, source="reference")
        try:
            df = pd.read_csv(csv_path)
        except Exception:  # noqa: BLE001
            df = pd.DataFrame()
        if df.empty or "interview_score" not in df.columns or "hired" not in df.columns:
            return CalibrationResult(pass_threshold=70.0, mean=70.0, std=0.0,
                                     validity_correlation=None, n=int(len(df)),
                                     verified=False, source="reference")
        ref = analytics.calibrate_hiring_reference(df)  # 金标准

        code = self._gen_calib_code()
        exec_res: CodeExecResult = run_python(
            code, data_path=csv_path, timeout=self.settings.sandbox_timeout_sec
        )
        self.trace.append(TraceEvent(
            stage="calibrate", kind="tool_call",
            summary=f"沙盒执行 {'成功' if exec_res.ok else '失败'}",
            detail={"ok": exec_res.ok, "error": exec_res.error[:300], "stdout": exec_res.stdout[:300]},
        ))

        verified, discrepancy = self._verify_calib(ref, exec_res)
        self.trace.append(TraceEvent(
            stage="calibrate", kind="verify",
            summary=f"交叉核验 {'一致' if verified else '不一致→回退参考'}",
            detail={"verified": verified, "discrepancy": discrepancy, "reference": ref},
        ))

        return CalibrationResult(
            pass_threshold=ref["pass_threshold"],   # 决策数字永远用参考值
            mean=ref["mean"], std=ref["std"],
            validity_correlation=ref["validity_correlation"],
            n=ref["n"],
            verified=verified,
            source="tool" if verified else "reference",
            discrepancy=discrepancy,
            tool_exec=exec_res,
        )

    def _verify_calib(self, ref: Dict[str, Any], exec_res: CodeExecResult):
        rel, abs_ = self.settings.verify_rel_tol, self.settings.verify_abs_tol
        if not exec_res.ok or not isinstance(exec_res.result, dict):
            return False, {"_tool": None}
        tool = exec_res.result
        discrepancy: Dict[str, float] = {}
        ok = True
        for key in ("pass_threshold", "mean", "std", "validity_correlation"):
            a, b = ref.get(key), tool.get(key)
            if not _isclose(a, b, rel, abs_):
                ok = False
                try:
                    discrepancy[key] = abs(float(a) - float(b)) if (a is not None and b is not None) else None
                except (TypeError, ValueError):
                    discrepancy[key] = None
        return ok, discrepancy

    # ------------------------------------------------------------------ #
    def analyze_cohort(
        self, candidates: List[Dict[str, Any]], pass_threshold: float
    ) -> CohortAnalytics:
        """跨候选人分析：参考实现 + 沙盒交叉核验。"""
        ref = analytics.analyze_cohort_reference(candidates, pass_threshold)

        # 把候选人写成临时 CSV 供沙盒读取
        tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
        try:
            pd.DataFrame([
                {"candidate_id": c["candidate_id"], "total": float(c["total"]),
                 "group": c.get("group", "NA")}
                for c in candidates
            ]).to_csv(tmp.name, index=False)
            tmp.close()
            exec_res = run_python(
                _COHORT_CODE, data_path=tmp.name,
                timeout=self.settings.sandbox_timeout_sec,
                inject={"PASS_THRESHOLD": float(pass_threshold)},
            )
        finally:
            os.unlink(tmp.name)

        verified, discrepancy = self._verify_cohort(ref, exec_res)
        self.trace.append(TraceEvent(
            stage="cohort", kind="verify",
            summary=f"群体分析交叉核验 {'一致' if verified else '不一致→回退参考'}",
            detail={"verified": verified, "discrepancy": discrepancy},
        ))

        return CohortAnalytics(
            ranking=ref["ranking"],
            zscores=ref["zscores"],
            fairness=ref["fairness"],
            verified=verified,
            source="tool" if verified else "reference",
            discrepancy=discrepancy,
            tool_exec=exec_res,
        )

    def data_quality(self, raw: List[Dict[str, Any]]) -> Dict[str, Any]:
        """多源数据质量:重复/缺失/越界,沙盒 execute_python 真算 + 与金标准交叉核验。"""
        from . import ingest
        ref = ingest.quality_report_reference(raw)
        if not raw:
            return {**ref, "verified": False, "tool_exec": None, "discrepancy": {}}
        tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
        try:
            rows = []
            for r in raw:
                ts = r.get("test_scores", {}) or {}
                row = {"candidate_id": r.get("candidate_id")}
                for d in ingest.DIMS:
                    row[d] = ts.get(d)
                rows.append(row)
            pd.DataFrame(rows).to_csv(tmp.name, index=False)
            tmp.close()
            exec_res = run_python(_QUALITY_CODE, data_path=tmp.name,
                                  timeout=self.settings.sandbox_timeout_sec,
                                  inject={"DIMS": list(ingest.DIMS)})
        finally:
            os.unlink(tmp.name)
        verified, discrepancy = self._verify_quality(ref, exec_res)
        self.trace.append(TraceEvent(stage="data_quality", kind="verify",
                                     summary=f"数据质量交叉核验 {'一致' if verified else '不一致→回退参考'}",
                                     detail={"verified": verified, "discrepancy": discrepancy}))
        return {**ref, "verified": verified, "source": "tool" if verified else "reference",
                "discrepancy": discrepancy, "tool_exec": exec_res}

    def _verify_quality(self, ref: Dict[str, Any], exec_res: CodeExecResult):
        if not exec_res.ok or not isinstance(exec_res.result, dict):
            return False, {"_tool": None}
        tool = exec_res.result
        disc, ok = {}, True
        for key in ("n_raw", "duplicates", "missing_total", "out_of_range"):
            if int(ref.get(key, -1)) != int(tool.get(key, -2)):
                ok = False
                disc[key] = abs(int(ref.get(key, 0)) - int(tool.get(key, 0)))
        return ok, disc

    def mine_cohort(self, records: List[Dict[str, Any]], dim_names: List[str]) -> Dict[str, Any]:
        """群体数据挖掘:分群 + 驱动相关 + IQR 异常;相关/异常在沙盒真算并交叉核验。"""
        ref = analytics.mine_cohort_reference(records, dim_names)
        if not records or not dim_names:
            return {**ref, "verified": False, "tool_exec": None, "discrepancy": {}}

        tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
        try:
            rows = []
            for r in records:
                row = {"candidate_id": r["candidate_id"], "total": float(r["total"]),
                       "crit": int(r.get("crit", 0)), "gap": r.get("gap")}
                for j, d in enumerate(dim_names):
                    row["d%d" % j] = float(r.get("dims", {}).get(d, 0.0))
                rows.append(row)
            pd.DataFrame(rows).to_csv(tmp.name, index=False)
            tmp.close()
            exec_res = run_python(_MINE_CODE, data_path=tmp.name,
                                  timeout=self.settings.sandbox_timeout_sec,
                                  inject={"DIM_N": len(dim_names)})
        finally:
            os.unlink(tmp.name)

        verified, discrepancy = self._verify_mine(ref, dim_names, exec_res)
        self.trace.append(TraceEvent(
            stage="mine", kind="verify",
            summary=f"群体数据挖掘交叉核验 {'一致' if verified else '不一致→回退参考'}",
            detail={"verified": verified, "discrepancy": discrepancy}))
        return {**ref, "verified": verified, "source": "tool" if verified else "reference",
                "discrepancy": discrepancy, "tool_exec": exec_res}

    def _verify_mine(self, ref: Dict[str, Any], dim_names: List[str], exec_res: CodeExecResult):
        rel, abs_ = self.settings.verify_rel_tol, self.settings.verify_abs_tol
        if not exec_res.ok or not isinstance(exec_res.result, dict):
            return False, {"_tool": None}
        tool = exec_res.result
        discrepancy: Dict[str, float] = {}
        ok = True
        ref_corr = {d["dimension"]: d["corr"] for d in ref.get("drivers", [])}
        tool_corr = {dim_names[d["j"]]: d["corr"] for d in tool.get("drivers", []) if 0 <= d.get("j", -1) < len(dim_names)}
        for d in dim_names:
            if not _isclose(ref_corr.get(d), tool_corr.get(d), rel, abs_):
                ok = False
                discrepancy[f"corr_{d}"] = None
        if set(ref.get("anomalies", {}).get("outlier_ids", [])) != set(tool.get("outlier_ids", [])):
            ok = False
            discrepancy["outliers"] = 1.0
        return ok, discrepancy

    def _verify_cohort(self, ref: Dict[str, Any], exec_res: CodeExecResult):
        rel, abs_ = self.settings.verify_rel_tol, self.settings.verify_abs_tol
        if not exec_res.ok or not isinstance(exec_res.result, dict):
            return False, {"_tool": None}
        tool = exec_res.result
        discrepancy: Dict[str, float] = {}
        ok = True

        # 排序一致性:比较「总分降序序列」而非 id 顺序(对并列分的 tiebreak 不敏感,避免误判)
        ref_tot = [round(float(r["total"]), 4) for r in ref["ranking"]]
        tool_tot = [round(float(r.get("total", 0)), 4) for r in tool.get("ranking", [])]
        if ref_tot != tool_tot:
            ok = False
            discrepancy["ranking_order"] = 1.0

        # z-score 一致性(防御:工具可能返回非数值/缺失 → 记差异而非崩溃)
        for cid, zref in ref["zscores"].items():
            ztool = tool.get("zscores", {}).get(cid)
            if not _isclose(zref, ztool, rel, abs_):
                ok = False
                try:
                    discrepancy[f"z_{cid}"] = abs(float(zref) - float(ztool))
                except (TypeError, ValueError):
                    discrepancy[f"z_{cid}"] = None

        # 公平性 impact_ratio 一致性
        if not _isclose(ref["fairness"]["impact_ratio"], tool.get("impact_ratio"), rel, abs_):
            ok = False
            discrepancy["impact_ratio"] = None
        return ok, discrepancy
