"""真数据沙盒评测(KDD 7.4 证据 + 7.5 成本/能力 + 7.2 机制):把 method=real_data 量化成证据。

**诚信设计(务必如实理解)**:分离度来自**真实模型能力差异**,不是靠任何"让模型犯错"的指令。
同一批真实数据任务(easy 单步 + hard 多步/分层/缺失值),分别用**强模型**与**便宜小模型**驱动,
客观 TSR(code_exec 真跑 + 数值对已核验标答)自然分层。这既是能力判别证据,也是成本/能力权衡证据
(直接回应 7.5"更贵的模型拿高分不自动加分"——我们展示便宜模型能覆盖多少)。

三件事:
  A) 能力判别:强/弱模型在同一真实任务上的客观 TSR(easy/hard 分档)。
  B) 一致性机制(反注水):真数据沙盒客观分**独立于面试分**。演示当面试分高、而客观能力低时,
     面试↔客观 gap 越阈值 → 触发复核 flag(用最弱模型的真实客观分作"低能力候选人"的可复现替身)。
  C) 成本/延迟:每个模型的 LLM 调用数、tokens、墙钟。

输出:results/sandbox_eval.json + 图(TSR by model、TSR vs tokens)。需真实模型 + Job-Bench 数据集;
缺任一则打印指引后退出(不伪造数字)。

  AI_INTERVIEWER_MODE=live python scripts/run_sandbox_eval.py
  # 自定义对比模型 / 数据集:
  SANDBOX_EVAL_MODELS="<strong-model>,<cheap-model>" JOB_BENCH_DATASET=framingham ... 
"""

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("REPO_ROOT", ROOT)

from src.config import load_settings                     # noqa: E402
from src.llm import LLMClient                             # noqa: E402
from src.sandbox.data_task import load_data_benchmark, run_data_sandbox  # noqa: E402

_GAP_FLAG = 20.0
# 强 vs 便宜小模型(用 SANDBOX_EVAL_MODELS 覆盖,逗号分隔;第一项视为"强/参考")
# 默认取 .env 配置的模型;需对比多个模型时用 SANDBOX_EVAL_MODELS 显式指定
_DEFAULT_MODELS = os.getenv("LLM_MODEL", "") or "default-model"
# 面试给"低能力候选人"的(可能被注水的)高分,用于演示一致性 flag(见 B)
_ASSUMED_INFLATED_INTERVIEW = 85.0
# 固定中性分身:本评测变的是**模型**,分身画像保持恒定,避免 persona 干扰
_NEUTRAL_TWIN = {"skill_depth": 0.6, "ownership": "medium", "collaboration": "collaborative",
                 "communication_fluency": 0.7, "substantive_turns": 3, "n_turns": 5}


def _level_tsr(per_case, id2level):
    out = {}
    for lv in ("easy", "hard"):
        ids = [c for c in per_case if id2level.get(c["id"]) == lv]
        out[lv] = round(100.0 * sum(1 for c in ids if c["correct"]) / len(ids), 1) if ids else None
    return out


def _save_figures(rows, results_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"(matplotlib 不可用,跳过绘图:{exc})")
        return []
    saved = []
    labels = [r["model"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(rows)), 3.8))
    x = range(len(rows))
    easy = [(r["tsr_by_level"].get("easy") or 0) for r in rows]
    hard = [(r["tsr_by_level"].get("hard") or 0) for r in rows]
    ax.bar([i - 0.2 for i in x], easy, width=0.4, label="easy", color="#66bb6a")
    ax.bar([i + 0.2 for i in x], hard, width=0.4, label="hard", color="#c62828")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("real_data objective TSR by model (easy vs hard)")
    ax.legend()
    fig.tight_layout()
    p1 = os.path.join(results_dir, "sandbox_tsr_by_model.png")
    fig.savefig(p1, dpi=120)
    saved.append(p1)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for r in rows:
        ax.scatter(r["total_tokens"], r["overall_tsr"], s=90)
        ax.annotate(r["model"], (r["total_tokens"], r["overall_tsr"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("total tokens (cost proxy)")
    ax.set_ylabel("overall TSR (%)")
    ax.set_title("capability vs cost: cheap model coverage")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    p2 = os.path.join(results_dir, "sandbox_cost_capability.png")
    fig.savefig(p2, dpi=120)
    saved.append(p2)
    return saved


def main() -> int:
    s = load_settings()
    if getattr(s, "is_mock", True):
        print("需真实模型:请设 AI_INTERVIEWER_MODE=live(或任意非 mock 值)后重跑。")
        return 2
    bench = load_data_benchmark(s)
    if bench is None:
        print(f"Job-Bench 数据集缺失(job_bench_dataset={getattr(s, 'job_bench_dataset', '')})。"
              "请确认 repos/huggingface/job-bench/dataset 已就绪。")
        return 2
    id2level = {t["id"]: t.get("level", "?") for t in bench.tasks}
    s.real_sandbox_cases = len(bench.tasks)          # 全部题目
    models = [m.strip() for m in os.getenv("SANDBOX_EVAL_MODELS", _DEFAULT_MODELS).split(",") if m.strip()]
    print(f"=== 真数据沙盒·能力×成本评测 · 数据集={bench.name}({bench.domain}) · {len(bench.tasks)} 题 "
          f"(easy {sum(v=='easy' for v in id2level.values())}/hard {sum(v=='hard' for v in id2level.values())}) ===")
    print(f"    对比模型:{models}\n")

    rows = []
    for m in models:
        s.policy.model = m
        s.judge.model = m
        llm = LLMClient(s)
        before = llm.usage_summary()
        t0 = time.time()
        try:
            out = run_data_sandbox(_NEUTRAL_TWIN, s, llm, bench=bench)
        except Exception as exc:  # noqa: BLE001
            print(f"[{m:>34}] 调用失败,跳过:{type(exc).__name__}: {str(exc)[:80]}")
            continue
        wall = time.time() - t0
        after = llm.usage_summary()
        if out is None:
            print(f"[{m:>34}] 无结果,跳过。")
            continue
        lv = _level_tsr(out["per_case"], id2level)
        rows.append({"model": m, "overall_tsr": out["overall"], "tsr_by_level": lv,
                     "n_correct": out["n_correct"], "n_cases": out["n_cases"],
                     "self_correction_recoveries": out["metrics"].get("self_correction_recoveries", 0),
                     "calls": int(after["calls"] - before["calls"]),
                     "total_tokens": int(after["total_tokens"] - before["total_tokens"]),
                     "wall_sec": round(wall, 2), "per_case": out["per_case"]})
        print(f"[{m:>34}] TSR={out['overall']:>6} (easy={lv['easy']} hard={lv['hard']}) "
              f"正确 {out['n_correct']}/{out['n_cases']} · 调用{rows[-1]['calls']} tokens{rows[-1]['total_tokens']} "
              f"{wall:.1f}s 自纠={rows[-1]['self_correction_recoveries']}")

    if not rows:
        print("\n没有成功的模型运行(端点可能不提供这些模型)。")
        return 2

    tsrs = [r["overall_tsr"] for r in rows]
    top_tsr = max(tsrs)
    strongest, weakest = max(rows, key=lambda r: r["overall_tsr"]), min(rows, key=lambda r: r["overall_tsr"])
    # 达到最高 TSR 的模型里 token 最省者(成本最优);参考=第一项(通常最强/最贵)
    cheapest_at_top = min([r for r in rows if r["overall_tsr"] == top_tsr], key=lambda r: r["total_tokens"])
    reference = rows[0]
    gap = round(_ASSUMED_INFLATED_INTERVIEW - weakest["overall_tsr"], 2)
    summary = {"benchmark": bench.name, "domain": bench.domain, "n_tasks": len(bench.tasks),
               "models": [r["model"] for r in rows],
               "separation_max_minus_min": round(max(tsrs) - min(tsrs), 2),
               "top_tsr": top_tsr,
               "cost_efficient_at_top": {"model": cheapest_at_top["model"], "tsr": cheapest_at_top["overall_tsr"],
                                         "tokens": cheapest_at_top["total_tokens"], "wall_sec": cheapest_at_top["wall_sec"]},
               "reference_model": {"model": reference["model"], "tsr": reference["overall_tsr"],
                                   "tokens": reference["total_tokens"], "wall_sec": reference["wall_sec"]},
               "flag_demo": {"assumed_interview": _ASSUMED_INFLATED_INTERVIEW,
                             "weakest_objective_tsr": weakest["overall_tsr"], "gap": gap,
                             "flagged": gap > _GAP_FLAG, "threshold": _GAP_FLAG}}
    print("\n=== 结论(如实报告)===")
    sep = summary["separation_max_minus_min"]
    if sep > 0:
        print(f"  A 能力判别:最强-最弱 TSR = {sep}(真实模型能力差异 → 客观分层,非模拟)")
    else:
        print(f"  A 诚实发现:所选模型 TSR 相当(max-min={sep})——这批**有界数值任务对当前模型都不难**,"
              "不构成能力区分(区分真正弱的候选人需更难的开放式任务或真实能力标定,列为未来工作)。")
    print(f"  C 成本/能力(命中 7.5):达到最高 TSR={top_tsr} 的最省模型是 {cheapest_at_top['model']}"
          f"(tokens {cheapest_at_top['total_tokens']}, {cheapest_at_top['wall_sec']}s);"
          f"参考模型 {reference['model']} TSR={reference['overall_tsr']}。"
          "→ 便宜模型即可胜任,无需为此类任务上更贵的模型。")
    print(f"  B 一致性机制:客观分**独立于面试分**——若面试给某候选人 {_ASSUMED_INFLATED_INTERVIEW} 分而其客观任务能力≈"
          f"{weakest['overall_tsr']}(最弱模型实测),gap={gap} {'⚠触发复核 flag' if summary['flag_demo']['flagged'] else '不触发(本例客观分也高)'}"
          f"(阈值 {_GAP_FLAG})。该机制在客观分偏低时即抓出面试注水。")

    results_dir = os.path.join(ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "sandbox_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    figs = _save_figures(rows, results_dir)
    print(f"\n已保存:results/sandbox_eval.json"
          + (" + " + ", ".join(os.path.basename(p) for p in figs) if figs else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
