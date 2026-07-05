"""成本 / 延迟实测(KDD 7.5:小模型省成本是卖点,需有实测数据支撑)。

跑一遍四阶段评估,统计:LLM 调用次数、累计/平均延迟、token 用量(真实模式),
以及端到端墙钟时间。mock 模式无网络(0 LLM 调用),deepseek 模式量真实成本。

  python scripts/run_cost.py                       # mock(默认,零网络)
  $env:AI_INTERVIEWER_MODE="deepseek"; python scripts/run_cost.py   # 真实模型计量
"""

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("REPO_ROOT", ROOT)

from src.config import load_settings          # noqa: E402
from src.orchestrator import CandidateInput, TalentDataAgent  # noqa: E402


def _resume(cid: str) -> str:
    p = os.path.join(ROOT, "data", "candidates", f"{cid}_resume.md")
    return open(p, encoding="utf-8").read() if os.path.exists(p) else "我有 3 年 Python/SQL 数据分析经验。"


def main() -> int:
    s = load_settings()
    jd = open(os.path.join(ROOT, "data", "jds", "data_engineer.md"), encoding="utf-8").read()
    csv = os.path.join(ROOT, "data", "cohort_history.csv")
    agent = TalentDataAgent(s)

    cands = [CandidateInput("c01", "李明", _resume("c01"), persona="strong", group="A"),
             CandidateInput("c03", "张伟", _resume("c03"), persona="weak", group="A")]

    print(f"=== 成本/延迟实测 · mode={s.mode} · policy={s.policy.model} judge={s.judge.model} ===\n")
    rows = []
    for c in cands:
        t0 = time.time()
        r = agent.assess(objective="招聘数据工程师", jd_text=jd, candidate=c, cohort_csv=csv)
        wall = time.time() - t0
        rows.append((c.candidate_id, wall, r.report.total_score if r.report else None))
        print(f"[{c.candidate_id}] 墙钟 {wall:.2f}s · 总分 {r.report.total_score if r.report else '—'}")

    u = agent.llm.usage_summary()
    print("\n=== LLM 用量(累计) ===")
    print(f"  调用次数 calls      : {int(u['calls'])}")
    print(f"  失败次数 errors     : {int(u['errors'])}")
    print(f"  累计延迟 latency    : {u['latency_sec']:.2f}s")
    print(f"  平均延迟 avg_latency: {u['avg_latency_sec']:.3f}s/call")
    print(f"  prompt tokens       : {int(u['prompt_tokens'])}")
    print(f"  completion tokens   : {int(u['completion_tokens'])}")
    print(f"  total tokens        : {int(u['total_tokens'])}")
    avg_wall = sum(w for _, w, _ in rows) / len(rows)
    print(f"\n  端到端平均墙钟      : {avg_wall:.2f}s / 候选人")

    # 真沙盒/真数据沙盒成本单列:分身在真实任务/数据集上做决策/写代码,LLM 调用量与延迟单独计量
    want = (getattr(s, "sandbox_method", "") or "").strip().lower()
    if not s.is_mock and want in ("real", "real_data"):
        try:
            twin = {"skill_depth": 0.8, "ownership": "high", "collaboration": "collaborative",
                    "communication_fluency": 0.9, "substantive_turns": 4, "n_turns": 5}
            before = agent.llm.usage_summary()
            t0 = time.time()
            if want == "real_data":
                from src.sandbox.data_task import load_data_benchmark, run_data_sandbox
                bench = load_data_benchmark(s)
                out = run_data_sandbox(twin, s, agent.llm, bench=bench) if bench else None
            else:
                from src.sandbox.real_task import load_benchmark, run_real_sandbox
                bench = load_benchmark(s)
                out = run_real_sandbox(twin, s, agent.llm, bench=bench) if bench else None
            wall = time.time() - t0
            after = agent.llm.usage_summary()
            if out is None:
                print(f"\n  [沙盒成本] method={want}:数据集缺失,跳过。")
            else:
                dcalls = int(after["calls"] - before["calls"])
                dtok = int(after["total_tokens"] - before["total_tokens"])
                print(f"\n  === 沙盒成本(method={want},benchmark={out['benchmark']},{out['n_cases']} 题/例)===")
                print(f"    增量 LLM 调用      : {dcalls}(≈{round(dcalls / max(1, out['n_cases']), 1)} 次/题)")
                print(f"    增量 tokens        : {dtok}")
                print(f"    墙钟               : {wall:.2f}s  客观 TSR={out['overall']}")
        except Exception as exc:  # noqa: BLE001
            print(f"\n  [沙盒成本] 计量失败:{type(exc).__name__}: {exc}")

    if s.is_mock:
        print("\n  注:mock 模式零网络、0 LLM 调用(确定性分支),用于可复现与 CI;"
              "真实成本请用 AI_INTERVIEWER_MODE=deepseek 重跑本脚本。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
