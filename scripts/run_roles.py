"""多岗位展示 —— 同一套 Agent + 数字分身沙盒机制适配不同岗位(KDD 7.1 多样 / 7.2 泛化)。

打印岗位注册表(岗位 → JD → 沙盒绑定 → 任务来源);live 模式下对每个绑定了真沙盒的岗位,
用一个中性分身在其对应 benchmark 上跑一遍,给出客观 TSR,证明"多岗位真任务"确实跑得通。

  python scripts/run_roles.py                    # mock:只展示注册表与绑定(不伪造分数)
  AI_INTERVIEWER_MODE=live python scripts/run_roles.py   # live:各岗位真沙盒客观 TSR
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import load_settings                    # noqa: E402
from src.roles import apply_role_sandbox, list_roles     # noqa: E402

_METHOD = {"mock": "确定性适配度", "sim": "LLM 模拟",
           "real": "真沙盒·SOP-Bench(工具决策对 ground-truth)",
           "real_data": "真沙盒·Job-Bench(真写 Python 对标答)"}
_NEUTRAL = {"skill_depth": 0.7, "ownership": "high", "collaboration": "collaborative",
            "communication_fluency": 0.85, "substantive_turns": 4, "n_turns": 5}


def _run_role_sandbox(settings, role):
    """按岗位绑定跑对应真沙盒,返回 (overall, n_correct, n_cases, note) 或 None(缺数据/非真沙盒)。"""
    from src.llm import LLMClient
    llm = LLMClient(settings)
    if role.sandbox_method == "real_data":
        from src.sandbox.data_task import load_data_benchmark, run_data_sandbox
        bench = load_data_benchmark(settings)
        if not bench:
            return None
        out = run_data_sandbox(_NEUTRAL, settings, llm, bench=bench)
    elif role.sandbox_method == "real":
        from src.sandbox.real_task import load_benchmark, run_real_sandbox
        bench = load_benchmark(settings)
        if not bench:
            return None
        out = run_real_sandbox(_NEUTRAL, settings, llm, bench=bench)
    else:
        return None
    if not out:
        return None
    return out["overall"], out["n_correct"], out["n_cases"], out["benchmark"]


def main() -> int:
    s = load_settings()
    roles = list_roles()
    print(f"=== 岗位注册表 · 共 {len(roles)} 个岗位(模式={s.mode})===\n")
    print(f"{'岗位':<12}{'沙盒方式':<12}{'benchmark':<20}{'任务来源':<12}说明")
    print("-" * 92)
    for r in roles:
        bench = r.dataset or r.sop or "-"
        print(f"{r.title:<12}{r.sandbox_method:<12}{bench:<20}{r.source:<12}{r.blurb}")
    print()

    if getattr(s, "is_mock", True):
        print("mock 模式:仅展示岗位↔沙盒绑定(不伪造真沙盒分数)。")
        print("跑真沙盒客观 TSR:AI_INTERVIEWER_MODE=live python scripts/run_roles.py")
        return 0

    print("=== 各岗位真沙盒客观 TSR(中性分身,证明多岗位真任务可跑通)===")
    out_rows = []
    for r in roles:
        row = {"role_id": r.role_id, "title": r.title, "sandbox_method": r.sandbox_method,
               "benchmark": r.dataset or r.sop or "", "source": r.source, "tsr": None,
               "n_correct": None, "n_cases": None}
        if r.sandbox_method not in ("real", "real_data"):
            print(f"[{r.title}] method={r.sandbox_method}({_METHOD.get(r.sandbox_method, '')}) —— 无外部 benchmark,跳过客观 TSR。")
            out_rows.append(row)
            continue
        apply_role_sandbox(s, r)
        try:
            res = _run_role_sandbox(s, r)
        except Exception as exc:  # noqa: BLE001
            print(f"[{r.title}] 运行失败:{type(exc).__name__}: {str(exc)[:70]}")
            out_rows.append(row)
            continue
        if res is None:
            print(f"[{r.title}] benchmark={r.dataset or r.sop} 数据集缺失 → 跳过(下层已优雅回退)。")
            out_rows.append(row)
            continue
        overall, nc, ncases, bname = res
        row.update({"tsr": overall, "n_correct": nc, "n_cases": ncases, "benchmark": bname})
        out_rows.append(row)
        print(f"[{r.title:<10}] {_METHOD[r.sandbox_method]} · benchmark={bname} · "
              f"客观 TSR={overall}({nc}/{ncases} 正确)")

    import json
    results_dir = os.path.join(ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "roles_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"model": s.policy.model, "roles": out_rows}, f, ensure_ascii=False, indent=2)
    print("\n已保存:results/roles_eval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
