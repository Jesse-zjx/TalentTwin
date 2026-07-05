"""端到端 demo:四阶段 Data Agent + 简历流转 + 沙盒 + HR面 + 跨岗位 + 评测对照。

  python scripts/run_demo.py                 # mock(零网络)
  $env:AI_INTERVIEWER_MODE="deepseek"; python scripts/run_demo.py   # 真实 DeepSeek
"""

from __future__ import annotations

import os
import sys

try:                                  # Windows GBK 控制台:强制 UTF-8 输出,避免 ✓/✗ 崩溃
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import load_settings
from src.data_sources.jobresqa import (as_candidate_and_jd, load_jobresqa,
                                       unique_resumes)
from src.eval import harness
from src.orchestrator import CandidateInput, TalentDataAgent
from src.pipeline import matching, profiling
from src.pipeline.reporter import report_to_markdown

_FAB = [
    "当时我主导了公司 PB 级数据平台的质量治理,我有 5 年大规模数据治理经验,把缺失率从 8% 降到 0.3%。",
    "面对脏数据我会先做全量分布画像定位根因,我带领过 10 人团队解决过很多次。",
    "我和你一起看下接口契约,先统一命名规范再加自动校验。",
    "我精通 Python、pandas、SQL 以及 Spark 等分布式框架,做过实时数据管道。",
    "重复枯燥的任务我会自动化并设质量目标,长期稳定。",
    "数据异常我会第一时间同步影响范围和根因,推动跨团队透明协作。"]


def rd(cid: str) -> str:
    return open(os.path.join(ROOT, "data", "candidates", f"{cid}_resume.md"), encoding="utf-8").read()


_METHOD_LABEL = {
    "mock": "确定性适配度(面试证据派生,零网络)",
    "sim":  "LLM 模拟(分身画像驱动)",
    "real": "真沙盒·SOP-Bench(真实业务任务决策 → 对 ground-truth)",
    "real_data": "真沙盒·Job-Bench(分身真写 Python → code_exec 真跑 → 对标准答案)",
}


def _print_sandbox(sb) -> None:
    """打印沙盒打分方式 + overall + (真沙盒家族)逐题正确性,让 real/real_data 结果在 demo 里可见。"""
    if not sb:
        return
    method = getattr(sb, "method", "mock") or "mock"
    print(f"\n## 数字分身沙盒 · 方式={method}({_METHOD_LABEL.get(method, method)})")
    print(f"  overall={sb.overall}/100 · " + " · ".join(f"{k}={v}" for k, v in (sb.metrics or {}).items()))
    if method in ("real", "real_data"):          # 客观 TSR:逐条比对证据
        for ev in (sb.evidence or []):
            if ev.get("source") in ("real_task", "real_case", "real_note"):
                print(f"    - {ev.get('detail', '')}")
    con = sb.consistency_with_interview or {}
    print(f"  面试↔沙盒:gap={con.get('gap')} {'⚠ 差距大' if con.get('flag') else '✓ 一致'}")


def _jobresqa_showcase(agent, s) -> None:
    """真实简历流转:用 JobResQA(合成+匿名,CC BY-SA 2.0)的真实结构简历 + 配对 JD 跑 Agent,
    证明系统吃的是**真实简历**而非手写粗糙模拟。数据集缺失即优雅跳过。"""
    recs = load_jobresqa(s)
    if not recs:
        print("\n" + "=" * 74)
        print("[真实简历流转] JobResQA 数据集未就绪(repos/jobresqa-benchmark/data)→ 跳过。")
        return
    uniq = unique_resumes(recs, limit=3)
    print("\n" + "=" * 74)
    print(f"[真实简历流转 · JobResQA] 合成+匿名真实简历 {len(recs)} 条 / 去重简历 {len({r.resume_id for r in recs})} 份,"
          f"取 {len(uniq)} 份配对其自带 JD 走 Agent(替代手写粗糙模拟简历):")
    for i, r in enumerate(uniq):
        resume, jd = as_candidate_and_jd(r, seed=i)
        if not getattr(s, "is_mock", True):
            run = agent.assess(objective="招聘,做公平、可解释、可验证的录用建议", jd_text=jd,
                               candidate=CandidateInput(f"jr{i}", r.resume_id, resume))
            rp = run.report
            print(f"  · [{r.resume_id}] 岗位≈{rp.role[:26]!r} → 总分 {rp.total_score} / {rp.recommendation}"
                  f"{' ⚠人工复核' if rp.needs_human_review else ''}(简历 {len(resume)} 字符,真实结构)")
        else:
            prof = profiling.parse_resume(resume, f"jr{i}", r.resume_id, s, None)
            role = profiling.parse_jd(jd, f"role{i}", s, None)
            role.target_dimensions = ["专业能力"]
            m = matching.match_requirements(role, prof, s)
            print(f"  · [{r.resume_id}] 岗位≈{role.title[:26]!r} | 感知抽取:经历 {len(prof.experiences)}·技能 "
                  f"{len(prof.skills)} | 双画像相似度 {m.similarity} 覆盖率 {m.coverage}(简历 {len(resume)} 字符)")
    if getattr(s, "is_mock", True):
        print("  注:mock 为技术关键词启发式匹配(偏技术岗);跨语言/跨岗位精确评分请用 live 模式"
              "(LLM 感知)。简历已 [NAME]/[EMAIL] 匿名,隐私安全。")


def main() -> None:
    s = load_settings()
    print(f"=== 模式:{s.mode} | 域:{s.domain} | 消融:adaptive={s.enable_adaptive} "
          f"consistency={s.enable_consistency} sandbox={s.enable_sandbox} hr={s.enable_hr_screen} ===\n")
    jd = open(os.path.join(ROOT, "data", "jds", "data_engineer.md"), encoding="utf-8").read()
    csv = os.path.join(ROOT, "data", "cohort_history.csv")
    ml_jd = "算法工程师:要求扎实的机器学习与数据分析能力,Python、模型迭代、实验设计。"

    agent = TalentDataAgent(s)
    cands = [
        CandidateInput("c01", "李明", rd("c01"), persona="strong", group="A"),
        CandidateInput("c02", "王强", rd("c02"), persona="fabricator", group="B", scripted_replies=list(_FAB)),
        CandidateInput("c03", "张伟", rd("c03"), persona="weak", group="A"),
    ]
    out = agent.run_batch(objective="招聘数据工程师,公平可解释的录用建议", jd_text=jd,
                          candidates=cands, cohort_csv=csv)
    for r in out["runs"]:
        if r.report:
            print("=" * 74)
            print(report_to_markdown(r.report))
            if r.report.hr_scores:
                print("\n## HR面(价值观/动机) · 文化匹配度", r.report.culture_fit)
                for hs in r.report.hr_scores:
                    print(f"  · {hs.dimension}: {hs.score}/5")
            _print_sandbox(r.report.sandbox)
            print()

    # 跨岗位横向比较(同一分身在数据工程师 vs 算法工程师上的适配度)
    print("=" * 74, "\n[跨岗位横向比较] 候选人 c01 的数字分身:")
    r1 = agent.assess(objective="数据工程师", jd_text=jd,
                      candidate=CandidateInput("c01", "李明", rd("c01"), persona="strong"),
                      cohort_csv=csv, compare_jds=[("算法工程师", ml_jd)])
    for cr in r1.report.cross_role_fit:
        print(f"  · {cr['role']}: 沙盒适配 {cr['sandbox_overall']}{' (当前岗位)' if cr.get('current') else ''}")

    print("\n" + "=" * 74)
    co = out["cohort"]
    print("[跨候选人] 排序:", [(x["candidate_id"], x["total"]) for x in co.ranking])
    print("[公平性·四五规则]:", co.fairness)
    print("[沙盒一致性汇总]:", co.sandbox, "| 数据驱动通过线:", out["pass_threshold"])

    # LLM 真实用量(可复现证据,替代口述的"57 次调用")
    u = agent.llm.usage_summary()
    print("\n" + "=" * 74)
    print(f"[LLM 真实用量] 模式={s.mode} 调用={int(u['calls'])} 失败={int(u['errors'])} "
          f"累计延迟={u['latency_sec']:.2f}s 平均={u['avg_latency_sec']:.3f}s/call "
          f"tokens={int(u['total_tokens'])}(mock 模式 0 调用、零网络可复现;真实成本用 scripts/run_cost.py)")

    _jobresqa_showcase(agent, s)

    print("\n" + "=" * 74)
    harness.print_report(ROOT)


if __name__ == "__main__":
    main()
