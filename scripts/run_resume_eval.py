"""简历理解保真度评测(反造假"他证" · KDD 7.4 证据) —— 用 JobResQA 的 QA 标准答案客观核验。

我方系统的反造假建立在"读对简历"之上(RAG 一致性 = 回答 vs 简历原文)。本脚本用外部基准
**JobResQA**(合成+匿名,阅读理解 QA + 标准答案 + 解释)客观检验我方感知层的"读简历保真度":
  对每条 QA,用我方 LLMClient 依简历作答 → 用 **LLM-as-judge** 判定是否与 short_answer 语义一致
  (JobResQA 本就是语义评判的阅读理解基准,非可抽取 span,故用判官而非字符串匹配)→ 按难度档统计正确率。
这把"读得对不对"从自证变成**外部标答他证**,支撑反造假可信度。

  AI_INTERVIEWER_MODE=live python scripts/run_resume_eval.py
  # 换语言/样本量:JOBRESQA_LANG=zh RESUME_EVAL_N=30 ...
需真实模型 + JobResQA 数据集;mock 或缺数据集则打印指引后退出(不伪造)。
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import load_settings                            # noqa: E402
from src.data_sources.jobresqa import load_jobresqa             # noqa: E402
from src.llm import LLMClient, build_messages                   # noqa: E402

_N = int(os.getenv("RESUME_EVAL_N", "24"))
_LANG_NAME = {"en": "English", "zh": "中文", "es": "Spanish", "it": "Italian", "de": "German"}


def _answer(llm, settings, rec) -> str:
    """依简历作答一条 QA(语言与基准一致;思考型模型给足 token 预算避免空输出)。"""
    lang = _LANG_NAME.get(rec.language, "English")
    sys_p = (f"You are a careful resume reading-comprehension assistant. Answer the question based ONLY on "
             f"the resume. Be concise: a short phrase or one sentence. Answer in {lang}. "
             f"If the resume does not support an answer, say so briefly.")
    user_p = f"RESUME:\n{rec.resume[:6000]}\n\nQUESTION: {rec.question}\nANSWER:"
    try:
        raw = llm.complete(build_messages(sys_p, user_p), endpoint=getattr(settings, "policy", None),
                           task="resume_qa", max_tokens=300, retries=1)
        lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
        return lines[-1][:200] if lines else ""      # 取最后一非空行(答案通常在末尾)
    except Exception:  # noqa: BLE001
        return ""


def _judge(llm, settings, rec, pred: str) -> bool:
    """LLM-as-judge:预测与 short_answer 是否语义一致(用 explanation 辅助),回 YES/NO。"""
    if not pred:
        return False
    sys_p = ("You are a strict grader for a resume reading-comprehension benchmark. "
             "Decide whether the CANDIDATE answer is semantically consistent with the REFERENCE answer "
             "(same core meaning; wording/language may differ). Reply with exactly YES or NO.")
    user_p = (f"QUESTION: {rec.question}\nREFERENCE: {rec.short_answer}\n"
              f"REFERENCE_EXPLANATION: {rec.explanation}\nCANDIDATE: {pred}\nConsistent? (YES/NO):")
    try:
        raw = llm.complete(build_messages(sys_p, user_p), endpoint=getattr(settings, "judge", None),
                           task="resume_qa_judge", max_tokens=200, retries=1)
        return "yes" in (raw or "").strip().lower()[:8]
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    s = load_settings()
    if getattr(s, "is_mock", True):
        print("需真实模型:设 AI_INTERVIEWER_MODE=live 后重跑(读简历保真度需 LLM 感知)。")
        return 2
    recs = load_jobresqa(s, limit=None)
    if not recs:
        print(f"JobResQA 数据集缺失(jobresqa_path={getattr(s, 'jobresqa_path', '')}, lang={s.jobresqa_lang})。"
              "请确认 repos/jobresqa-benchmark/data 已就绪。")
        return 2
    # 均匀采样(按 example 顺序取步长),覆盖不同难度
    step = max(1, len(recs) // _N)
    sample = recs[::step][:_N]
    llm = LLMClient(s)
    print(f"=== 简历理解保真度评测 · JobResQA({s.jobresqa_lang}) · 样本 {len(sample)}/{len(recs)} · model={s.policy.model} ===\n")

    by_level = {}
    rows = []
    for i, r in enumerate(sample):
        pred = _answer(llm, s, r)
        ok = _judge(llm, s, r, pred)
        lvl = r.complexity_level or "?"
        by_level.setdefault(lvl, [0, 0])
        by_level[lvl][0] += int(ok)
        by_level[lvl][1] += 1
        rows.append({"example_id": r.example_id, "level": lvl, "q": r.question,
                     "gold": r.short_answer, "pred": pred, "correct": ok})
        mark = "✓" if ok else "✗"
        print(f"[{mark}] ({lvl:<12}) Q:{r.question[:44]:<44} gold={r.short_answer[:24]:<24} pred={pred[:28]}")

    n_ok = sum(x["correct"] for x in rows)
    acc = round(100.0 * n_ok / len(rows), 1)
    print("\n=== 结论(LLM-as-judge 语义一致,他证读简历保真度)===")
    print(f"  总体正确率:{acc}%({n_ok}/{len(rows)})")
    for lvl, (c, n) in sorted(by_level.items()):
        print(f"    - {lvl:<12}: {round(100.0*c/n,1)}%({c}/{n})")
    print("  说明:short_answer 为 JobResQA 标准答案(阅读理解 QA,语义评判);难度越高读取/推理越难。")

    results_dir = os.path.join(ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "resume_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"lang": s.jobresqa_lang, "n": len(rows), "accuracy_pct": acc,
                   "by_level": {k: {"correct": v[0], "n": v[1]} for k, v in by_level.items()},
                   "rows": rows}, f, ensure_ascii=False, indent=2)
    print(f"\n已保存:results/resume_eval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
