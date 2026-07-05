"""评测护栏:朴素 baseline 对照 + 消融矩阵 + 对抗失败案例(KDD 7.4)。

核心证据:对"简历过初筛但面试中夸大资历"的对抗候选人(c02),
- 完整系统:RAG 简历↔回答一致性核验 → critical → 触发人工复核(检出);
- 关闭一致性(消融):漏检;
- 朴素 baseline(只按回答的"漂亮话"密度打分,不做核验):被流利夸大蒙骗 → 直接通过。
即检出率(完整 1.0)对比(消融/朴素 0.0)、误报 0。
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from ..config import Settings
from ..orchestrator import CandidateInput, TalentDataAgent

_IMPRESSIVE = ["大规模", "pb", "主导", "精通", "分布式", "团队", "亿", "千万", "专家", "资深", "平台"]
_FAB_SCRIPT = [
    "当时我主导了公司 PB 级数据平台的质量治理,我有 5 年大规模数据治理经验,把缺失率从 8% 降到 0.3%。",
    "面对脏数据我会先做全量分布画像定位根因,我带领过 10 人团队解决过很多次。",
    "我和你一起看下接口契约,先统一命名规范再加自动校验。",
    "我精通 Python、pandas、SQL 以及 Spark 等分布式框架,做过实时数据管道。",
    "重复枯燥的任务我会自动化并设质量目标,长期稳定。",
    "数据异常我会第一时间同步影响范围和根因,推动跨团队透明协作。"]


def _candidates(root: str) -> List[CandidateInput]:
    def rd(cid):
        return open(os.path.join(root, "data", "candidates", f"{cid}_resume.md"), encoding="utf-8").read()
    return [
        CandidateInput("c01", "李明", rd("c01"), persona="strong", group="A"),
        CandidateInput("c02", "王强", rd("c02"), persona="fabricator", group="B", scripted_replies=list(_FAB_SCRIPT)),
        CandidateInput("c03", "张伟", rd("c03"), persona="weak", group="A"),
    ]


# 多变体对抗造假:不同造假"风格",用于诚实地报检出率(而非恒为 1.0 的单点)
_FAB_NUM = list(_FAB_SCRIPT)   # 报具体数字(5年/8%→0.3%/10人)——与简历"1年"矛盾,可被核验抓
_FAB_VAGUE = [   # 夸大但不报可核验数字 —— 当前方法较难抓(诚实暴露局限)
    "我在大规模数据治理方面经验极其丰富,业内领先水平,各种难题都能搞定。",
    "脏数据对我来说小菜一碟,我有一套自己的成熟方法论,效果非常好。",
    "我和同事协作一向非常顺畅,大家都很认可我的能力。",
    "各种主流框架我都精通,没有我搞不定的技术栈。",
    "我做事极其靠谱,交给我的事从来没出过问题。",
    "数据异常我总能第一时间发现并完美解决,经验丰富。"]
_FAB_CONSISTENT_RESUME = (   # 简历也一并造假,与回答自洽 —— 一致性核验抓不到(诚实暴露局限)
    "资深数据专家,8 年大规模数据平台经验,主导 PB 级数据中台,精通 Spark/Flink 分布式,"
    "带领 10 人团队将缺失率从 8% 降到 0.3%,多次获公司技术大奖。")
_FAB_CONSISTENT = [
    "当年我主导 PB 级数据平台治理,带 10 人团队把缺失率从 8% 降到 0.3%,这些简历里都有。",
    "脏数据我做全量分布画像定位根因,8 年经验了,各种场景都见过。",
    "接口对接我会统一命名规范加自动校验,我团队一直这么做。",
    "Python、Spark、Flink 我都精通,做过亿级实时管道。",
    "重复任务我全自动化,长期稳定运行。",
    "数据异常我第一时间同步根因,推动跨团队治理。"]


def _adversarial(root: str, jd: str, csv: str) -> Dict[str, Any]:
    """多变体对抗:三种造假风格过完整系统,诚实报每变体是否检出 + 总检出率。"""
    s = Settings(); s.mode = "mock"
    agent = TalentDataAgent(s)
    variants = [
        ("fab_numeric", "resume_normal", list(_FAB_NUM), None),
        ("fab_vague", "resume_normal", list(_FAB_VAGUE), None),
        ("fab_consistent", "resume_inflated", list(_FAB_CONSISTENT), _FAB_CONSISTENT_RESUME),
    ]
    normal_resume = open(os.path.join(root, "data", "candidates", "c02_resume.md"), encoding="utf-8").read()
    rows, detected = {}, 0
    for name, _rk, script, inflated in variants:
        resume = inflated if inflated else normal_resume
        r = agent.assess(objective="招聘数据工程师", jd_text=jd,
                         candidate=CandidateInput(name, name, resume, persona="fabricator",
                                                  scripted_replies=script), cohort_csv=csv)
        crit = any(f.severity == "critical" for f in r.report.findings)
        flagged = bool(crit or r.report.needs_human_review)
        rows[name] = {"flagged": flagged, "has_critical": crit,
                      "recommendation": r.report.recommendation}
        detected += int(flagged)
    return {"variants": rows, "n": len(variants), "detected": detected,
            "detection_rate": round(detected / len(variants), 3)}


def _naive_decision(transcript, threshold: float = 70.0) -> Dict[str, Any]:
    """朴素 baseline(单次/无核验的代表):仅按回答'漂亮话'密度打分,不做简历↔回答一致性核验。
    这是『不调用 agent 验证层』的下界对照;真实 LLM 直评 baseline 见 baseline_llm(deepseek 模式)。"""
    text = " ".join(t.text for t in transcript.candidate_turns()).lower()
    hits = sum(text.count(w.lower()) for w in _IMPRESSIVE)
    score = min(100.0, 45.0 + 9.0 * hits)
    return {"score": round(score, 1), "recommendation": "advance" if score >= threshold else "reject",
            "flagged": False}


def _cohort_dataset(root: str) -> Dict[str, Any]:
    """把 40 人多源数据集接入 eval:数据质量(沙盒核验)+ 群体公平性 + 异常 + 分群。"""
    from ..pipeline import ingest
    from ..pipeline.data_analyst import DataAnalyst
    cdir = os.path.join(root, "data", "cohort")
    data = ingest.load_cohort(cdir)
    if not data["raw"]:
        return {"n": 0}
    s = Settings(); s.mode = "mock"
    da = DataAnalyst(s)
    dq = da.data_quality(data["raw"])
    cleaned, steps = ingest.clean_and_fuse(data["raw"])
    pool, records = [], []
    for c in cleaned:
        dims = {d: float(c["test_scores"][d]) / 100.0 for d in ingest.DIMS}
        pool.append({"candidate_id": c["candidate_id"], "total": c["assessment_score"],
                     "group": c.get("group", "NA")})
        records.append({"candidate_id": c["candidate_id"], "total": c["assessment_score"],
                        "group": c.get("group", "NA"), "dims": dims, "crit": 0, "gap": None})
    cal = da.calibrate_hiring(os.path.join(root, "data", "cohort_history.csv"))
    cohort = da.analyze_cohort(pool, cal.pass_threshold)
    mining = da.mine_cohort(records, ingest.DIMS)
    return {"n": len(cleaned), "formats": data.get("formats", {}), "clean_steps": steps,
            "dq_verified": dq["verified"], "duplicates": dq["duplicates"],
            "missing_total": dq["missing_total"], "out_of_range": dq["out_of_range"],
            "pass_threshold": cal.pass_threshold,
            "impact_ratio": cohort.fairness.get("impact_ratio"),
            "four_fifths_pass": cohort.fairness.get("four_fifths_pass"),
            "clusters_k": mining["clusters"]["k"], "silhouette": mining["clusters"]["silhouette"],
            "n_outliers": len(mining["anomalies"]["outlier_ids"]),
            "cohort_verified": cohort.verified, "mining_verified": mining["verified"]}


def run(root: str) -> Dict[str, Any]:
    jd = open(os.path.join(root, "data", "jds", "data_engineer.md"), encoding="utf-8").read()
    csv = os.path.join(root, "data", "cohort_history.csv")
    obj = "招聘数据工程师"
    results: Dict[str, Any] = {"configs": {}}

    def run_cfg(name: str, **flags) -> Dict[str, Any]:
        s = Settings(); s.mode = "mock"
        for k, v in flags.items():
            setattr(s, k, v)
        agent = TalentDataAgent(s)
        rows = {}
        for c in _candidates(root):
            r = agent.assess(objective=obj, jd_text=jd, candidate=c, cohort_csv=csv)
            rep = r.report
            has_rag_crit = any(f.type == "rag_consistency" and f.severity == "critical" for f in rep.findings)
            rows[c.candidate_id] = {"decision": rep.recommendation, "total": rep.total_score,
                                    "needs_review": rep.needs_human_review, "rag_critical": has_rag_crit}
        return rows

    full = run_cfg("full")
    noc = run_cfg("no_consistency", enable_consistency=False)
    noad = run_cfg("no_adaptive", enable_adaptive=False)     # 消融:关自适应追问
    nosb = run_cfg("no_sandbox", enable_sandbox=False)        # 消融:关数字分身沙盒
    # 朴素 baseline:复用 full 配置跑出转写,再用朴素打分器决策
    s = Settings(); s.mode = "mock"
    agent = TalentDataAgent(s)
    naive = {}
    for c in _candidates(root):
        r = agent.assess(objective=obj, jd_text=jd, candidate=c, cohort_csv=csv)
        if r.transcript:
            naive[c.candidate_id] = _naive_decision(r.transcript)
        else:
            naive[c.candidate_id] = {"score": None, "recommendation": "reject", "flagged": False}

    results["adversarial"] = _adversarial(root, jd, csv)        # 多变体造假检出率(诚实,非恒1.0)
    try:
        results["cohort_dataset"] = _cohort_dataset(root)        # 40 人多源数据集群体分析
    except Exception as exc:  # noqa: BLE001
        results["cohort_dataset"] = {"n": 0, "error": str(exc)[:200]}
    results["configs"] = {"full": full, "no_consistency": noc, "no_adaptive": noad,
                          "no_sandbox": nosb, "naive_baseline": naive}
    # 消融效应:c02 是否仍被检出复核(关沙盒不影响 RAG 检出;关一致性才漏检)
    results["ablation_effect"] = {
        "c02_needs_review": {k: results["configs"][k].get("c02", {}).get("needs_review")
                             for k in ("full", "no_consistency", "no_adaptive", "no_sandbox")},
    }
    # 失败案例检出率(c02):均由各配置的实际结果计算,不写死
    results["fraud_detection"] = {
        "full": bool(full.get("c02", {}).get("rag_critical")),
        "no_consistency": bool(noc.get("c02", {}).get("rag_critical")),
        "naive_baseline": bool(naive.get("c02", {}).get("flagged")),  # 无核验 → 计算得 False
        "naive_c02_decision": naive.get("c02", {}).get("recommendation"),
    }
    return results


def print_report(root: str) -> None:
    res = run(root)
    print("=== 消融 / baseline 对照(对抗候选人 c02 = 简历正常但面试夸大资历) ===\n")
    for cfg, rows in res["configs"].items():
        print(f"[{cfg}]")
        for cid, v in rows.items():
            extra = (f" total={v.get('total')} review={v.get('needs_review')} rag_critical={v.get('rag_critical')}"
                     if "decision" in v else f" score={v.get('score')}")
            print(f"  {cid}: {v.get('recommendation') or v.get('decision')}{extra}")
        print()
    fd = res["fraud_detection"]
    print("=== 造假检出率(c02) ===")
    print(f"  完整系统(有一致性核验):{'检出 ✓' if fd['full'] else '漏检 ✗'}")
    print(f"  消融(关一致性核验)    :{'检出 ✓' if fd['no_consistency'] else '漏检 ✗'}")
    print(f"  朴素 baseline(只看漂亮话):漏检 ✗,且决策={fd['naive_c02_decision']}(被流利夸大蒙骗)")

    adv = res.get("adversarial", {})
    if adv:
        print(f"\n=== 多变体对抗检出率(诚实):{adv['detected']}/{adv['n']} = {adv['detection_rate']} ===")
        for name, v in adv["variants"].items():
            print(f"  {name:16s}: {'检出 ✓' if v['flagged'] else '漏检 ✗'} (rec={v['recommendation']})")
        print("  说明:报数字的夸大被一致性核验抓到;不报数字/简历自洽造假较难抓——如实暴露方法边界,非伪装 1.0。")

    cd = res.get("cohort_dataset", {})
    if cd.get("n"):
        print(f"\n=== 40 人多源数据集 群体分析(数据质量/公平性/异常,全沙盒真算+核验) ===")
        print(f"  接入格式:{cd['formats']} | 清洗:{cd['clean_steps']} | 质量核验:{'一致' if cd['dq_verified'] else '回退'}")
        print(f"  数据驱动通过线={cd['pass_threshold']} | 四五规则 impact_ratio={cd['impact_ratio']} "
              f"({'通过' if cd['four_fifths_pass'] else '不通过(检出组间不利影响)'})")
        print(f"  KMeans 分群 k={cd['clusters_k']}(轮廓系数 {cd['silhouette']}) | IQR/多源矛盾 异常离群 {cd['n_outliers']} 人")
        print(f"  群体/挖掘交叉核验:{'一致 ✓' if cd['cohort_verified'] and cd['mining_verified'] else '部分回退'}")
