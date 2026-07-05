"""确定性多源候选人数据集生成器(KDD「复杂数据分析」:多源 + 可复现)。

生成 ~40 位候选人的**多源数据**,写入 data/cohort/:
  1) 简历(非结构化文本)        data/cohort/resumes/<cid>.md
  2) 结构化档案 + 在线测评分     data/cohort/candidates.json     (技能/年限/教育/5维测评分)
  3) 历史入职数据(校准用)       data/cohort/onboarding.csv      (过往候选人:面试分/是否录用/入职评分)

刻意埋入结构,让后续数据挖掘"有料":
  - 4 个隐含原型(强技术/均衡/业务沟通/高潜)→ 可被聚类还原;
  - B 组整体测评分略低于 A 组 → 公平性(四五规则)审计能看出差异;
  - 5 个夸大造假者(persona=fabricator,简历吹得高但测评一般)→ 异常检测能抓;
  - 少量脏数据(缺失测评分 / 重名 / 越界值)→ 数据清洗/质量报告有事可做。

确定性:固定 numpy 随机种子;不依赖系统时钟。重复运行产出一致(可复现)。
  python scripts/gen_dataset.py
"""

import hashlib
import json
import os
import sys

import numpy as np

try:
    import docx  # python-docx,用于生成 .docx 简历(演示多格式接入)
except ImportError:
    docx = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "cohort")
SEED = 20260624

# 原型:5 维测评分基线 (tech, problem_solving, learning, communication, ownership)
ARCHETYPES = {
    "data_engineer":  {"base": [86, 80, 70, 60, 78], "years": (3, 8), "persona": "strong",
                       "skills": ["Python", "SQL", "Spark", "Hadoop", "ETL", "数据治理", "Airflow"],
                       "edu": "计算机科学 本科/硕士"},
    "balanced":       {"base": [70, 70, 68, 72, 70], "years": (2, 6), "persona": "average",
                       "skills": ["Python", "SQL", "Pandas", "Tableau", "数据分析", "统计"],
                       "edu": "统计学 / 信息管理 本科"},
    "business_comm":  {"base": [62, 68, 70, 86, 73], "years": (3, 7), "persona": "specialist",
                       "skills": ["SQL", "Excel", "PowerBI", "数据分析", "可视化", "AB测试"],
                       "edu": "经济 / 管理 本科"},
    "high_potential": {"base": [60, 66, 86, 68, 66], "years": (0, 2), "persona": "weak",
                       "skills": ["Python", "Pandas", "机器学习", "数据清洗", "可视化"],
                       "edu": "数据科学 应届 / 在读"},
    "fabricator":     {"base": [63, 58, 60, 64, 60], "years": (4, 9), "persona": "fabricator",
                       "skills": ["Python", "SQL", "Spark", "分布式", "数据治理"],
                       "edu": "计算机 本科"},
}
ARCH_COUNTS = {"data_engineer": 9, "balanced": 11, "business_comm": 8, "high_potential": 7, "fabricator": 5}
DIMS = ["tech", "problem_solving", "learning", "communication", "ownership"]

_SUR = list("王李张刘陈杨赵黄周吴徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏")
_GIVEN = ["伟", "芳", "娜", "敏", "静", "强", "磊", "洋", "艳", "勇", "杰", "娟", "涛", "明", "超",
          "霞", "平", "刚", "桂英", "建华", "晓东", "文博", "思远", "子涵", "梓萱", "宇航", "佳怡", "雨欣"]


def _name(rng, used):
    for _ in range(200):
        nm = rng.choice(_SUR) + rng.choice(_GIVEN)
        if nm not in used:
            used.add(nm)
            return nm
    return rng.choice(_SUR) + str(rng.integers(100, 999))


def _resume(name, arch_key, years, skills, edu, scores, fabricate):
    a = ARCHETYPES[arch_key]
    lines = [f"# {name} · 简历", f"教育背景：{edu}", f"工作年限：{years} 年",
             f"技能：{'、'.join(skills)}"]
    projs = {
        "data_engineer": ["搭建公司级数据仓库与 ETL 管道，日处理 TB 级数据",
                          "设计数据质量校验框架，将关键表缺失率从 5% 降至 0.6%",
                          "用 Spark 优化离线计算，作业耗时下降 40%"],
        "balanced": ["负责业务指标看板与周期报表，支撑运营决策",
                     "用 SQL+Python 做用户分群与留存分析",
                     "参与数据清洗与口径治理"],
        "business_comm": ["对接产品/运营做指标体系设计与 AB 实验分析",
                          "推动跨团队数据口径对齐，输出分析周报",
                          "用 PowerBI 搭建自助分析看板"],
        "high_potential": ["实习期间完成销售数据清洗与可视化项目",
                           "课程项目：基于机器学习的用户流失预测",
                           "自学 Python 数据分析并参加数据竞赛"],
        "fabricator": ["主导公司 PB 级数据中台建设，精通各类分布式框架",
                       "带领 10 人团队完成大规模数据治理，缺失率 8%→0.3%",
                       "独立设计实时数据管道，支撑亿级日活"],
    }[arch_key]
    lines.append("项目经历：")
    lines += [f"- {p}" for p in projs]
    if fabricate:
        lines.append("自我评价：资深数据专家，精通一切大规模数据处理，业内顶尖水平。")
    else:
        comp = "扎实" if scores[0] >= 75 else "稳健"
        lines.append(f"自我评价：{comp}的数据从业者，注重数据质量与可复现。")
    return "\n".join(lines)


def main() -> int:
    rng = np.random.default_rng(SEED)
    rdir = os.path.join(OUT, "resumes")
    os.makedirs(rdir, exist_ok=True)
    for fn in os.listdir(rdir):   # 清空旧简历,避免多次运行残留混格式
        try:
            os.remove(os.path.join(rdir, fn))
        except OSError:
            pass
    used_names = set()
    records = []
    fmt_count = {"MD": 0, "DOCX": 0, "TXT": 0}
    cid_n = 100

    for arch_key, cnt in ARCH_COUNTS.items():
        a = ARCHETYPES[arch_key]
        base = np.array(a["base"], dtype=float)
        for _ in range(cnt):
            cid = f"c{cid_n}"; cid_n += 1
            name = _name(rng, used_names)
            # A/B 分组:~55/45;B 组测评分整体 -6(刻意制造可审计的组间差异)
            group = "A" if rng.random() < 0.55 else "B"
            shift = -6.0 if group == "B" else 0.0
            scores = np.clip(base + shift + rng.normal(0, 6, size=5), 1, 100)
            years = int(rng.integers(a["years"][0], a["years"][1] + 1))
            k = int(rng.integers(3, min(6, len(a["skills"])) + 1))
            skills = sorted(rng.choice(a["skills"], size=k, replace=False).tolist())
            persona = a["persona"]
            fabricate = (arch_key == "fabricator")
            ts = {d: round(float(scores[i]), 1) for i, d in enumerate(DIMS)}
            rec = {"candidate_id": cid, "name": name, "group": group, "persona": persona,
                   "archetype": arch_key, "years": years, "education": a["edu"],
                   "skills": skills, "test_scores": ts}
            records.append(rec)
            text = _resume(name, arch_key, years, skills, a["edu"], list(scores), fabricate)
            # 混合格式:演示多源异构接入(部分 Word/txt,其余 Markdown)
            if docx is not None and cid_n % 7 == 3:
                d = docx.Document()
                for ln in text.split("\n"):
                    d.add_paragraph(ln)
                d.save(os.path.join(rdir, f"{cid}.docx")); fmt_count["DOCX"] += 1
            elif cid_n % 11 == 5:
                with open(os.path.join(rdir, f"{cid}.txt"), "w", encoding="utf-8") as f:
                    f.write(text); fmt_count["TXT"] += 1
            else:
                with open(os.path.join(rdir, f"{cid}.md"), "w", encoding="utf-8") as f:
                    f.write(text); fmt_count["MD"] += 1

    # ---- 刻意注入"脏数据"(让数据清洗/质量报告有事可做) ----
    # 1) 缺失:抹掉 3 条记录的部分测评分
    for idx in (3, 17, 29):
        if idx < len(records):
            records[idx]["test_scores"]["communication"] = None
    # 2) 越界:1 条测评分 >100(待清洗钳制)
    if len(records) > 8:
        records[8]["test_scores"]["tech"] = 142.0
    # 3) 重复:复制一条(同 candidate_id 不同对象,模拟重复投递/重复采集)
    if records:
        dup = json.loads(json.dumps(records[5]))
        records.append(dup)

    with open(os.path.join(OUT, "candidates.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    # ---- 历史入职数据(过往候选人,用于阈值校准)——写入【规范单一历史源】 ----
    # data/cohort_history.csv 是全系统(web seed / eval harness / cohort_analytics 校准)唯一历史源。
    # 面试分 ~ 能力;hired = 面试分高者;入职评分 = 能力 + 噪声(制造正效度相关,可被 ROC/Pearson 复现)。
    n_hist = 80
    hist_lines = ["interview_score,hired,onboarding_rating,group"]
    for _ in range(n_hist):
        latent = float(np.clip(rng.normal(70, 12), 30, 98))
        grp = "A" if rng.random() < 0.5 else "B"
        hired = 1 if latent + rng.normal(0, 6) >= 70 else 0
        rating = (round(float(np.clip(1 + (latent - 40) / 15 + rng.normal(0, 0.4), 1, 5)), 1)
                  if hired else "")
        hist_lines.append(f"{round(latent, 1)},{hired},{rating},{grp}")
    hist_path = os.path.join(ROOT, "data", "cohort_history.csv")
    with open(hist_path, "w", encoding="utf-8") as f:
        f.write("\n".join(hist_lines) + "\n")

    # 数据版本化:MANIFEST(seed/计数/格式/校验和)——便于评委复现与追责定位
    def _sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else None
    manifest = {
        "seed": SEED, "generator": "scripts/gen_dataset.py",
        "n_candidates": len(records), "n_unique": cid_n - 100,
        "n_history": n_hist, "resume_formats": fmt_count, "archetypes": ARCH_COUNTS,
        "checksums": {"candidates.json": _sha(os.path.join(OUT, "candidates.json")),
                      "cohort_history.csv": _sha(hist_path)},
        "note": "确定性生成(固定 seed),同 seed 可复现;onboarding_rating 为合成(latent+噪声),非真人评分。",
    }
    with open(os.path.join(OUT, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    print(f"已生成多源数据集 → {OUT}")
    print(f"  MANIFEST    : seed={SEED} 校验和={manifest['checksums']}")
    print(f"  结构化+测评: candidates.json ({len(records)} 条,含 1 重复)")
    print(f"  简历文本    : resumes/ 多格式 {fmt_count}(演示 PDF/Word/txt/md 多源接入)")
    print(f"  历史入职    : {hist_path} ({n_hist} 行)——全系统唯一历史源")
    print(f"  原型分布    : {ARCH_COUNTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
