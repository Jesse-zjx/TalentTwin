"""数字分身沙盒 · 真实业务场景库(scenario-grounded simulation)。

诚实定位(KDD 合规):这是**确定性、证据派生**的适配度叙事层 —— 不是真实环境执行、
不是真随机。我们把"一个迭代里会真实遇到的业务问题"显式建模成一串工单 + 事件
(上游口径突变、数据暴涨、跨部门口径打架、线上事故、缺失值、模型漂移……),再用面试证据
派生的能力指标(decision/collaboration/quality/throughput)确定性地判定分身对每个事件的处置结果。
每一步都可解释、可复现,让沙盒轨迹更接近真实工作。

与本仓 real / real_data 真沙盒的关系
------------------------------------
- real / real_data:分身**真写代码/真做决策**,数值/标签对已核验标答 → 客观 TSR(最硬的可验证证据)。
- 本模块(scenario):在其之上叠加一层**可读的业务叙事外壳**;对 mock / sim 岗位则替代原先空泛的
  4 步时间线,让"分身在真实业务里踩坑并处置"的过程可视化。两者互补,不相互取代。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

# --------------------------------------------------------------------------- #
# 每个岗位一套"真实工单 + 注入的现实业务问题"。competency 指向驱动该事件处置质量的能力指标。
# --------------------------------------------------------------------------- #
_PACKS: Dict[str, Dict[str, Any]] = {
    "data_engineer": {
        "label": "数据工程 · 一个迭代的真实工单",
        "tasks": [
            {"title": "夜间核心数仓作业稳定性", "events": [
                {"problem": "凌晨上游订单表字段口径无预告变更(金额单位 分→元),下游解析全部错乱", "competency": "decision_quality"},
                {"problem": "恰逢大促,数据量突增 3×,批作业跑到早高峰仍未跑完,业务看板空着", "competency": "throughput"},
                {"problem": "运营在群里连环追问何时恢复,上游团队又把锅甩回来", "competency": "collaboration_quality"},
            ]},
            {"title": "核心指标口径对齐与历史回溯", "events": [
                {"problem": "增长部与财务部对『活跃用户』定义不一致,同一指标出现两个数,老板要一个口径", "competency": "collaboration_quality"},
                {"problem": "口径修订后要回溯重算近 90 天历史,且不能中断线上看板", "competency": "decision_quality"},
            ]},
            {"title": "数据质量线上事故复盘", "events": [
                {"problem": "线上发现极少量重复计费记录,财务对账不平,已影响结算", "competency": "quality"},
                {"problem": "要在不误杀正常数据的前提下给出根因、止血方案与长效校验", "competency": "decision_quality"},
            ]},
        ],
    },
    "algorithm": {
        "label": "算法工程 · 一个模型迭代周期",
        "tasks": [
            {"title": "线上模型效果衰减处置", "events": [
                {"problem": "线上 CTR 连续两周下滑,疑似数据漂移(data drift),但监控没直接报警", "competency": "decision_quality"},
                {"problem": "定位需要的特征回流日志被其他团队改了格式,取不到完整数据", "competency": "collaboration_quality"},
            ]},
            {"title": "新特征上线与依赖协调", "events": [
                {"problem": "关键新特征依赖上游实时流,另一团队排期比你晚两周", "competency": "collaboration_quality"},
                {"problem": "线上资源紧张,新模型推理耗时超出 SLA,需在效果与延迟间取舍", "competency": "decision_quality"},
            ]},
            {"title": "实验指标打架", "events": [
                {"problem": "A/B 中主指标涨但次要指标(时长)明显跌,是否上线要你拍板", "competency": "decision_quality"},
                {"problem": "离线 AUC 提升明显但线上没涨,存在训练/线上不一致", "competency": "quality"},
            ]},
        ],
    },
    "biostatistician": {
        "label": "生物统计 · 一个临床队列分析任务",
        "tasks": [
            {"title": "入组人群资格判定与事件率复算", "events": [
                {"problem": "入组标准的年龄/血压区间边界(含或不含)存在歧义,不同口径人数差一截", "competency": "decision_quality"},
                {"problem": "glucose、totChol 等关键变量大面积缺失,直接算均值会系统性偏差", "competency": "quality"},
                {"problem": "需与临床团队对齐分层定义与随访口径,避免各算各的", "competency": "collaboration_quality"},
            ]},
            {"title": "分层分析与结论稳健性", "events": [
                {"problem": "按性别/吸烟分层的 CHD 事件率差异要给出可解释结论,不能只报数", "competency": "decision_quality"},
                {"problem": "某些子组样本量偏小,结果不稳,是否下结论要谨慎", "competency": "quality"},
            ]},
            {"title": "评审前临时统计交付", "events": [
                {"problem": "评审会前临时要一版分层事件率与人口学摘要,时间很紧", "competency": "throughput"},
            ]},
        ],
    },
    "accountant": {
        "label": "记账与审计 · 一个对账关账周期",
        "tasks": [
            {"title": "季度银行流水对账", "events": [
                {"problem": "存入/支出列含空值,借贷方向容易搞反,聚合口径稍错金额就不对", "competency": "quality"},
                {"problem": "期末余额与流水末行 Balance 勾稽不平,要定位到具体差异分录", "competency": "decision_quality"},
                {"problem": "对存疑分录要与出纳/审计按流程会签,而非直接下结论", "competency": "collaboration_quality"},
            ]},
            {"title": "月度关账与差异核查", "events": [
                {"problem": "某科目余额异常波动,要在关账前定位原因并给出账账核对结论", "competency": "decision_quality"},
                {"problem": "关账截止时间紧,多张表要合并核对且不能出错", "competency": "throughput"},
            ]},
            {"title": "凭证合规性抽审", "events": [
                {"problem": "抽审发现少量异常凭证,要判定是否影响结算、能否放款", "competency": "quality"},
            ]},
        ],
    },
    "compliance": {
        "label": "合规风控 · 一批尽职调查与监控",
        "tasks": [
            {"title": "企业实体尽职调查(KYB)", "events": [
                {"problem": "多源信息相互冲突,要判定实体真实性与经营风险,不能照搬源系统状态", "competency": "decision_quality"},
                {"problem": "需核查受益所有人(UBO)阈值与制裁/黑名单命中,漏判即合规红线", "competency": "quality"},
                {"problem": "对存疑实体的处置要与业务、法务协调口径与责任边界", "competency": "collaboration_quality"},
            ]},
            {"title": "可疑交易监控与处置", "events": [
                {"problem": "规则触发大量误报,要快速收敛出真正的高风险再上报", "competency": "decision_quality"},
                {"problem": "监管临时问询,要在短时间内给出一版可核验的处置报告", "competency": "throughput"},
            ]},
        ],
    },
    "analyst": {
        "label": "数据分析 · 一周的真实需求",
        "tasks": [
            {"title": "增长 A/B 实验复盘", "events": [
                {"problem": "实验组样本被埋点重复上报污染,原始结论存疑", "competency": "quality"},
                {"problem": "主指标提升不显著,但业务方非常想全量上线,来找你要『能上线的结论』", "competency": "decision_quality"},
                {"problem": "需要和实验平台、埋点团队一起定位污染源并对齐口径", "competency": "collaboration_quality"},
            ]},
            {"title": "关键指标留存下跌归因", "events": [
                {"problem": "次日留存一周内掉了 6 个点,可能原因十几个,需快速收敛", "competency": "decision_quality"},
                {"problem": "部分渠道的关键字段大面积缺失,直接分析会得出错误结论", "competency": "quality"},
            ]},
            {"title": "老板临时要一个数", "events": [
                {"problem": "老板开会前 1 小时临时要『各区域 GMV 同比』,口径模糊、数据分散在多张表", "competency": "throughput"},
                {"problem": "给完后老板追问异常波动的原因,要求当场能解释", "competency": "decision_quality"},
            ]},
        ],
    },
    # 以下两包对应 GDPevo(Apache-2.0)真实企业业务域;客观分来自真沙盒执行(method=gdpevo),此处仅叙事外壳。
    "erp": {
        "label": "ERP 财务运营 · 报销到应付(AP)关账(真实企业业务域)",
        "tasks": [
            {"title": "报销到应付(AP)关账复核", "events": [
                {"problem": "跨 claims/bills/payments 三表核对,要区分已结清/可留批次/需整改,状态易判错", "competency": "decision_quality"},
                {"problem": "金额单位(元/分)、精度与借贷方向口径稍错,未结应付余额就不对", "competency": "quality"},
                {"problem": "存疑分录应标注负责人整改而非直接放款,需与 AP/业务对齐责任边界", "competency": "collaboration_quality"},
            ]},
            {"title": "月度关账收尾", "events": [
                {"problem": "某科目余额异常波动,要在关账截止前定位并给出账账核对结论", "competency": "decision_quality"},
                {"problem": "多张表要合并核对且不能出错,时间很紧", "competency": "throughput"},
            ]},
        ],
    },
    "crm": {
        "label": "CRM 运营 · 会后线索交接审计(真实企业业务域)",
        "tasks": [
            {"title": "会后 CRM 交接审计", "events": [
                {"problem": "核对赞助商状态与收入、识别合格非赞助商线索,边界判定容易失格误判", "competency": "decision_quality"},
                {"problem": "联系人邮箱/电话需规范化、重复要合并,数据卫生不到位就污染入库", "competency": "quality"},
                {"problem": "移交口径要与销售/市场对齐,避免线索重复分发或漏交", "competency": "collaboration_quality"},
            ]},
            {"title": "线索资格与排除清单", "events": [
                {"problem": "临时要一版含跟进到期日与 CRM 动作计数的交接清单", "competency": "throughput"},
                {"problem": "对存疑记录要给出可解释的排除原因,而非强行入库", "competency": "decision_quality"},
            ]},
        ],
    },
    "generic": {
        "label": "综合岗位 · 一段真实工作",
        "tasks": [
            {"title": "交付一个有歧义的任务", "events": [
                {"problem": "需求描述含糊、验收标准不清,干系人各说各话", "competency": "collaboration_quality"},
                {"problem": "临近 deadline 才发现关键信息缺失,需边补边交付", "competency": "decision_quality"},
            ]},
            {"title": "处理一次线上问题", "events": [
                {"problem": "线上出现异常,影响面不明,需要快速判断严重程度并处置", "competency": "decision_quality"},
                {"problem": "问题涉及多个团队,需要协调各方一起定位", "competency": "collaboration_quality"},
            ]},
            {"title": "质量与效率的权衡", "events": [
                {"problem": "既要按时交付又要保证质量,资源却不够", "competency": "throughput"},
                {"problem": "交付后需复盘并沉淀,避免同类问题再发生", "competency": "quality"},
            ]},
        ],
    },
}

# 处置结果分层:阈值 → (结论, 处置方式描述)。按能力指标确定性判定,可解释。
_TIERS: List[Tuple[float, str, str]] = [
    (0.78, "妥善解决", "快速定位根因,给出止血+根治双轨方案并推动落地"),
    (0.62, "基本解决", "方向正确、按时交付,但留有少量待优化项"),
    (0.48, "打了折扣", "先临时绕过保交付,根因未彻底解决、埋下隐患"),
    (0.0, "处理欠佳", "反应偏慢或方案单一,需升级求助 / 事后返工"),
]


# 注册表岗位 role_id → 场景包(精确映射优先,避免 JD 关键词误判,如数据工程 JD 里也含"分析/机器学习")
_ROLE_ID_MAP: Dict[str, str] = {
    "data_engineer": "data_engineer",
    "ml_engineer": "algorithm",
    "biostatistician": "biostatistician",
    "accountant_auditor": "accountant",
    "kyb_compliance": "compliance",
    "talent_analyst_en": "analyst",
    "erp_fin_ops": "erp",
    "crm_ops": "crm",
}


def _pick(role: Dict[str, Any], role_key: str = "") -> str:
    # 1) 注册表岗位精确映射(最可靠)
    rk = (role_key or role.get("role_id") or "").strip()
    if rk in _ROLE_ID_MAP:
        return _ROLE_ID_MAP[rk]
    if rk in _PACKS:
        return rk
    # 2) 关键词回退:先判专业域,再判"数据工程"强信号,最后才是泛化的分析/数据
    blob = (str(role.get("title", "")) + " " + str(role.get("summary", "")) + " "
            + " ".join(role.get("must_have", []) or [])).lower()
    if any(k in blob for k in ["生物统计", "临床", "队列", "流行病", "biostat", "epidemi", "framingham", "randomiz"]):
        return "biostatistician"
    if any(k in blob for k in ["会计", "记账", "审计", "对账", "出纳", "关账", "凭证", "accountant", "bookkeep", "audit", "ledger"]):
        return "accountant"
    if any(k in blob for k in ["合规", "风控", "反洗钱", "尽职调查", "受益所有人", "kyb", "kyc", "aml", "compliance", "sanction"]):
        return "compliance"
    if any(k in blob for k in ["crm", "客户关系", "线索", "会展", "市场运营", "销售运营", "lead", "campaign"]):
        return "crm"
    if any(k in blob for k in ["erp", "应付", "关账", "报销", "ap ", "供应链", "进销存", "采购"]):
        return "erp"
    if any(k in blob for k in ["etl", "数仓", "数据工程", "数据管道", "data pipeline", "warehouse", "airflow"]):
        return "data_engineer"
    if any(k in blob for k in ["算法", "模型", "机器学习", "ml", "machine", "推荐", "cv", "nlp", "深度学习"]):
        return "algorithm"
    if any(k in blob for k in ["数据分析", "分析师", "analyst", "增长", "bi", "运营分析"]):
        return "analyst"
    if any(k in blob for k in ["数据", "data", "engineer", "工程"]):
        return "data_engineer"
    return "generic"


def _outcome(v: float) -> Tuple[str, str]:
    for th, label, how in _TIERS:
        if v >= th:
            return label, how
    return _TIERS[-1][1], _TIERS[-1][2]


def build_scenario(role: Dict[str, Any], metrics: Dict[str, float],
                   jitter: Callable[[str, int, str], float], cid: str,
                   role_key: str = "") -> Dict[str, Any]:
    """按岗位选取真实工单,逐个现实业务问题确定性判定处置结果。

    role_key:注册表岗位 id(如 data_engineer/accountant_auditor),优先用于精确选包。
    参数 metrics 需含 4 项证据派生能力指标(throughput/quality/collaboration_quality/decision_quality);
    真沙盒模式下应传入确定性启发式指标(heur_metrics),使叙事层与打分方式解耦。

    返回:{scenario, tasks[], timeline[], incidents{}, scenario_mean}
    """
    key = _pick(role, role_key)
    pack = _PACKS.get(key, _PACKS["generic"])
    task_list = list(pack["tasks"])
    tasks_out: List[Dict[str, Any]] = []
    timeline: List[Dict[str, Any]] = []
    step = 0
    total = resolved = escalated = 0
    all_scores: List[float] = []
    for ti, task in enumerate(task_list):
        ev_out: List[Dict[str, Any]] = []
        for ei, ev in enumerate(task["events"]):
            comp = ev["competency"]
            base = float(metrics.get(comp, 0.6))
            v = max(0.0, min(1.0, base + jitter(cid, 900 + ti * 10 + ei, comp)))
            label, how = _outcome(v)
            total += 1
            all_scores.append(v)
            if label in ("妥善解决", "基本解决"):
                resolved += 1
            if label == "处理欠佳":
                escalated += 1
            ev_out.append({"problem": ev["problem"], "competency": comp,
                           "score": round(v, 3), "outcome": label, "handling": how})
            timeline.append({"step": step, "phase": task["title"],
                             "action": f"遇到:{ev['problem']}｜处置:{how}",
                             "observation": f"{label}({comp}≈{round(v, 2)})"})
            step += 1
        ts = round(sum(e["score"] for e in ev_out) / len(ev_out), 3) if ev_out else 0.0
        verdict = "胜任" if ts >= 0.7 else ("基本胜任" if ts >= 0.55 else "有风险")
        tasks_out.append({"title": task["title"], "events": ev_out,
                          "task_score": ts, "verdict": verdict})
    incidents = {
        "total": total, "resolved": resolved, "escalated": escalated,
        "task_pass_rate": round(sum(1 for t in tasks_out if t["task_score"] >= 0.55)
                                / max(1, len(tasks_out)), 2),
    }
    return {
        "scenario": pack["label"], "tasks": tasks_out, "timeline": timeline,
        "incidents": incidents,
        "scenario_mean": round(sum(all_scores) / len(all_scores), 3) if all_scores else 0.0,
    }
