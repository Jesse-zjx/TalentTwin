"""岗位注册表 —— 把系统从"单个数据分析岗 demo"扩展成**多岗位平台**(KDD 7.1 多样 / 7.2 泛化)。

每个岗位声明:JD 文件 + 能力域 + **它对应的数字分身沙盒绑定**(method + 具体 benchmark/dataset)。
沙盒绑定直接复用已跑通的真沙盒:
  - real_data(Job-Bench):分身真写 Python → code_exec 真跑 → 数值对已核验标答
      · biostatistician  → framingham(临床生物统计)
      · accountant_auditor → accounting(记账对账)
  - real(SOP-Bench):分身在真实业务任务上调用 mock 工具做决策 → 对 ground-truth 逐条比对
      · kyb_compliance   → know_your_business(合规风控)
  - sim/mock:无外部 benchmark 的岗位(数据/算法工程师),用 LLM 模拟或确定性适配度

这体现"同一套四阶段 Agent + 沙盒机制"能适配不同岗位,而非为单一数据集写死。
数据集缺失时沙盒各自优雅回退(见 real_task/data_task),不会伪造分数。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_JD_DIR = os.path.join(_ROOT, "data", "jds")


@dataclass
class RoleDef:
    role_id: str
    title: str
    jd_file: str
    domain: str = "job_competency"
    # 沙盒绑定:method ∈ {mock, sim, real, real_data};real→sop,real_data→dataset
    sandbox_method: str = "sim"
    dataset: Optional[str] = None          # real_data 的 job_bench_dataset
    sop: Optional[str] = None              # real 的 sop_bench_name
    source: str = "self"                   # 任务/沙盒数据来源标注(诚实披露)
    blurb: str = ""

    def jd_path(self) -> str:
        return os.path.join(_JD_DIR, self.jd_file)

    def load_jd(self) -> str:
        p = self.jd_path()
        return open(p, encoding="utf-8").read() if os.path.isfile(p) else ""


# 顺序即展示顺序;前两个是无外部 benchmark 的岗位,其余绑定真沙盒
ROLES: Dict[str, RoleDef] = {
    "data_engineer": RoleDef(
        "data_engineer", "数据工程师", "data_engineer.md",
        sandbox_method="real_data", dataset="accounting", source="Job-Bench",
        blurb="多源数据清洗/ETL/质量治理(分身真写 Python 处理表格数据、对已核验标答判分)"),
    "ml_engineer": RoleDef(
        "ml_engineer", "算法工程师", "ml_engineer.md",
        sandbox_method="sim", source="self",
        blurb="机器学习/模型迭代/实验设计"),
    "biostatistician": RoleDef(
        "biostatistician", "生物统计师", "biostatistician.md",
        sandbox_method="real_data", dataset="framingham", source="Job-Bench",
        blurb="临床队列数据的资格人群/事件率/分层统计"),
    "accountant_auditor": RoleDef(
        "accountant_auditor", "会计/审计员", "accountant_auditor.md",
        sandbox_method="real_data", dataset="accounting", source="Job-Bench",
        blurb="银行流水对账/金额聚合/期末余额"),
    "kyb_compliance": RoleDef(
        "kyb_compliance", "合规/风控分析师", "kyb_compliance.md",
        sandbox_method="real", sop="know_your_business", source="SOP-Bench",
        blurb="按 SOP 多步核验企业实体的合规与风险"),
    "talent_analyst_en": RoleDef(
        "talent_analyst_en", "Talent Analyst (EN)", "talent_analyst_en.md",
        sandbox_method="sim", source="JobResQA",
        blurb="英文岗:用真实结构简历做同语言初筛(避免跨语言错配误导)"),
    # GDPevo(Apache-2.0):真实企业多表任务 —— 分身真写 Python 产出结构化答案,上游 rubric 加权判分
    "erp_fin_ops": RoleDef(
        "erp_fin_ops", "ERP 财务运营(费用关账)", "erp_fin_ops.md",
        sandbox_method="gdpevo", dataset="erp_expense_close", source="GDPevo",
        blurb="企业报销到应付(AP)关账复核:跨表核对 claims/bills/payments 定关账状态"),
    "crm_ops": RoleDef(
        "crm_ops", "CRM 运营(线索交接)", "crm_ops.md",
        sandbox_method="gdpevo", dataset="crm_lead_capture", source="GDPevo",
        blurb="会后 CRM 交接审计:核对赞助商状态/收入、识别合格线索、给出跟进与动作计数"),
}


def get_role(role_id: str) -> Optional[RoleDef]:
    return ROLES.get(role_id)


def list_roles() -> List[RoleDef]:
    return list(ROLES.values())


def apply_role_sandbox(settings: Any, role: RoleDef) -> Any:
    """把岗位的沙盒绑定写进 settings(供 run_sandbox 读取)。返回同一 settings 便于链式。

    只改沙盒选择字段,不改其它;缺失数据集时下层真沙盒会自动回退,故此处不做存在性判断。
    """
    settings.sandbox_method = role.sandbox_method or ""
    settings.scenario_role = role.role_id or ""   # 场景化叙事按注册表岗位精确选包(避免 JD 关键词误判)
    if role.sandbox_method == "gdpevo":
        if role.dataset:
            settings.gdpevo_task = role.dataset   # GDPevo:dataset 字段承载具体任务名
    elif role.dataset:
        settings.job_bench_dataset = role.dataset
    if role.sop:
        settings.sop_bench_name = role.sop
    return settings
