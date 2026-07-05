"""通用技术/数据岗胜任力模型(葛韩杰 5 维框架)。

方法论:面试三问内核(能不能做 / 愿不愿做 / 团队愿不愿合作)→ 5 个一级维度 + 二级指标,
权重 技术30 / 问题解决25 / 学习15 / 沟通15 / Ownership15(技术面),HR 面另评价值观/动机。

KDD 场景载体:数据分析/数据处理/算法岗——与"Data Agent for Complex Data Analysis"主题一致。
该模型可泛化(非硬编码单一数据集):企业可上传自定义 JD/场景,domain 一键切换。
权重由 AHP 成对比较矩阵推出(矩阵由目标权重比值构造,一致性 CR≈0)。
"""

from __future__ import annotations

from ..schemas import CompetencyModel, Dimension

ROLE = "技术/数据岗(通用)"
SCENARIO = (
    "面向数据分析/数据处理/算法研发类岗位:候选人需在多源数据(表格/日志/文档)上完成"
    "清洗、分析、建模与决策支持,工作含大量细致、对准确性要求高、需跨团队协作的任务。"
)

# 一级维度(顺序与 AHP 矩阵一致):技术 / 问题解决 / 学习 / 沟通 / Ownership
_DIMENSIONS = [
    Dimension(
        name="技术能力",
        description="完成岗位工作的专业能力:专业基础、技术深度、工程实践、项目经验与成果。",
        psychology_basis="任务绩效(Campbell);工作样本效度高于多数测评。",
        sub_indicators=["专业基础知识", "技术深度", "工程实践能力", "项目经验与成果"],
        max_score=100, weight=0.30,
        scale_anchors={
            1: "缺乏必要工具/基础。", 2: "了解基础,需大量指导。",
            3: "能独立完成常规任务。", 4: "熟练,能搭建可复用、可测试的方案。",
            5: "工程化强,引入最佳实践,有标志性成果。",
        },
    ),
    Dimension(
        name="问题解决能力",
        description="分析、拆解、解决复杂问题:问题分析、系统性思维、方案设计、权衡决策。",
        psychology_basis="一般认知能力 GMA——最强单一绩效预测因子(Schmidt & Hunter, 1998)。",
        sub_indicators=["问题分析能力", "系统性思维能力", "方案设计能力", "权衡决策能力"],
        max_score=100, weight=0.25,
        scale_anchors={
            1: "无法定位问题,依赖他人。", 2: "能描述现象但难分析原因。",
            3: "能定位常见问题并直接修复。", 4: "系统拆解根因,比较多方案并说明取舍。",
            5: "对复杂/模糊问题给出有创造性且可验证的路径。",
        },
    ),
    Dimension(
        name="学习与成长能力",
        description="成长潜力与适应能力:学习速度、学习方法、自驱力、知识迁移(举一反三)。",
        psychology_basis="Learning Agility;经验开放性(Big Five Openness)。",
        sub_indicators=["学习速度", "学习方法", "自驱力", "知识迁移能力"],
        max_score=100, weight=0.15,
        scale_anchors={
            1: "学习被动且慢。", 2: "能学但需推动。", 3: "可自主学习常规新知识。",
            4: "学得快、有方法,能迁移到新场景。", 5: "极强自驱,快速吃透并反哺团队。",
        },
    ),
    Dimension(
        name="沟通与协作能力",
        description="信息传递与团队合作:结构化表达、倾听理解、协作、冲突处理。",
        psychology_basis="Big Five 宜人性 + 情境绩效(Borman & Motowidlo)。",
        sub_indicators=["结构化表达能力", "倾听与理解能力", "协作能力", "冲突处理能力"],
        max_score=100, weight=0.15,
        scale_anchors={
            1: "表达混乱,少沟通。", 2: "被动回应。", 3: "能完成必要沟通与交接。",
            4: "结构化表达,主动对齐口径、上报风险。", 5: "推动跨方共识,建立透明沟通机制。",
        },
    ),
    Dimension(
        name="Ownership(执行力与责任感)",
        description="推动落地并对结果负责:主动性、责任感、结果导向、抗压、推动落地。",
        psychology_basis="尽责性(Barrick & Mount, 1991)+ Grit(Duckworth, 2007)。",
        sub_indicators=["主动性", "责任感", "结果导向", "抗压能力", "推动落地能力"],
        max_score=100, weight=0.15,
        scale_anchors={
            1: "遇阻即停,不担责。", 2: "需频繁督促。", 3: "可稳定完成份内事。",
            4: "主动补位,对结果负责,抗压稳定。", 5: "强力推动落地,带动他人,长期稳定。",
        },
    ),
]

# AHP 成对比较矩阵(由目标权重 0.30/0.25/0.15/0.15/0.15 的比值构造,理论 CR≈0)
_w = [0.30, 0.25, 0.15, 0.15, 0.15]
_AHP_MATRIX = [[round(_w[i] / _w[j], 6) for j in range(5)] for i in range(5)]


def build_competency() -> CompetencyModel:
    return CompetencyModel(
        role=ROLE, scenario=SCENARIO, dimensions=_DIMENSIONS, ahp_matrix=_AHP_MATRIX,
    )
