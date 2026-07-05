"""HR 面胜任力模型:价值观与职业动机(技术面之外单独评估)——葛韩杰方案。

技术面只评 5 个能力维度;HR 面补充评估求职动机、职业规划、工作价值观,
用于文化匹配与长期适配判断。
"""

from __future__ import annotations

from ..schemas import CompetencyModel, Dimension

_DIMS = [
    Dimension(name="求职动机", description="为何选择该岗位/公司,动机是否真实、可持续。",
              sub_indicators=["兴趣匹配", "成长诉求", "稳定性"], max_score=5, weight=0.4,
              scale_anchors={1: "动机模糊/纯薪资", 3: "动机合理", 5: "动机清晰且与岗位高度契合"}),
    Dimension(name="职业规划", description="对职业方向的思考与岗位的一致性。",
              sub_indicators=["方向清晰", "与岗位一致", "可行"], max_score=5, weight=0.3,
              scale_anchors={1: "无规划", 3: "有大致方向", 5: "规划清晰且与岗位一致"}),
    Dimension(name="工作价值观", description="责任、诚信、协作等与团队文化的契合度。",
              sub_indicators=["责任", "诚信", "团队"], max_score=5, weight=0.3,
              scale_anchors={1: "与团队文化冲突", 3: "基本契合", 5: "高度契合且能正向影响"}),
]


def build_hr_model() -> CompetencyModel:
    return CompetencyModel(role="HR面·价值观与动机", scenario="文化匹配与长期适配评估",
                           dimensions=_DIMS)
