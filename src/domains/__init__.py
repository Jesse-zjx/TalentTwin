"""能力域可插拔(framework §4)。通过 AI_INTERVIEWER_DOMAIN 切换。"""

from __future__ import annotations

from ..schemas import CompetencyModel


def get_competency(domain: str) -> CompetencyModel:
    """按域返回胜任力模型。当前实现：job_competency(数据处理岗)。"""
    if domain == "job_competency":
        from .job_competency import build_competency
        return build_competency()
    raise ValueError(f"未知能力域: {domain}（当前仅支持 job_competency）")
