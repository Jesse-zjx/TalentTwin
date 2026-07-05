"""TalentTwin —— KDD Cup 2026 Creative Track(Data Agents for Complex Data Analysis)。

一个把复杂数据分析作为核心能力的 Data Agent,应用于真实招聘场景:
- orchestrator     : 四阶段 Agent 主循环(感知→规划→行动→验证→自纠)
- pipeline         : profiling/matching/planner/interviewer/adaptive/voice/scorer/verifier/reporter/data_analyst/analytics/hr_screen
- sandbox          : 数字分身批量业务任务模拟 + 一致性
- tools            : code_exec(execute_python 沙盒)/ retrieval(RAG)/ docparse
- domains          : job_competency(5 维框架)/ hr_culture(HR 面)
- recruitment      : 招聘工作流 / 简历流转(ATS)
- web              : 看板 + 简历流转 + 候选人门户
- eval             : baseline / 消融 / 失败案例
"""

__all__ = ["config", "schemas", "llm", "orchestrator"]
__version__ = "1.0.0"
