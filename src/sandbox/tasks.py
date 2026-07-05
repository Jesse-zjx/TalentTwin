"""虚拟业务任务库:由岗位画像派生贴近真实工作的沙盒任务。"""

from __future__ import annotations

from typing import Any, Dict

from ..schemas import SandboxTask

_DEFAULT_METRICS = ["throughput", "quality", "collaboration_quality", "decision_quality"]

# 任务模板(按岗位关键词选择)。后续可由企业自定义场景扩充。
_TEMPLATES = [
    (["数据", "data", "分析", "etl", "清洗"],
     "data_ops",
     "模拟一周数据工程值班",
     "接收脏数据与口径变更工单,做清洗/校验/分析,在部分信息下做并justify决策,"
     "与模拟同事协调字段口径,产出可复核结果。"),
    (["算法", "ml", "模型", "ai", "research"],
     "ml_iter",
     "模拟一次模型迭代冲刺",
     "在给定指标下做特征/模型迭代,设计验证实验,权衡精度与成本,向团队同步进展与风险。"),
]


def build_task(role: Dict[str, Any]) -> Dict[str, Any]:
    title = (role or {}).get("title", "the role")
    blob = (title + " " + (role or {}).get("summary", "")).lower()
    chosen = _TEMPLATES[0]
    for kws, tid, ttl, desc in _TEMPLATES:
        if any(k in blob for k in kws):
            chosen = (kws, tid, ttl, desc)
            break
    _, tid, ttl, desc = chosen
    return SandboxTask(
        task_id=f"task_{tid}",
        title=f"{ttl} —— {title}",
        description=desc,
        success_metrics=list(_DEFAULT_METRICS),
        max_steps=8,
    ).model_dump()
