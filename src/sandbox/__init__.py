"""数字分身沙盒:从面试记录构建候选人分身,在虚拟业务任务上批量模拟评估适配度。"""

from .tasks import build_task
from .sandbox import run_sandbox, summarize_cohort_sandbox
from .digital_twin import build_twin

__all__ = ["build_task", "run_sandbox", "summarize_cohort_sandbox", "build_twin"]
