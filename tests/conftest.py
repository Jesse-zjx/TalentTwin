"""pytest 全局前置 + 共享夹具/常量。

关键:即使 .env 把运行模式设成 live(真实 LLM),测试套件仍必须离线、稳定、可复现,
故在**任何 src 模块被导入之前**(conftest 最先被 pytest 加载)硬置为 mock。
"""

import os
import tempfile

os.environ["AI_INTERVIEWER_MODE"] = "mock"   # 硬覆盖:不受 .env(可能为 live)影响
os.environ["INTERVIEW_LLM"] = "0"            # 面试提问走确定性模板,测试不触网
# 测试隔离:让 web 服务的持久化落到临时文件,避免 TestClient 造出的测试候选人污染演示用 data/demo_state.json
os.environ.setdefault("DEMO_STATE_PATH",
                      os.path.join(tempfile.gettempdir(), "ai_interviewer_test_demo_state.json"))
# 每次会话开始清掉上次的临时状态,保证测试从 golden 干净自举
try:
    _p = os.environ["DEMO_STATE_PATH"]
    if os.path.exists(_p):
        os.remove(_p)
except OSError:
    pass

import pytest  # noqa: E402

from src.config import load_settings  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

# 造假者(夸大资历、缺乏可核验细节)的脚本化台词:用于验证"核验/自纠 → 转人工复核"链路
FAB_SCRIPT = [
    "当时我主导了公司 PB 级数据平台的质量治理,我有 5 年大规模数据治理经验,把缺失率从 8% 降到 0.3%。",
    "面对脏数据我会先做全量分布画像定位根因,我带领过 10 人团队解决过很多次。",
    "我和你一起看下接口契约,先统一命名规范再加自动校验。",
    "我精通 Python、pandas、SQL 以及 Spark 等分布式框架,做过实时数据管道。",
    "重复枯燥的任务我会自动化并设质量目标,长期稳定。",
    "数据异常我会第一时间同步影响范围和根因,推动跨团队透明协作。",
]


def resume(cid: str) -> str:
    """读取候选人简历原文(data/candidates/{cid}_resume.md)。"""
    with open(os.path.join(DATA, "candidates", f"{cid}_resume.md"), encoding="utf-8") as f:
        return f.read()


@pytest.fixture
def mock_settings():
    """全新的 mock 配置(函数级:允许各测试独立改消融开关而互不影响)。"""
    return load_settings()


@pytest.fixture
def jd_text() -> str:
    with open(os.path.join(DATA, "jds", "data_engineer.md"), encoding="utf-8") as f:
        return f.read()


@pytest.fixture
def cohort_csv() -> str:
    return os.path.join(DATA, "cohort_history.csv")
