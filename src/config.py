"""全局配置:双端点 LLM、运行模式、消融开关、沙盒、招聘流程参数。

- 成本/可靠:LLM 小模型 + 确定性回退;mock 模式零网络。
- 可用:评估各阶段/消融开关可配置;低部署门槛(env 覆盖)。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# sii 校园代理上的 DeepSeek-V3.2(OpenAI 兼容端点,已鉴权,api_key 占位)
DEFAULT_DEEPSEEK_BASE_URL = (
    "https://ai-notebook-inspire.sii.edu.cn/"
    "ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6/"
    "project-b795c114-135a-40db-b3d0-19b60f25237b/"
    "user-543feed4-0be2-4972-8987-a324af06c93f/"
    "vscode/4ff709dd-915e-4392-8a69-12c61dc95edb/"
    "ae01f99f-3457-4c25-a7ce-ed967ad2ff02/proxy/8055/v1"
)
DEFAULT_MODEL = "deepseek"


def _load_dotenv() -> None:
    """极简 .env 加载(无第三方依赖):把项目根/cwd 的 .env 注入环境变量(不覆盖已存在的)。"""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in (os.path.join(os.getcwd(), ".env"), os.path.join(here, ".env")):
        if not os.path.exists(p):
            continue
        try:
            for line in open(p, encoding="utf-8"):
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
        except OSError:
            pass


_load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "y"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    try:
        return float(raw) if raw is not None else default
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw is not None else default
    except (TypeError, ValueError):
        return default


@dataclass
class LLMEndpoint:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout: float = 120.0


@dataclass
class Settings:
    # 运行模式:mock | deepseek
    mode: str = field(default_factory=lambda: os.getenv("AI_INTERVIEWER_MODE", "mock"))
    domain: str = field(default_factory=lambda: os.getenv("AI_INTERVIEWER_DOMAIN", "job_competency"))

    # 成本分层(7.5:不靠"更贵模型"堆分):两档端点各司其职,可配不同模型省成本——
    #   judge  = 强模型:打分(LLM-as-Judge)/核验/叙述等对质量敏感的任务(JUDGE_MODEL / LLM_MODEL)。
    #   policy = 便宜模型:出题规划、实时面试提问、候选人模拟、报告追问等探索性/轻任务(POLICY_MODEL)。
    # 二者默认同源(便于零配置起步);把 POLICY_MODEL 设成更小的模型即可显著降本而基本不损质量。
    # 端点配置优先级:通用 LLM_*(推荐)→ 兼容旧的 DEEPSEEK_* → 内置默认。
    judge: LLMEndpoint = field(default_factory=lambda: LLMEndpoint(
        base_url=os.getenv("LLM_BASE_URL", os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL)),
        model=os.getenv("LLM_MODEL", os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL)),
        api_key=os.getenv("LLM_API_KEY", os.getenv("DEEPSEEK_API_KEY", "EMPTY")),
        temperature=_env_float("JUDGE_TEMPERATURE", 0.0),
        max_tokens=_env_int("JUDGE_MAX_TOKENS", 2048),
        timeout=_env_float("LLM_TIMEOUT", 120.0),
    ))
    policy: LLMEndpoint = field(default_factory=lambda: LLMEndpoint(
        base_url=os.getenv("POLICY_BASE_URL", os.getenv("LLM_BASE_URL", os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL))),
        model=os.getenv("POLICY_MODEL", os.getenv("LLM_MODEL", os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL))),
        api_key=os.getenv("LLM_API_KEY", os.getenv("DEEPSEEK_API_KEY", "EMPTY")),
        temperature=_env_float("POLICY_TEMPERATURE", 0.6),
        max_tokens=_env_int("POLICY_MAX_TOKENS", 1024),
        timeout=_env_float("LLM_TIMEOUT", 120.0),
    ))

    # 消融开关(7.4 评测隔离)
    enable_adaptive: bool = field(default_factory=lambda: _env_bool("ENABLE_ADAPTIVE", True))
    enable_consistency: bool = field(default_factory=lambda: _env_bool("ENABLE_CONSISTENCY", True))
    enable_history_calibration: bool = field(default_factory=lambda: _env_bool("ENABLE_HISTORY_CALIBRATION", True))
    enable_sandbox: bool = field(default_factory=lambda: _env_bool("ENABLE_SANDBOX", True))
    enable_voice: bool = field(default_factory=lambda: _env_bool("ENABLE_VOICE", True))
    enable_hr_screen: bool = field(default_factory=lambda: _env_bool("ENABLE_HR_SCREEN", True))

    # 检索重排:""=仅 BM25(默认,零依赖);"st"=在 BM25 首选之上加本地 sentence-transformers
    # 向量重排(需已安装该库,否则自动回退 BM25),缓解同义/改写导致的漏检。
    retrieval_rerank: str = field(default_factory=lambda: os.getenv("RETRIEVAL_RERANK", "").strip().lower())
    retrieval_rerank_model: str = field(default_factory=lambda: os.getenv(
        "RETRIEVAL_RERANK_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))

    # 面试 / 匹配 参数
    match_gate_threshold: float = field(default_factory=lambda: _env_float("MATCH_GATE_THRESHOLD", 0.35))
    interview_max_turns: int = field(default_factory=lambda: _env_int("INTERVIEW_MAX_TURNS", 6))
    # 实时候选人面试用真实大模型生成提问/过渡(更自然、不雷同)。
    # 默认:非 mock 自动开;mock 下需显式 INTERVIEW_LLM=1(且配置了 LLM_API_KEY)才开,
    # 以此保证测试/种子数据仍零网络可复现(种子模拟走确定性模板,不受影响)。
    interview_llm: bool = field(default_factory=lambda: _env_bool(
        "INTERVIEW_LLM", os.getenv("AI_INTERVIEWER_MODE", "mock").strip().lower() != "mock"))
    # 实时面试提问/过渡的单次 LLM 超时(秒):端点慢/挂时快速回退自然模板,避免冻结候选人聊天。
    interview_llm_timeout: float = field(default_factory=lambda: _env_float("INTERVIEW_LLM_TIMEOUT", 30.0))
    sandbox_runs: int = field(default_factory=lambda: _env_int("SANDBOX_RUNS", 8))  # 大数定律并行次数

    # 数字分身沙盒打分方式:
    #   mock = 面试证据派生的确定性适配度(零网络,默认,可复现)
    #   sim  = LLM 基于分身画像模拟任务表现(需真实模型)
    #   real = 真沙盒(SOP 家族):分身在真实业务任务(SOP-Bench)上调用 mock 工具做决策,
    #          产出与 ground-truth 逐条比对 → 客观 Task Success Rate(需真实模型 + 数据集)
    #   real_data = 真沙盒(数据家族):分身对真实数据集(Job-Bench framingham)真写 Python,
    #          经 code_exec 隔离执行 → 数值答案与已核验标答按容差比对 → 客观正确率(需真实模型 + 数据集)
    sandbox_method: str = field(default_factory=lambda: os.getenv("SANDBOX_METHOD", "").strip().lower())
    # SOP-Bench 数据集根目录(各 benchmark 的 sop.txt/tools.py/toolspecs.json/test_set_*.csv)。
    # 独立许可(CC-BY-NC),按路径引用不入库;缺失时 real 自动回退 mock/sim。
    sop_bench_path: str = field(default_factory=lambda: os.getenv(
        "SOP_BENCH_PATH", "repos/SOP-Bench/src/amazon_sop_bench/benchmarks/data"))
    sop_bench_name: str = field(default_factory=lambda: os.getenv("SOP_BENCH_NAME", "know_your_business"))
    # Job-Bench 数据分析任务(method=real_data):真实数据集,分身写 Python → code_exec 真跑 → 数值对标答
    job_bench_path: str = field(default_factory=lambda: os.getenv(
        "JOB_BENCH_PATH", "repos/huggingface/job-bench/dataset"))
    # 数据集选择(见 data_task._DATASETS):framingham(临床生物统计)/ accounting(记账对账)
    job_bench_dataset: str = field(default_factory=lambda: os.getenv("JOB_BENCH_DATASET", "framingham"))
    # 泛化:外部 JSON 追加/覆盖数据集与任务(新数据集无需改代码;缺省读 <repo>/data/job_bench_tasks.json)
    job_bench_tasks_json: str = field(default_factory=lambda: os.getenv("JOB_BENCH_TASKS_JSON", ""))
    # JobResQA 简历/JD 源(CC BY-SA 2.0,合成+匿名):真实结构简历 + 配对 JD + QA 标准答案。
    # 用于:realistic 简历输入 + 用 QA 标答**客观核验**我方"读简历"的保真度(反造假他证)。按路径引用不入库,缺失即跳过。
    jobresqa_path: str = field(default_factory=lambda: os.getenv(
        "JOBRESQA_PATH", "repos/jobresqa-benchmark/data"))
    jobresqa_lang: str = field(default_factory=lambda: os.getenv("JOBRESQA_LANG", "en"))
    # 数据沙盒自纠:代码执行报错时,把报错回喂重写的最大次数(0=不自纠)
    real_data_max_retries: int = field(default_factory=lambda: _env_int("REAL_DATA_MAX_RETRIES", 1))
    real_sandbox_cases: int = field(default_factory=lambda: _env_int("REAL_SANDBOX_CASES", 6))
    real_sandbox_max_tool_calls: int = field(default_factory=lambda: _env_int("REAL_SANDBOX_MAX_TOOL_CALLS", 12))

    # 隐私(7.5):把 PII(email/电话/身份证/银行卡)在**外送 LLM 前**掩码;本地保留原文供 HR/检索。
    pii_masking: bool = field(default_factory=lambda: _env_bool("PII_MASKING", True))

    # 沙盒(execute_python)
    sandbox_timeout_sec: float = field(default_factory=lambda: _env_float("SANDBOX_TIMEOUT", 20.0))
    verify_rel_tol: float = 1e-3
    verify_abs_tol: float = 1e-6
    confidence_review_threshold: float = field(default_factory=lambda: _env_float("CONFIDENCE_REVIEW_THRESHOLD", 0.55))
    # 仓库根:沙盒按相对路径解析数据集时的基准目录
    repo_root: str = field(default_factory=lambda: os.getenv("REPO_ROOT", os.getcwd()))

    @property
    def is_mock(self) -> bool:
        return self.mode.strip().lower() == "mock"

    @property
    def has_llm_key(self) -> bool:
        """是否配置了可用的真实 LLM 密钥(用于允许 mock 下的实时面试仍调用真模型)。"""
        k = (self.policy.api_key or "").strip()
        return bool(k) and k.upper() != "EMPTY"


def load_settings() -> Settings:
    return Settings()
