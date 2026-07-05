"""核心数据模型(pydantic v2)——全系统跨模块契约。

设计原则(对齐 KDD Cup 2026 Creative Track 评分):
- 多数据源(7.1):简历(文档)、JD(文档)、胜任力量规(知识库)、面试转写(日志)、
  历史录用表(CSV/表格)、沙盒模拟轨迹(日志)统一建模。
- 可观测(7.6):AgentStep / TraceEvent 暴露"感知→规划→行动→验证→自纠"全过程。
- 可解释可验证(7.3):每个分数带转写证据;每个工具调用带交叉核验结论。

注:本文件保留后处理子系统已稳定的全部结构(scorer/verifier/reporter/data_analyst
依赖),并新增四阶段、数字分身沙盒、招聘工作流(简历流转)所需结构。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# =========================================================================== #
# 一、能力量规(知识库数据源)
# =========================================================================== #
class Dimension(BaseModel):
    """单个评估维度 + 行为锚点(BARS) + 二级指标。"""

    name: str
    description: str
    psychology_basis: str = ""
    sub_indicators: List[str] = Field(default_factory=list)  # 二级指标(葛韩杰 18 项)
    scale_anchors: Dict[int, str] = Field(default_factory=dict)
    max_score: int = 5
    weight: Optional[float] = None      # 一级维度权重(可由 AHP 推出)


class CompetencyModel(BaseModel):
    """岗位胜任力模型(评分量规)。可按域/企业自定义场景替换。"""

    role: str
    scenario: str = ""
    dimensions: List[Dimension]
    ahp_matrix: Optional[List[List[float]]] = None

    def dimension_names(self) -> List[str]:
        return [d.name for d in self.dimensions]


# =========================================================================== #
# 二、岗位与候选人画像(阶段1:画像生成 — 多源数据理解)
# =========================================================================== #
class AnalysisSpec(BaseModel):
    """意图解析(intake):自然语言分析目标 → 结构化分析规格(感知阶段起点)。

    KDD「复杂数据分析」:Agent 先把 NL 目标蒸馏成可执行规格(分析目标/目标维度/
    数据源/约束/成功判据),再据此动态规划后续步骤。
    """

    objective: str                                  # 原始自然语言目标
    goal: str = ""                                  # 提炼后的分析目标
    target_dimensions: List[str] = Field(default_factory=list)   # 要评估的能力维度
    data_sources: List[str] = Field(default_factory=list)        # 识别到的多源数据
    constraints: List[str] = Field(default_factory=list)         # 约束(公平/可解释/可验证/成本)
    success_criteria: str = ""                      # 成功判据


class RoleSpec(BaseModel):
    """结构化岗位画像(JD 解析产出)。自由文本字段供模糊匹配/自适应分解。"""

    role_id: str
    title: str
    summary: str = ""
    must_have: List[str] = Field(default_factory=list)
    nice_to_have: List[str] = Field(default_factory=list)
    seniority: str = ""
    work_mode: Dict[str, Any] = Field(default_factory=dict)
    team_context: str = ""
    target_dimensions: List[str] = Field(default_factory=list)
    source: str = "recruiter_input"


class TraitSignal(BaseModel):
    """证据支撑的隐性特质(沟通风格/协作/责任心/学习敏捷/风险信号)。"""

    trait_id: str
    value: str
    confidence: float = 0.0
    polarity: str = "neutral"          # positive|neutral|risk
    evidence: List[Dict[str, str]] = Field(default_factory=list)
    inferred_from: str = "resume"      # resume|interview|fusion


class CandidateProfile(BaseModel):
    candidate_id: str
    name: str = ""
    summary: str = ""
    skills: List[str] = Field(default_factory=list)
    experiences: List[str] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    gaps: List[str] = Field(default_factory=list)
    documents: List[str] = Field(default_factory=list)     # 原始文档(RAG 语料)
    basic_info: Dict[str, Any] = Field(default_factory=dict)  # 基本信息(邮箱/电话等)
    achievements: List[str] = Field(default_factory=list)    # 成果证明(获奖/专利/论文)
    traits: List[TraitSignal] = Field(default_factory=list)
    explicit: Dict[str, Any] = Field(default_factory=dict)
    profile_version: str = "v0"


class MatchResult(BaseModel):
    """阶段2:双画像匹配(显性硬需求对照)。"""

    items: List[Dict[str, Any]] = Field(default_factory=list)
    matched: int = 0
    partial: int = 0
    missing: int = 0
    total: int = 0
    coverage: float = 0.0
    similarity: float = 0.0
    passed_gate: bool = False


# =========================================================================== #
# 三、面试规划与对话(阶段3:交互式诱导面试 — 多步推理 + 自适应)
# =========================================================================== #
class Probe(BaseModel):
    dimension: str                     # 主测维度
    intent: str
    scenario_hook: str = ""
    priority: int = 1
    minutes: float = 3.0
    also_covers: List[str] = Field(default_factory=list)  # 一题覆盖的其他维度
    concept: str = ""                  # learn-then-apply:先讲一个新概念再让其应用(测学习能力)
    kind: str = "behavioral"           # behavioral|learn_apply|complex_scenario|collaboration


class InterviewPlan(BaseModel):
    probes: List[Probe] = Field(default_factory=list)
    total_minutes: float = 0.0
    coverage_dimensions: List[str] = Field(default_factory=list)
    emphasis: List[str] = Field(default_factory=list)  # 记忆先验指引:历史普遍薄弱→本场需重点考察的维度


class VoiceSignal(BaseModel):
    """伪多模态:语音转文字后的表层特征(流畅度/停顿/语速)。"""

    turn_index: int
    fluency: float = 1.0
    pauses: int = 0
    filler_ratio: float = 0.0
    words_per_min: float = 0.0


class DialogueTurn(BaseModel):
    index: int
    speaker: str                       # interviewer|candidate|ai_colleague
    text: str
    move: Optional[str] = None
    probe_dimension: Optional[str] = None
    engagement: Optional[str] = None
    voice: Optional[VoiceSignal] = None


class InterviewTranscript(BaseModel):
    candidate_id: str
    scenario: str = ""
    turns: List[DialogueTurn] = Field(default_factory=list)

    def candidate_turns(self) -> List[DialogueTurn]:
        return [t for t in self.turns if t.speaker == "candidate"]

    def interviewer_turns(self) -> List[DialogueTurn]:
        return [t for t in self.turns if t.speaker == "interviewer"]

    def turn_by_index(self, idx: int) -> Optional[DialogueTurn]:
        for t in self.turns:
            if t.index == idx:
                return t
        return None


# =========================================================================== #
# 四、打分 / 核验 / 报告(阶段3.5:证据化评估 + 验证自纠)
# =========================================================================== #
class Evidence(BaseModel):
    turn_index: int
    quote: str
    rationale: str
    grounded: bool = False


class DimensionScore(BaseModel):
    dimension: str
    score: float
    max_score: float = 5.0
    confidence: float = 0.7
    evidence: List[Evidence] = Field(default_factory=list)
    group: str = "core"                # core=基础通用胜任力(计入加权总分);custom=岗位特定 Rubric(单列展示,不入总分)
    description: str = ""              # custom Rubric 的评分说明(便于报告直接展示该维度考察什么)


class VerificationFinding(BaseModel):
    type: str                          # evidence_grounding|answer_leak|rag_consistency|confidence_gate
    severity: str                      # info|warning|critical
    message: str
    dimension: Optional[str] = None
    turn_index: Optional[int] = None
    evidence_snippet: Optional[str] = None


# =========================================================================== #
# 五、数据分析工具与交叉核验(execute_python — 7.3 核心)
# =========================================================================== #
class CodeExecResult(BaseModel):
    ok: bool
    result: Optional[Any] = None
    stdout: str = ""
    stderr: str = ""
    error: str = ""
    timed_out: bool = False
    duration_sec: float = 0.0
    code: str = ""


class CalibrationResult(BaseModel):
    pass_threshold: float
    mean: float
    std: float
    validity_correlation: Optional[float] = None
    n: int
    verified: bool = False
    source: str = "reference"
    discrepancy: Dict[str, Optional[float]] = Field(default_factory=dict)
    tool_exec: Optional[CodeExecResult] = None


class CohortAnalytics(BaseModel):
    ranking: List[Dict[str, Any]] = Field(default_factory=list)
    zscores: Dict[str, float] = Field(default_factory=dict)
    fairness: Dict[str, Any] = Field(default_factory=dict)
    verified: bool = False
    source: str = "reference"
    discrepancy: Dict[str, Optional[float]] = Field(default_factory=dict)
    tool_exec: Optional[CodeExecResult] = None
    sandbox: Dict[str, Any] = Field(default_factory=dict)


# =========================================================================== #
# 六、数字分身沙盒(阶段4:批量业务任务模拟 + 适配度)
# =========================================================================== #
class SandboxTask(BaseModel):
    task_id: str
    title: str
    description: str = ""
    success_metrics: List[str] = Field(default_factory=list)
    max_steps: int = 8


class SandboxInput(BaseModel):
    candidate_id: str
    profile: Dict[str, Any] = Field(default_factory=dict)
    transcript: Dict[str, Any] = Field(default_factory=dict)
    role: Dict[str, Any] = Field(default_factory=dict)
    task: Dict[str, Any] = Field(default_factory=dict)
    interview_overall: Optional[float] = None


class SandboxResult(BaseModel):
    candidate_id: str
    task_id: str
    metrics: Dict[str, float] = Field(default_factory=dict)
    overall: float = 0.0
    runs: int = 1
    timeline: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    consistency_with_interview: Dict[str, Any] = Field(default_factory=dict)
    method: str = "mock"
    notes: List[str] = Field(default_factory=list)
    # 场景化叙事层(scenario-grounded):把"一个迭代会真实遇到的业务问题"显式建模并逐个判处置
    scenario: str = ""
    tasks: List[Dict[str, Any]] = Field(default_factory=list)
    incidents: Dict[str, Any] = Field(default_factory=dict)
    # 分身在沙盒内的具体运行流程(真沙盒:分身写的代码 + code_exec 执行 + 判分;可展示给招聘方看)
    run: Dict[str, Any] = Field(default_factory=dict)


# =========================================================================== #
# 七、决策报告
# =========================================================================== #
class AssessmentReport(BaseModel):
    candidate_id: str
    candidate_name: str = ""
    role: str = ""
    dimension_scores: List[DimensionScore] = Field(default_factory=list)
    total_score: float = 0.0
    max_total: float = 100.0
    recommendation: str = "hold"
    confidence: float = 0.0
    needs_human_review: bool = False
    findings: List[VerificationFinding] = Field(default_factory=list)
    narrative: str = ""
    calibration: Optional[CalibrationResult] = None
    ahp_consistency_ratio: Optional[float] = None
    sandbox: Optional[SandboxResult] = None
    # HR 面(价值观/职业动机)单独评估 —— 葛韩杰方案
    hr_scores: List[DimensionScore] = Field(default_factory=list)
    culture_fit: Optional[float] = None
    cross_role_fit: List[Dict[str, Any]] = Field(default_factory=list)  # 跨岗位横向比较
    team_fit: Optional[Dict[str, Any]] = None      # 团队适配:JD 工作方式 × 候选人协作/沟通特质交叉印证
    voice_summary: Optional[Dict[str, Any]] = None  # 伪多模态:转写语音表层特征汇总(流畅度/停顿/语气词)
    analysis_spec: Optional[Dict[str, Any]] = None  # intake:NL 目标解析出的结构化分析规格
    transcript: List[Dict[str, Any]] = Field(default_factory=list)  # 面试问答完整转写(供 web 回放气泡)
    # 可观测(7.6):Agent 决策轨迹 / 步骤 / 本次 LLM 用量(tokens/延迟)—— 落盘供详情页展示
    agent_steps: List[Dict[str, Any]] = Field(default_factory=list)
    agent_trace: List[Dict[str, Any]] = Field(default_factory=list)
    llm_usage: Dict[str, Any] = Field(default_factory=dict)
    # 降级/证据质量标注(7.4):打分是否走了 LLM 或回退启发式,以及降级原因
    scoring_mode: str = "heuristic"   # llm|heuristic —— LLM 打分成功比例的定性标注
    degraded: bool = False            # 本次评估是否发生降级(LLM 失败回退)
    degraded_reasons: List[str] = Field(default_factory=list)
    # 人工纠正闭环(7.6:支持用户纠正):HR/部门覆写维度分 → 重算总分 + 审计留痕 + 回流记忆
    overrides: List[Dict[str, Any]] = Field(default_factory=list)
    human_locked: bool = False        # 是否已被人工纠正锁定(分数以人工为准)


# =========================================================================== #
# 八、Agent 可观测轨迹(7.3/7.6:感知→规划→行动→验证→自纠)
# =========================================================================== #
class TraceEvent(BaseModel):
    stage: str
    kind: str                          # perceive|plan|llm_call|tool_call|verify|decision|correct|note
    summary: str
    detail: Dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    step_id: str
    goal: str
    action: str
    rationale: str = ""
    status: str = "pending"            # pending|done|failed|retried|skipped
    result_summary: str = ""


# =========================================================================== #
# 九、招聘工作流 / ATS(简历流转 — 真实公司场景 + 人机交互)
# =========================================================================== #
class Role(str, Enum):
    DEPARTMENT = "department"
    HR = "hr"
    INTERVIEWER = "interviewer"
    ADMIN = "admin"


class User(BaseModel):
    user_id: str
    name: str
    role: Role


class Stage(str, Enum):
    REQUISITION = "requisition"
    APPLIED = "applied"
    SCREENING = "screening"
    INTERVIEW = "interview"          # 内部:AI 交互面试(自动评估的一环,非人排队看板列)
    SANDBOX = "sandbox"              # 内部:数字分身沙盒(自动评估的一环,非人排队看板列)
    HUMAN_INTERVIEW = "human_interview"  # 人工复试:人借助 AI 评估报告进一步面试后再决策
    DECISION = "decision"
    OFFER = "offer"
    REJECTED = "rejected"


class RoutingEvent(BaseModel):
    ts: str                            # ISO 时间(由调用方注入)
    actor: str
    action: str                        # route|comment|assign|approve|reject|advance|schedule
    from_stage: Optional[str] = None
    to_stage: Optional[str] = None
    note: str = ""


class JobRequisition(BaseModel):
    req_id: str
    title: str
    department: str
    headcount: int = 1
    objective: str = ""
    jd_text: str = ""
    competency_domain: str = "job_competency"
    role_id: str = ""                  # 关联 src/roles.py 岗位注册表 → 评估时按岗位绑定对应真沙盒
    pass_threshold: Optional[float] = None
    created_by: str = ""
    status: str = "open"               # open|closed —— 关闭后不再对候选人开放投递
    # 岗位特定评估维度(Rubrics):在基础通用五维之外,由发布者人工撰写或 AI 生成的针对本岗位的维度。
    # 每条 = 维度名 + 简要说明(description);评估时 LLM 依据简历+面试记录按该 Rubric 打分,单列展示、不计入加权总分。
    custom_dimensions: List[Dimension] = Field(default_factory=list)


class Application(BaseModel):
    app_id: str
    req_id: str
    candidate_id: str
    candidate_name: str = ""
    stage: Stage = Stage.APPLIED
    status: str = "open"
    owner: str = ""
    history: List[RoutingEvent] = Field(default_factory=list)
    report: Optional[AssessmentReport] = None
    match: Optional[MatchResult] = None
    comments: List[Dict[str, str]] = Field(default_factory=list)
    pending_decision: Optional[str] = None   # 两段会签:HR 提议(offer/reject),待部门终签
    pending_by: str = ""
    human_interview: Optional[Dict[str, Any]] = None  # 人工复试记录:{by,ts,rating,notes}
