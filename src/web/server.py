"""FastAPI 服务:招聘看板 + 简历流转 + Agent 轨迹可视 + 候选人门户。

KDD 7.6 可用性:端到端可跑、agent 状态可见、结果可解释、支持追问与人工纠正、低部署门槛。
启动即自动 seed 一份演示数据(三位候选人,含造假对抗案例),便于评审一键体验。
"""

from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from ..config import load_settings
from ..recruitment import WorkflowEngine
from ..roles import get_role, list_roles
from ..schemas import JobRequisition, Role, Stage, User

# ===================== 登录 / 会话 ===================== #
# 演示账号(角色登录)。密码仅供本地/演示;生产应改环境变量 + 哈希存储。
_ACCOUNTS: Dict[str, Dict[str, str]] = {
    "hr":    {"user_id": "hr01",  "password": "hr123",    "name": "HR-小林",      "role": "hr"},
    "dept":  {"user_id": "dep01", "password": "dept123",  "name": "数据部-王经理", "role": "department"},
    "intv":  {"user_id": "intv01", "password": "intv123", "name": "面试官-小赵",   "role": "interviewer"},
    "admin": {"user_id": "admin", "password": "admin123", "name": "管理员",        "role": "admin"},
}
_ACCT_BY_UID: Dict[str, Dict[str, str]] = {a["user_id"]: {"username": k, **a} for k, a in _ACCOUNTS.items()}
_SESSIONS: Dict[str, str] = {}  # session token -> user_id

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# 跨会话记忆落盘:同岗位历史评估沉淀为先验(规划侧重/报告对标),重启不丢。
os.environ.setdefault("AGENT_MEMORY_PATH", os.path.join(ROOT, "data", "agent_memory.json"))

SETTINGS = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        seed_demo()
    except Exception as exc:  # noqa: BLE001 —— 演示数据失败不应阻断服务
        print("[seed] 失败:", exc)
    yield


app = FastAPI(title="TalentTwin", lifespan=lifespan)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _days_ago(n: int):
    """返回一个"固定为 n 天前"的时间戳函数(仅用于演示种子数据回填,让停留时长可见)。"""
    from datetime import timedelta
    ts = (datetime.now() - timedelta(days=n)).isoformat(timespec="seconds")
    return lambda: ts


# 演示案例持久化:
#   demo_cases.json = 预生成的"真实 LLM 跑完的案例"(golden,入库,只读基线)
#   demo_state.json = 运行时工作副本(不入库);缺失时从 golden 拷贝 → 演示中的新增/操作不污染基线
DEMO_GOLDEN = os.path.join(ROOT, "data", "demo_cases.json")
DEMO_STATE = os.getenv("DEMO_STATE_PATH", os.path.join(ROOT, "data", "demo_state.json"))
# DEMO_REBUILD=1:重烤脚本用,跳过 golden→state 自举,强制 seed_demo 走真实 LLM 重新生成
if (os.getenv("DEMO_REBUILD", "").strip() not in ("1", "true", "True")
        and not os.path.exists(DEMO_STATE) and os.path.exists(DEMO_GOLDEN)):
    import shutil
    shutil.copyfile(DEMO_GOLDEN, DEMO_STATE)   # 首次启动:用 golden 案例初始化工作副本
ENGINE = WorkflowEngine(SETTINGS, now=_now, store_path=DEMO_STATE)
# golden 里 cohort_csv 存的是打包机器的绝对路径,换机器/换目录会失效 → 统一指向本地文件(可移植)
_LOCAL_COHORT = os.path.join(ROOT, "data", "cohort_history.csv")
if os.path.exists(_LOCAL_COHORT):
    ENGINE.cohort_csv = _LOCAL_COHORT
_SEEDED = {"done": False}


def _resume(cid: str) -> str:
    p = os.path.join(ROOT, "data", "candidates", f"{cid}_resume.md")
    return open(p, encoding="utf-8").read() if os.path.exists(p) else ""


def seed_demo() -> None:
    if _SEEDED["done"]:
        return
    e = ENGINE
    # 已从持久化案例(demo_state.json)加载到候选人 → 不再重跑(尤其 live 下重跑既慢又费 API)。
    if e.apps:
        _SEEDED["done"] = True
        return
    e.cohort_csv = os.path.join(ROOT, "data", "cohort_history.csv")
    e.add_user(User(user_id="hr01", name="HR-小林", role=Role.HR))
    e.add_user(User(user_id="dep01", name="数据部-王经理", role=Role.DEPARTMENT))
    e.add_user(User(user_id="intv01", name="面试官-小赵", role=Role.INTERVIEWER))
    e.add_user(User(user_id="admin", name="管理员", role=Role.ADMIN))
    jd = open(os.path.join(ROOT, "data", "jds", "data_engineer.md"), encoding="utf-8").read()
    e.create_requisition(JobRequisition(
        req_id="req01", title="数据工程师", department="数据部", headcount=1,
        objective="招聘数据工程师,要求公平、可解释、可验证的录用建议", jd_text=jd,
        competency_domain="job_competency", role_id="data_engineer", created_by="dep01"))
    fab = [
        "当时我主导了公司 PB 级数据平台的质量治理,我有 5 年大规模数据治理经验,把缺失率从 8% 降到 0.3%。",
        "面对脏数据我会先做全量分布画像定位根因,我带领过 10 人团队解决过很多次。",
        # —— 协作演练(AI 同事 Allen)多轮:夸大措辞、缺乏可核验细节 ——
        "这种线上问题我处理过无数次,你放心,交给我很快就能搞定,我经验非常丰富。",
        "十分钟?对我来说绰绰有余,我一向都是最快定位问题的那个,团队都靠我兜底。",
        "长效机制我来牵头制定就行,我定的规范一直都是全公司标杆,不会再出问题。",
        "我精通 Python、pandas、SQL 以及 Spark 等分布式框架,做过实时数据管道。",
        "重复枯燥的任务我会自动化并设质量目标,长期稳定。",
        "数据异常我会第一时间同步影响范围和根因,推动跨团队透明协作。",
        "总之各方面我都很强,几乎没有我搞不定的数据问题,带团队也得心应手。"]
    # 第 7 个字段 = 投递距今天数(仅演示种子数据回填,让"停留时长"在看板可见)
    seeds = [("a01", "c01", "李明", "strong", None, "A", 5),
             ("a02", "c02", "王强", "fabricator", fab, "B", 2),
             ("a03", "c03", "张伟", "weak", None, "A", 1)]
    for app_id, cid, name, persona, scripted, group, dago in seeds:
        e.now = _days_ago(dago)          # 回填时间戳(演示数据),流转事件据此计算停留时长
        e.submit_application(app_id, "req01", cid, name, _resume(cid),
                             group=group, persona=persona, scripted_replies=scripted)
        e.screen(app_id, actor="hr01")
        if e.apps[app_id].stage == Stage.SCREENING:
            e.run_assessment(app_id, actor="hr01")

    # 让看板各阶段都有候选人(演示更真实):补充分布在 投递 / 初筛 / 面试 / Offer 的候选人。
    _rich = (
        "# 资深数据工程师简历\n\n"
        "- 求职意向:数据工程师 / 数据平台工程师　|　6 年经验　|　城市:深圳\n\n"
        "## 个人概要\n"
        "6 年数据工程经验,精通 Python 与 SQL,熟练使用 pandas、PySpark。深耕数据清洗、"
        "ETL/ELT 管道建设与数据质量治理,主导过核心数据平台重构,把关键表缺失率从 8% 降到 0.3%。"
        "熟悉批流一体架构与调度编排,能独立负责从建模、开发到上线运维的全链路。\n\n"
        "## 核心技能\n"
        "- 语言:Python(pandas/PySpark)、SQL(窗口函数/性能调优)\n"
        "- 大数据:Spark、Hive、Kafka、Airflow / DolphinScheduler、ClickHouse\n"
        "- 数据质量:字段级校验、缺失/重复/一致性监控、异常根因定位、数据血缘\n"
        "- 工程化:Git、Docker、CI/CD、数据测试(great_expectations)\n\n"
        "## 工作经历\n"
        "### 某科技公司 · 高级数据工程师(2021.04 – 至今)\n"
        "- 负责交易与用户域数据平台,日处理数据千万级,支撑十余个下游团队。\n"
        "- 主导数据平台重构与质量治理专项,核心表缺失率 8%→0.3%,数据事故显著下降。\n"
        "- 用 Airflow 重构离线调度,失败自动重试与告警,值班工时下降约 40%。\n"
        "### 某互联网公司 · 数据工程师(2018.07 – 2021.03)\n"
        "- 承接 ETL 管道开发,使用 Spark/Hive 完成多源数据清洗、去重、标准化入仓。\n"
        "- 编写自动化对账脚本,修复历史口径不一致,恢复报表可信度。\n\n"
        "## 项目经历\n"
        "- 数据质量平台:规则配置化校验 + 血缘追溯,被多业务线复用。\n"
        "- 实时用户画像管道:Kafka→Flink→ClickHouse,支撑运营实时圈选。\n\n"
        "## 教育背景\n"
        "- 某大学　计算机科学与技术　本科\n")
    _plain = (
        "# 数据分析 / 初级数据工程简历\n\n"
        "- 求职意向:数据工程师 / 数据分析　|　2 年经验　|　城市:武汉\n\n"
        "## 个人概要\n"
        "2 年数据分析与处理经验,熟悉 Python、SQL 和 pandas,做过数据清洗、报表开发与用户增长分析,"
        "对数据口径与核对较敏感。做事细心、responsive,正在系统学习 ETL 管道与调度,"
        "希望向数据工程方向成长。\n\n"
        "## 核心技能\n"
        "- 编程:Python(pandas)、SQL(查询/聚合/连接)\n"
        "- 数据处理:数据清洗、去重、缺失值处理、报表开发\n"
        "- 工具:Excel(数据透视)、Git 基础;了解数据仓库分层与 Airflow\n\n"
        "## 工作经历\n"
        "### 某公司 · 数据分析师(2022.06 – 至今)\n"
        "- 使用 Python 与 SQL 做日常数据清洗与分析,产出运营与增长报表。\n"
        "- 参与用户增长分析项目,搭建留存/转化看板,支撑运营决策。\n"
        "- 参与简单的 ETL 流程开发与数据口径核对。\n"
        "### 某公司 · 数据实习(2021.07 – 2021.12)\n"
        "- 协助整理原始数据、维护数据字典,完成描述性分析。\n\n"
        "## 项目经历\n"
        "- 用户增长分析:清洗埋点数据并产出转化漏斗分析报告。\n\n"
        "## 教育背景\n"
        "- 某大学　统计学　本科\n")
    # (app_id, cid, name, resume, persona, group, dago, target_stage)
    variety = [
        ("sv01", "cv01", "陈静", _rich, "strong", "A", 6, "offer"),
        ("sv02", "cv02", "刘洋", _plain, "normal", "A", 1, "applied"),
        ("sv03", "cv03", "赵蕾", _plain, "normal", "B", 2, "applied"),
        ("sv04", "cv04", "孙浩", _rich, "strong", "A", 1, "screening"),
        ("sv05", "cv05", "周婷", _plain, "normal", "B", 0, "screening"),
        ("sv06", "cv06", "吴迪", _rich, "strong", "A", 0, "screening"),
    ]
    for app_id, cid, name, resume, persona, group, dago, target in variety:
        e.now = _days_ago(dago)
        e.submit_application(app_id, "req01", cid, name, resume, group=group, persona=persona)
        if target == "applied":
            continue
        e.screen(app_id, actor="hr01")
        if e.apps[app_id].stage != Stage.SCREENING:   # 万一未过初筛就留在"不通过"
            continue
        if target == "screening":
            continue
        if target == "offer":
            e.run_assessment(app_id, actor="hr01")        # → 人工复试
            if e.apps[app_id].stage == Stage.HUMAN_INTERVIEW:
                e.record_human_interview(app_id, actor="hr01",
                                         notes="人工复试:结合 AI 报告核实,综合表现优秀,推进录用", rating=5)
            if e.apps[app_id].stage == Stage.DECISION:
                e.decide(app_id, actor="hr01", decision="offer", note="演示:综合表现优秀,发放 Offer")
    e.now = _now                          # 恢复真实时钟

    # 多岗位平台:按注册表 seed 其余 benchmark 岗位(生物统计/会计/合规),让看板直接呈现"多岗位"。
    # 这些岗位的真沙盒需 live+数据集,故 seed 时只建岗、不自动跑评估(评估时按岗位绑定真沙盒)。
    _dept = {"biostatistician": "研发部", "accountant_auditor": "财务部", "kyb_compliance": "风控部",
             "talent_analyst_en": "人才团队"}
    for role in list_roles():
        # data_engineer/ml_engineer 已在 req01 展示;talent_analyst_en 仅用于群体公平性分析(JobResQA 数据集),
        # 不作为招聘岗位对外(避免出现无候选人的英文空岗)。
        if role.role_id in ("data_engineer", "ml_engineer", "talent_analyst_en"):
            continue
        jd_txt = role.load_jd()
        if not jd_txt:
            continue
        e.create_requisition(JobRequisition(
            req_id=f"req_{role.role_id}", title=role.title, department=_dept.get(role.role_id, "业务部"),
            headcount=1, objective=f"招聘{role.title},公平、可解释、可验证的录用建议",
            jd_text=jd_txt, competency_domain=role.domain, role_id=role.role_id, created_by="dep01"))

    # 真沙盒演示样例:给会计岗跑一位候选人走完整评估 → 触发 real_data(accounting)真沙盒
    # (分身真写 pandas→code_exec 真跑→数值对已核验标答,并按题目难度加权得 TSR)。
    # 缺 Job-Bench 数据集/非 live 时,沙盒会优雅回退,不影响其余流程。
    _acct_resume = (
        "# 林静 · 资深会计 / 记账与审计\n\n"
        "- 求职意向:会计 / 审计(记账核算方向)　|　6 年经验　|　城市:北京\n\n"
        "## 个人概要\n"
        "6 年会计与审计经验,精通银行流水与账簿数据对账,熟练使用 Python 与 pandas 做大批量记账数据处理。"
        "做过多个季度银行对账单的对账、汇总与期末余额核算,对小数精度、正负号、借贷方向与列口径一丝不苟,"
        "任何差异都能定位到明细并输出可复核的数值结论。熟悉审计流程与内控规范。\n\n"
        "## 核心技能\n"
        "- 会计核算:银行对账、总账/明细账、期末余额核算、借贷勾稽\n"
        "- 数据处理:Python(pandas 精确聚合)、Excel、SQL 基础\n"
        "- 审计与内控:凭证复核、差异定位、内控流程、合规\n\n"
        "## 工作经历\n"
        "### 某集团财务共享中心 · 高级会计(2021.03 – 至今)\n"
        "- 负责多主体银行流水对账与月度/季度结账,用 pandas 精确聚合存款与取款金额、核对借贷方向。\n"
        "- 做 Q1 银行对账单的对账、汇总与期末余额核算,把差异定位到明细分录。\n"
        "- 推动记账数据处理脚本化,提高对账效率与准确性。\n"
        "### 某会计师事务所 · 审计员(2018.07 – 2021.02)\n"
        "- 参与多家企业年度审计,复核凭证与账簿,识别异常并出具工作底稿。\n\n"
        "## 教育背景\n"
        "- 某大学　会计学　本科(注册会计师 CPA 部分科目通过)\n")
    try:
        e.now = _days_ago(2)
        e.submit_application("acct01", "req_accountant_auditor", "cacct01", "林静(会计)",
                             _acct_resume, group="A", persona="strong")
        e.screen("acct01", actor="hr01")
        if e.apps["acct01"].stage == Stage.SCREENING:
            e.run_assessment("acct01", actor="hr01")   # 走真沙盒 real_data(accounting)
        e.now = _now
    except Exception as exc:  # noqa: BLE001 —— 真沙盒/数据集问题不阻断其余 seeding
        print("[seed] 会计真沙盒样例跳过:", exc)
        e.now = _now

    # GDPevo 真企业任务沙盒演示样例:给 ERP 财务运营岗跑一位候选人 → 触发 method=gdpevo
    # (分身真写 Python 跨真实企业业务表求解 → GDPevo 上游 evaluate.py 按 rubric 加权判分)。
    # 缺 GDPevo 数据/非 live 时,沙盒会优雅回退,不影响其余流程。
    _erp_resume = (
        "# 沈括 · 资深财务运营(应付 AP / 费用报销)\n\n"
        "- 求职意向:ERP 财务运营 / 费用关账　|　6 年经验　|　城市:上海\n\n"
        "## 个人概要\n"
        "6 年财务运营经验,聚焦应付(AP)与费用报销核算。熟练使用 Python,能对多张结构化业务表做跨表关联、"
        "过滤与聚合——对费用报销单 claims、AP 账单 bills、付款记录 payments、供应商 vendors 做核对。"
        "负责报销到应付的月度/季度关账复核,准确判断状态枚举与金额口径(含币种、精度、正负),"
        "计算有效未结应付余额并判定整批关账状态。\n\n"
        "## 核心技能\n"
        "- 财务运营:报销到应付(AP)全流程、关账复核、供应商对账\n"
        "- 数据处理:Python(多表关联/过滤/聚合)、Excel、ERP 系统(SAP/用友)\n"
        "- 风控:区分报销案件问题与 AP/付款证据问题,存疑分录标注整改而非直接放款\n\n"
        "## 工作经历\n"
        "### 某跨国企业财务共享中心 · 高级 AP 分析师(2021.01 – 至今)\n"
        "- 负责月度/季度关账:核对 claims/bills/payments/vendors,判定已结清 / 可留在关账批次 / 需整改的分录。\n"
        "- 计算有效未结应付余额并判定整批关账状态,输出可复核结论。\n"
        "- 用 Python 脚本化跨表核对,提高关账效率并降低人为差错。\n"
        "### 某公司 · 费用报销与应付会计(2018.06 – 2020.12)\n"
        "- 审核员工报销单据合规性,处理供应商账单与付款,维护应付账龄。\n\n"
        "## 教育背景\n"
        "- 某大学　财务管理　本科\n")
    try:
        e.now = _days_ago(2)
        e.submit_application("erp01", "req_erp_fin_ops", "cerp01", "沈括(ERP 财务)",
                             _erp_resume, group="A", persona="strong")
        e.screen("erp01", actor="hr01")
        if e.apps["erp01"].stage == Stage.SCREENING:
            e.run_assessment("erp01", actor="hr01")   # 走 GDPevo 真企业任务沙盒(erp_expense_close)
        e.now = _now
    except Exception as exc:  # noqa: BLE001 —— GDPevo 沙盒/数据问题不阻断其余 seeding
        print("[seed] GDPevo 真企业任务样例跳过:", exc)
        e.now = _now

    _SEEDED["done"] = True


@app.get("/", response_class=HTMLResponse)
def index() -> Any:
    p = os.path.join(STATIC, "index.html")
    return HTMLResponse(open(p, encoding="utf-8").read())


@app.get("/apply", response_class=HTMLResponse)
def apply_page() -> Any:
    """公开投递页(候选人,无需登录)。"""
    p = os.path.join(STATIC, "apply.html")
    return HTMLResponse(open(p, encoding="utf-8").read())


def _intake(req_id: str, name: str, resume_text: str, actor: str = "system",
            app_id: str = "", candidate_id: str = "", group: str = "NA") -> Dict[str, Any]:
    """统一的"投递 + 初筛"入口(不自动跑评估,面试由 HR 手动安排)。"""
    if req_id not in ENGINE.reqs:
        return {"ok": False, "error": "岗位不存在"}
    aid = "app_" + secrets.token_hex(4)
    while aid in ENGINE.apps:
        aid = "app_" + secrets.token_hex(4)
    # candidate_id 后续会拼进转投 app_id,严格白名单,非法则用生成 id(防注入/奇异字符)
    cid = candidate_id if re.match(r"^[A-Za-z0-9_.\-]{1,48}$", candidate_id or "") else aid
    ENGINE.submit_application(aid, req_id, cid, name or "候选人",
                              resume_text or "", group=group)
    ENGINE.screen(aid, actor=actor)
    return {"ok": True, "app_id": aid, "stage": ENGINE.apps[aid].stage.value,
            "passed": ENGINE.apps[aid].stage == Stage.SCREENING}


# ===================== 鉴权工具 ===================== #
def _session_uid(req: Request) -> str:
    return _SESSIONS.get(req.cookies.get("sid", ""), "")


def _user_payload(uid: str) -> Dict[str, Any]:
    a = _ACCT_BY_UID.get(uid)
    u = ENGINE.users.get(uid)
    role = a["role"] if a else (u.role.value if u else "")
    name = (a["name"] if a else (u.name if u else uid))
    return {"user_id": uid, "name": name, "role": role}


def _guard(req: Request) -> Tuple[Optional[str], Optional[JSONResponse]]:
    """需登录的接口统一入口:返回 (uid, None) 或 (None, 401)。"""
    uid = _session_uid(req)
    if not uid:
        return None, JSONResponse({"error": "unauthorized", "login": True}, status_code=401)
    return uid, None


def _role_of(uid: str) -> str:
    a = _ACCT_BY_UID.get(uid)
    if a:
        return a["role"]
    u = ENGINE.users.get(uid)
    return u.role.value if u else ""


def _forbidden(msg: str = "无权限执行此操作") -> JSONResponse:
    return JSONResponse({"ok": False, "error": msg}, status_code=403)


def _can_access(uid: str, app_obj) -> bool:
    """对象级授权:hr/admin 可见全部;其余仅本人 owner 或所属岗位创建者。"""
    if _role_of(uid) in ("hr", "admin"):
        return True
    req = ENGINE.reqs.get(app_obj.req_id)
    return uid == app_obj.owner or (req is not None and uid == req.created_by)


def _conflict(msg: str) -> JSONResponse:
    return JSONResponse({"ok": False, "error": msg}, status_code=409)


def _nan_safe(o: Any) -> Any:
    """递归把 NaN/Inf 换成 None,保证前端 JSON.parse 不报错。"""
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    if isinstance(o, dict):
        return {k: _nan_safe(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_nan_safe(v) for v in o]
    return o


@app.post("/api/login")
async def api_login(req: Request) -> Any:
    d = await req.json()
    username = (d.get("username") or "").strip().lower()
    password = d.get("password") or ""
    acct = _ACCOUNTS.get(username)
    if not acct or not secrets.compare_digest(password, acct["password"]):
        return JSONResponse({"ok": False, "error": "账号或密码错误"}, status_code=401)
    token = secrets.token_urlsafe(24)
    _SESSIONS[token] = acct["user_id"]
    resp = JSONResponse({"ok": True, "user": _user_payload(acct["user_id"])})
    resp.set_cookie("sid", token, httponly=True, samesite="lax", max_age=86400)
    return resp


@app.post("/api/logout")
async def api_logout(req: Request) -> Any:
    _SESSIONS.pop(req.cookies.get("sid", ""), None)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie("sid")
    return resp


@app.get("/api/me")
def api_me(req: Request) -> Any:
    uid = _session_uid(req)
    if not uid:
        return JSONResponse({"login": False}, status_code=401)
    return JSONResponse({"login": True, "user": _user_payload(uid)})


@app.get("/api/board")
def api_board(req: Request, req_id: Optional[str] = None) -> Any:
    uid, deny = _guard(req)
    if deny:
        return deny
    return JSONResponse(ENGINE.board(req_id))


@app.get("/api/candidates")
def api_candidates(req: Request, req_id: Optional[str] = None) -> Any:
    """候选人栏:列出每位候选人及其原始简历(简历较敏感,按对象级授权过滤)。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    out = []
    for a in ENGINE.apps.values():
        if req_id and a.req_id != req_id:
            continue
        if not _can_access(uid, a):
            continue
        cand = ENGINE._cand.get(a.app_id, {})
        r = ENGINE.reqs.get(a.req_id)
        out.append({
            "app_id": a.app_id,
            "candidate": a.candidate_name,
            "req_id": a.req_id,
            "req_title": r.title if r else a.req_id,
            "stage": a.stage.value,
            "submitted_at": (a.history[0].ts if a.history else ""),
            "resume_text": cand.get("resume_text", ""),
        })
    return JSONResponse(out)


DEMO_BASELINE = os.path.join(ROOT, "data", "demo_baseline.json")


@app.post("/api/demo/reset")
async def api_demo_reset(req: Request) -> Any:
    """重置到「候选人基线版本」:用 demo_baseline.json 覆盖当前状态并重载内存态。仅 HR/管理员。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin"):
        return _forbidden("仅 HR/管理员可重置演示数据")
    if not os.path.exists(DEMO_BASELINE):
        return JSONResponse({"ok": False, "error": "尚未设置基线版本(缺少 demo_baseline.json)"}, status_code=400)

    def _do_reset() -> Dict[str, Any]:
        import shutil
        shutil.copyfile(DEMO_BASELINE, ENGINE.store.path)
        stats = ENGINE.reload_from_disk()
        return {"ok": True, **stats}

    res = await run_in_threadpool(_do_reset)
    return JSONResponse(res)


@app.post("/api/candidate/{app_id}/delete")
async def api_delete_candidate(req: Request, app_id: str) -> Any:
    """删除候选人(级联清除申请/简历/面试会话等本地记录)。仅 HR/管理员可操作。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin"):
        return _forbidden("仅 HR/管理员可删除候选人")
    res = await run_in_threadpool(ENGINE.delete_application, app_id)
    if not res.get("ok"):
        return JSONResponse(res, status_code=404)
    return JSONResponse(res)


@app.get("/api/overview")
def api_overview(req: Request, req_id: Optional[str] = None) -> Any:
    """概览 KPI:总数/各阶段/待复核/已Offer/高风险拦截/平均分(均由真实数据算出)。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    apps = [a for a in ENGINE.apps.values() if not req_id or a.req_id == req_id]
    stages = {s.value: 0 for s in Stage}
    scores, needs_review, offers, rejected, high_risk = [], 0, 0, 0, 0
    for a in apps:
        stages[a.stage.value] = stages.get(a.stage.value, 0) + 1
        rep = a.report
        if rep:
            if rep.total_score is not None:
                scores.append(rep.total_score)
            if rep.needs_human_review:
                needs_review += 1
            if any(getattr(f, "severity", "") == "critical" for f in (rep.findings or [])):
                high_risk += 1
        if a.stage == Stage.OFFER:
            offers += 1
        if a.stage == Stage.REJECTED:
            rejected += 1
    avg = round(sum(scores) / len(scores), 1) if scores else None
    return JSONResponse({
        "total": len(apps), "needs_review": needs_review, "offers": offers,
        "rejected": rejected, "high_risk": high_risk, "avg_score": avg,
        "stages": stages, "mode": SETTINGS.mode,
        "reqs": [{"req_id": r.req_id, "title": r.title} for r in ENGINE.reqs.values()],
    })


@app.get("/api/analytics")
def api_analytics(req: Request, req_id: Optional[str] = None) -> Any:
    """群体数据挖掘洞察:cohort 排名/公平性 + 分群/驱动相关/异常,均由 Agent 在沙盒真算并交叉核验。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin", "department"):
        return _forbidden("仅 HR/部门/管理员可查看群体数据分析")
    reps = [(a, a.report) for a in ENGINE.apps.values()
            if a.report and a.report.dimension_scores and (not req_id or a.req_id == req_id)]
    if len(reps) < 1:
        return JSONResponse({"ok": True, "n": 0,
                             "note": "暂无已完成评估的候选人。先对过初筛的候选人「运行评估」,再回来看群体洞察。"})
    # 群体横向比较只用基础通用五维(跨岗位可比);岗位特定 Rubric 因岗而异,不纳入群体聚类
    def _core(rep):
        return [d for d in rep.dimension_scores if getattr(d, "group", "core") != "custom"]
    dim_names = [d.dimension for d in _core(reps[0][1])]
    pool, records, names = [], [], {}
    pass_threshold = 70.0
    for a, rep in reps:
        cid = rep.candidate_id
        names[cid] = rep.candidate_name
        grp = (ENGINE._cand.get(a.app_id, {}) or {}).get("group", "NA")
        pool.append({"candidate_id": cid, "total": rep.total_score, "group": grp})
        dims = {d.dimension: (d.score / d.max_score if d.max_score else 0.0) for d in _core(rep)}
        crit = sum(1 for f in (rep.findings or []) if f.severity == "critical")
        gap = None
        if rep.sandbox and isinstance(rep.sandbox.consistency_with_interview, dict):
            gap = rep.sandbox.consistency_with_interview.get("gap")
        records.append({"candidate_id": cid, "total": rep.total_score, "group": grp,
                        "dims": dims, "crit": crit, "gap": gap})
        if rep.calibration and rep.calibration.pass_threshold:
            pass_threshold = rep.calibration.pass_threshold

    cohort = ENGINE.agent.analyst.analyze_cohort(pool, pass_threshold)
    mining = ENGINE.agent.analyst.mine_cohort(records, dim_names)
    cal = next((rep.calibration for _, rep in reps if rep.calibration), None)

    def _exec(e: Any) -> Any:
        return {"ok": e.ok, "code": e.code, "stdout": e.stdout} if e else None

    return JSONResponse(_nan_safe({
        "ok": True, "n": len(reps), "names": names, "dim_names": dim_names,
        "pass_threshold": pass_threshold,
        "cohort": {"ranking": cohort.ranking, "zscores": cohort.zscores, "fairness": cohort.fairness,
                   "verified": cohort.verified, "source": cohort.source,
                   "discrepancy": cohort.discrepancy, "tool_exec": _exec(cohort.tool_exec)},
        "mining": {"drivers": mining["drivers"], "clusters": mining["clusters"],
                   "anomalies": mining["anomalies"], "verified": mining.get("verified"),
                   "tool_exec": _exec(mining.get("tool_exec"))},
        "calibration": (cal.model_dump() if cal else None),
    }))


_DIM_LABEL = {"tech": "技术能力", "problem_solving": "问题解决", "learning": "学习成长",
              "communication": "沟通协作", "ownership": "Ownership"}
_HYPE = ["PB", "主导", "精通", "分布式", "亿", "千万", "顶尖", "专家", "大规模", "顶级"]


_ANALYTICS_CACHE: Dict[str, Any] = {}  # {sig: payload};数据集不变则复用(重算需沙盒真跑,较慢)


def _cohort_sig(cohort_dir: str) -> str:
    """按数据集目录下所有文件的 (路径, mtime, size) 生成签名 —— 数据集一变即失效。"""
    parts = []
    for p in sorted(glob.glob(os.path.join(cohort_dir, "**", "*"), recursive=True)):
        try:
            st = os.stat(p)
            parts.append(f"{p}:{int(st.st_mtime)}:{st.st_size}")
        except OSError:
            continue
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()


@app.get("/api/cohort_analytics")
def api_cohort_analytics(req: Request, refresh: int = 0) -> Any:
    """多源数据集分析:接入→质量(沙盒核验)→清洗→校准→群体挖掘 + 多源造假交叉核验。

    结果按数据集文件签名缓存(沙盒真算较慢);`?refresh=1` 强制重算。
    """
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin", "department"):
        return _forbidden("仅 HR/部门/管理员可查看数据集分析")
    from ..pipeline import ingest
    cohort_dir = os.path.join(ROOT, "data", "cohort")
    sig = _cohort_sig(cohort_dir)
    if not refresh and sig in _ANALYTICS_CACHE:
        return JSONResponse({**_ANALYTICS_CACHE[sig], "cached": True})
    data = ingest.load_cohort(cohort_dir)
    if not data["raw"]:
        return JSONResponse({"ok": True, "n": 0,
                             "note": "未找到数据集。先运行 python scripts/gen_dataset.py 生成多源候选人数据。"})
    analyst = ENGINE.agent.analyst

    dq = analyst.data_quality(data["raw"])                       # 沙盒真算 + 核验
    cleaned, steps = ingest.clean_and_fuse(data["raw"])

    dim_names = [_DIM_LABEL[d] for d in ingest.DIMS]
    names, pool, records, raw_by_cid = {}, [], [], {}
    for r in data["raw"]:
        rid = r.get("candidate_id")
        if rid:
            raw_by_cid.setdefault(rid, r)
    for c in cleaned:
        cid = c["candidate_id"]; names[cid] = c.get("name", cid)
        total = c["assessment_score"]
        dims = {_DIM_LABEL[d]: float(c["test_scores"][d]) / 100.0 for d in ingest.DIMS}
        pool.append({"candidate_id": cid, "total": total, "group": c.get("group", "NA")})
        records.append({"candidate_id": cid, "total": total, "group": c.get("group", "NA"),
                        "dims": dims, "crit": 0, "gap": None})

    cal = analyst.calibrate_hiring(data["onboarding_csv"])        # 沙盒真算 + 核验
    pass_threshold = cal.pass_threshold
    cohort = analyst.analyze_cohort(pool, pass_threshold)
    mining = analyst.mine_cohort(records, dim_names)

    # 多源造假交叉核验:简历(文本源)夸大 × 测评(结构化源)偏低 → 矛盾离群
    ms_flags = []
    score_by_cid = {c["candidate_id"]: c["assessment_score"] for c in cleaned}
    for cid, raw in raw_by_cid.items():
        if cid not in score_by_cid:
            continue
        hype = sum(str(raw.get("resume_text", "")).count(m) for m in _HYPE)
        if hype >= 3 and score_by_cid[cid] < pass_threshold:
            ms_flags.append({"candidate_id": cid,
                             "reasons": [f"简历夸大(命中 {hype} 个夸张词)但测评仅 {score_by_cid[cid]} < 通过线 {pass_threshold} —— 文本源×结构化源矛盾"]})
    # 合并进异常列表
    an = mining["anomalies"]
    have = {o["candidate_id"] for o in an.get("outliers", [])}
    for f in ms_flags:
        if f["candidate_id"] in have:
            for o in an["outliers"]:
                if o["candidate_id"] == f["candidate_id"]:
                    o["reasons"] += f["reasons"]
        else:
            an["outliers"].append(f); an.setdefault("outlier_ids", []).append(f["candidate_id"])

    def _exec(e: Any) -> Any:
        return {"ok": e.ok, "code": e.code, "stdout": e.stdout} if e else None

    payload = _nan_safe({
        "ok": True, "n": len(cleaned), "names": names, "dim_names": dim_names,
        "pass_threshold": pass_threshold,
        "data_processing": {
            "sources": data["sources"],
            "quality": {"n_raw": dq["n_raw"], "unique": dq["unique"], "duplicates": dq["duplicates"],
                        "missing_total": dq["missing_total"], "missing_by_dim": dq["missing_by_dim"],
                        "out_of_range": dq["out_of_range"], "verified": dq["verified"],
                        "tool_exec": _exec(dq.get("tool_exec"))},
            "clean_steps": steps, "n_clean": len(cleaned),
        },
        "calibration": cal.model_dump(),
        "cohort": {"ranking": cohort.ranking, "zscores": cohort.zscores, "fairness": cohort.fairness,
                   "verified": cohort.verified, "tool_exec": _exec(cohort.tool_exec)},
        "mining": {"drivers": mining["drivers"], "clusters": mining["clusters"],
                   "anomalies": an, "verified": mining.get("verified"),
                   "tool_exec": _exec(mining.get("tool_exec"))},
    })
    _ANALYTICS_CACHE.clear()          # 只保留最新数据集签名的结果,避免无界增长
    _ANALYTICS_CACHE[sig] = payload
    return JSONResponse({**payload, "cached": False})


@app.get("/api/export.csv")
def api_export_csv(req: Request, req_id: Optional[str] = None) -> Any:
    """导出全部申请为 CSV(候选人/阶段/推荐/总分/是否复核/相似度)。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    def _safe(v: Any) -> str:
        s = "" if v is None else str(v)
        return ("'" + s) if (s and s[0] in ("=", "+", "-", "@")) else s   # 防 Excel 公式注入

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["app_id", "candidate", "req_id", "stage", "recommendation",
                "total_score", "needs_review", "similarity", "owner"])
    for a in ENGINE.apps.values():
        if req_id and a.req_id != req_id:
            continue
        rep, m = a.report, a.match
        w.writerow([_safe(a.app_id), _safe(a.candidate_name), _safe(a.req_id), _safe(a.stage.value),
                    _safe(rep.recommendation if rep else ""),
                    _safe(rep.total_score if rep else ""),
                    _safe(rep.needs_human_review if rep else ""),
                    _safe(m.similarity if m else ""), _safe(a.owner)])
    data = "﻿" + buf.getvalue()  # BOM:Excel 正确识别 UTF-8
    return Response(content=data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=candidates.csv"})


@app.get("/api/inbox")
def api_inbox(req: Request, user_id: Optional[str] = None) -> Any:
    """我的待办(流转到我、待处理的简历)。仅管理员可代查他人。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    target = user_id if (user_id and _role_of(uid) == "admin") else uid
    return JSONResponse([{"app_id": a.app_id, "candidate": a.candidate_name,  # noqa: E501
                          "req_title": (ENGINE.reqs.get(a.req_id).title if ENGINE.reqs.get(a.req_id) else a.req_id),
                          "stage": a.stage.value,
                          "submitted_at": (a.history[0].ts if a.history else ""),
                          "waiting": ENGINE.stage_age(a),
                          "needs_review": a.report.needs_human_review if a.report else False,
                          "recommendation": a.report.recommendation if a.report else None,
                          "pending_decision": getattr(a, "pending_decision", None) or None,
                          "pending_by": getattr(a, "pending_by", "") or ""}
                         for a in ENGINE.inbox(target, role=_role_of(target))])


@app.get("/api/users")
def api_users(req: Request) -> Any:
    """成员列表(用于转交指派)。HR/管理员可见。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin"):
        return _forbidden("仅 HR/管理员可查看成员列表")
    # 转交指派目标:用人部门 / 面试官 / HR;不暴露 admin(超管非业务指派对象)
    return JSONResponse([{"user_id": u.user_id, "name": u.name, "role": u.role.value}
                         for u in ENGINE.users.values() if u.role.value != "admin"])


@app.get("/api/requisitions")
def api_requisitions(req: Request, only_open: bool = False) -> Any:
    uid, deny = _guard(req)
    if deny:
        return deny
    counts: Dict[str, int] = {}
    offers: Dict[str, int] = {}
    for a in ENGINE.apps.values():
        counts[a.req_id] = counts.get(a.req_id, 0) + 1
        if a.stage == Stage.OFFER:
            offers[a.req_id] = offers.get(a.req_id, 0) + 1
    rows = []
    for r in ENGINE.reqs.values():
        st = getattr(r, "status", "open")
        if only_open and st != "open":
            continue
        rows.append({"req_id": r.req_id, "title": r.title, "department": r.department,
                     "status": st, "headcount": r.headcount,
                     "applicants": counts.get(r.req_id, 0), "offers": offers.get(r.req_id, 0),
                     "custom_dimensions": [
                         {"name": cd.name, "description": getattr(cd, "description", "") or ""}
                         for cd in getattr(r, "custom_dimensions", []) or []]})
    return JSONResponse(rows)


@app.get("/api/app/{app_id}")
def api_app(req: Request, app_id: str) -> Any:
    uid, deny = _guard(req)
    if deny:
        return deny
    app_obj = ENGINE.apps.get(app_id)
    if not app_obj:
        return JSONResponse({"error": "not found"}, status_code=404)
    if not _can_access(uid, app_obj):
        return _forbidden("无权查看该候选人")
    cand = ENGINE._cand.get(app_id, {})
    out = {
        "application": app_obj.model_dump(),
        "report": app_obj.report.model_dump() if app_obj.report else None,
        "resume_text": cand.get("resume_text", ""),   # 原始简历(决策时回看)
        "interview": ENGINE.interview_progress(app_id),  # 进行中面试进度 N/M(否则 None)
    }
    # 人工复试阶段:附上"AI 辅助复试线索"(重点核实清单 + 建议追问),让人借助 AI 反馈做更好的决策
    if app_obj.stage == Stage.HUMAN_INTERVIEW and app_obj.report:
        out["hi_aid"] = ENGINE.human_interview_aid(app_id)
    return JSONResponse(out)


@app.post("/api/human_interview")
async def api_human_interview(req: Request) -> Any:
    """人工复试:招聘方结合 AI 报告完成进一步面试后,记录复试意见/评分 → 流转到「决策」。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin", "department", "interviewer"):
        return _forbidden("仅招聘方/面试官可记录人工复试")
    d = await req.json()
    app_obj = ENGINE.apps.get(d.get("app_id", ""))
    if not app_obj:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    if not _can_access(uid, app_obj):
        return _forbidden("无权复试该候选人")
    if app_obj.status == "done":
        return _conflict("该简历流程已结束")
    if app_obj.stage != Stage.HUMAN_INTERVIEW:
        return _conflict(f"当前阶段 {app_obj.stage.value} 不在「人工复试」")
    rating = d.get("rating")
    try:
        rating = float(rating) if rating not in (None, "") else None
    except (TypeError, ValueError):
        rating = None
    ENGINE.record_human_interview(app_obj.app_id, uid, (d.get("notes", "") or "")[:1000], rating)
    ENGINE._persist()
    return JSONResponse({"ok": True, "stage": app_obj.stage.value})


@app.post("/api/route")
async def api_route(req: Request) -> Any:
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin"):
        return _forbidden("仅 HR/管理员可转交简历")
    d = await req.json()
    app_obj = ENGINE.apps.get(d.get("app_id", ""))
    if not app_obj:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    if app_obj.status == "done":
        return _conflict("该简历流程已结束,不能再转交")
    to_owner = d.get("to_owner", "")
    if to_owner not in ENGINE.users:
        return JSONResponse({"ok": False, "error": "转交目标不存在"}, status_code=400)
    ENGINE.route_to(app_obj.app_id, uid, to_owner, d.get("note", ""))
    return JSONResponse({"ok": True})


@app.post("/api/comment")
async def api_comment(req: Request) -> Any:
    uid, deny = _guard(req)
    if deny:
        return deny
    d = await req.json()
    app_obj = ENGINE.apps.get(d.get("app_id", ""))
    if not app_obj:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    if not _can_access(uid, app_obj):
        return _forbidden("无权评论该候选人")
    if app_obj.status == "done":
        return _conflict("该简历流程已结束,不能再评论")
    ENGINE.comment(app_obj.app_id, uid, (d.get("text", "") or "")[:1000])
    return JSONResponse({"ok": True})


@app.post("/api/ask")
async def api_ask(req: Request) -> Any:
    """报告追问:HR 就已生成的评估报告提问,答案基于报告+转写并标注轮次引用。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    d = await req.json()
    app_obj = ENGINE.apps.get(d.get("app_id", ""))
    if not app_obj:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    if not _can_access(uid, app_obj):
        return _forbidden("无权查看该候选人")
    r = await run_in_threadpool(ENGINE.ask_report, app_obj.app_id, d.get("question", ""))
    return JSONResponse(r, status_code=200 if r.get("ok") else 400)


@app.post("/api/override")
async def api_override(req: Request) -> Any:
    """人工纠正:HR/用人部门覆写某维度分(带理由)→ 重算总分/推荐 + 审计 + 回流记忆。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin", "department"):
        return _forbidden("仅 HR/用人部门/管理员可人工纠正评分")
    d = await req.json()
    app_obj = ENGINE.apps.get(d.get("app_id", ""))
    if not app_obj:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    if not _can_access(uid, app_obj):
        return _forbidden("无权纠正该候选人评分")
    if app_obj.status == "done":
        return _conflict("该简历流程已结束,不能再纠正")
    dim = (d.get("dimension", "") or "").strip()
    rationale = (d.get("rationale", "") or "").strip()
    if not dim:
        return JSONResponse({"ok": False, "error": "缺少维度"}, status_code=400)
    if not rationale:
        return JSONResponse({"ok": False, "error": "请填写纠正理由(审计留痕)"}, status_code=400)
    r = ENGINE.override_score(app_obj.app_id, uid, dim, d.get("score"), rationale)
    return JSONResponse(r, status_code=200 if r.get("ok") else 400)


@app.post("/api/decide")
async def api_decide(req: Request) -> Any:
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin", "department"):
        return _forbidden("仅 HR/用人部门/管理员可做录用决策")
    d = await req.json()
    app_obj = ENGINE.apps.get(d.get("app_id", ""))
    if not app_obj:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    if app_obj.status == "done":
        return _conflict("该简历已完成决策")
    if app_obj.stage != Stage.DECISION:
        return _conflict(f"当前阶段 {app_obj.stage.value} 不可决策(需先完成评估进入「决策」)")
    if not _can_access(uid, app_obj):
        return _forbidden("只能决策本部门负责的候选人")
    decision = d.get("decision", "reject")
    if decision not in ("offer", "reject", "hold"):
        return JSONResponse({"ok": False, "error": "decision 仅支持 offer/reject/hold"}, status_code=400)
    role = _role_of(uid)
    note = d.get("note", "")
    if decision == "hold":
        ENGINE.hold(app_obj.app_id, uid, note)          # 暂缓:撤销任何提议,保留在决策阶段
        return JSONResponse({"ok": True, "decision": "hold"})

    # 两段会签状态机(在 workflow/接口层强制,杜绝绕过):
    pending = app_obj.pending_decision
    if not pending:
        # 决策开放态:HR 提交 = 首签提议(路由部门);管理员可超管直签;部门此时无可终签项
        if role == "hr":
            ENGINE.propose_decision(app_obj.app_id, uid, decision, note)
            return JSONResponse({"ok": True, "decision": decision, "stage": "cosign_pending",
                                 "message": "已提交意见,等待用人部门会签"})
        if role == "admin":
            ENGINE.decide(app_obj.app_id, uid, decision, "[管理员直签] " + note)
            return JSONResponse({"ok": True, "decision": decision, "stage": "final"})
        return _conflict("两段会签:需 HR 先提交决策意见,用人部门方可会签")
    # 待会签态:仅用人部门/管理员可终签,且不能为自己的提议会签(职责分离)
    if uid == app_obj.pending_by:
        return _forbidden("不能为自己的提议会签,须由用人部门复签")
    if role not in ("department", "admin"):
        return _forbidden("仅用人部门/管理员可会签终签")
    if decision != pending:                              # 会签分歧 → 显式留痕
        note = f"[会签分歧] HR 提议 {pending} → 用人部门终签 {decision}。{note}"
    ENGINE.decide(app_obj.app_id, uid, decision, note)
    return JSONResponse({"ok": True, "decision": decision, "stage": "final"})


@app.post("/api/requisition")
async def api_requisition(req: Request) -> Any:
    """企业/部门上传自定义岗位场景(JD + 目标 + 域)。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin", "department"):
        return _forbidden("仅用人部门/HR/管理员可发起招聘需求")
    d = await req.json()
    rid = "req_" + secrets.token_hex(4)
    # role_id 只接受注册表中已知岗位,避免任意注入;未知则留空(走全局默认沙盒)
    role_id = d.get("role_id", "") or ""
    if role_id and get_role(role_id) is None:
        role_id = ""
    ENGINE.create_requisition(JobRequisition(
        req_id=rid, title=d.get("title", "岗位"), department=d.get("department", "部门"),
        headcount=int(d.get("headcount", 1) or 1),
        objective=d.get("objective", ""), jd_text=d.get("jd_text", ""),
        competency_domain=d.get("domain", "job_competency"), role_id=role_id,
        custom_dimensions=_parse_custom_dims(d.get("custom_dimensions")),
        created_by=uid))   # 创建者由会话决定,不信任客户端
    return JSONResponse({"ok": True, "req_id": rid})


def _parse_custom_dims(raw: Any) -> list:
    """把前端传入的岗位特定维度([{name,description}])清洗为 Dimension 列表(最多 5 条,去空/去重)。"""
    from ..schemas import Dimension
    out, seen = [], set()
    for item in (raw or [])[:8]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()[:24]
        desc = str(item.get("description", "")).strip()[:300]
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(Dimension(name=name, description=desc or name, max_score=5))
        if len(out) >= 5:
            break
    return out


@app.post("/api/requisition/gen_dimensions")
async def api_gen_dimensions(req: Request) -> Any:
    """AI 依据 JD/岗位信息生成 2~4 条岗位特定评估维度(Rubric)建议;失败/离线回退启发式模板。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin", "department"):
        return _forbidden("仅用人部门/HR/管理员可生成维度")
    d = await req.json()
    title = str(d.get("title", "")).strip()[:60]
    jd = str(d.get("jd_text", "")).strip()
    objective = str(d.get("objective", "")).strip()
    dims = await run_in_threadpool(_gen_custom_dimensions, title, objective, jd)
    return JSONResponse({"ok": True, "dimensions": dims})


def _gen_custom_dimensions(title: str, objective: str, jd: str) -> list:
    """生成岗位特定维度建议。优先 LLM(据 JD),否则确定性回退(仍与岗位标题相关)。"""
    base_hint = (f"岗位:{title or '(未填)'}\n目标:{objective or '(未填)'}\n"
                 f"JD:\n{(jd or '(未提供)')[:1500]}")
    if (not SETTINGS.is_mock) and SETTINGS.has_llm_key:
        from ..llm import build_messages
        sys = ("你是资深招聘专家。请为该岗位提出**基础通用五维(技术/问题解决/学习/沟通协作/Ownership)之外**的、"
               "真正体现本岗位差异化要求的 3 条评估维度(Rubric)。每条给出简短维度名与一句可用于评分的说明。只输出 JSON。")
        usr = (base_hint + "\n\n只输出 JSON:{\"dimensions\":[{\"name\":\"<维度名,≤12字>\","
               "\"description\":\"<评分说明,一句话,说明该维度考察什么、什么样算好>\"}]}")
        try:
            data = ENGINE.agent.llm.complete_json(build_messages(sys, usr),
                                                  endpoint=SETTINGS.policy, task="gen_dimensions", force=True,
                                                  retries=0, timeout=SETTINGS.interview_llm_timeout, default={})
            items = (data or {}).get("dimensions") if isinstance(data, dict) else None
            cleaned = []
            for it in (items or [])[:4]:
                if isinstance(it, dict):
                    nm = str(it.get("name", "")).strip()[:24]
                    de = str(it.get("description", "")).strip()[:300]
                    if nm:
                        cleaned.append({"name": nm, "description": de or nm})
            if cleaned:
                return cleaned
        except Exception:  # noqa: BLE001
            pass
    # 回退:基于岗位关键词的通用差异化维度(离线可用、可复现)
    kw = (title + " " + objective + " " + jd).lower()
    picks = []
    if any(k in kw for k in ("数据", "分析", "etl", "sql", "spark", "仓")):
        picks.append({"name": "数据质量意识", "description": "能否主动设计校验、监控与回溯,保证数据口径一致、可追溯。"})
    if any(k in kw for k in ("算法", "模型", "机器学习", "ml", "ai", "推荐")):
        picks.append({"name": "建模严谨性", "description": "指标定义、实验设计与离线在线一致性是否严谨、可复现。"})
    if any(k in kw for k in ("前端", "后端", "工程", "架构", "系统", "开发")):
        picks.append({"name": "工程规范与可维护性", "description": "代码结构、测试与文档是否规范,方案是否可扩展、易维护。"})
    if any(k in kw for k in ("客户", "销售", "运营", "商务", "bd")):
        picks.append({"name": "客户/业务敏感度", "description": "能否从业务与客户视角定义问题、量化价值并推动落地。"})
    picks.append({"name": "岗位场景落地力", "description": "能否把方案在本岗位真实业务场景中端到端落地并拿到可衡量结果。"})
    # 去重后取前 3
    seen, out = set(), []
    for p in picks:
        if p["name"] not in seen:
            seen.add(p["name"]); out.append(p)
        if len(out) >= 3:
            break
    return out


@app.post("/api/apply")
async def api_apply(req: Request) -> Any:
    """HR 代录入候选人:投递 → 初筛(过则停在"待面试",由 HR 手动运行评估)。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    d = await req.json()
    r = await run_in_threadpool(_intake, d.get("req_id", ""), d.get("name", "候选人"),
                                d.get("resume_text", ""), actor=uid,
                                candidate_id=d.get("candidate_id", ""), group=d.get("group", "NA"))
    return JSONResponse(r)


@app.post("/api/assess/{app_id}")
async def api_assess(req: Request, app_id: str) -> Any:
    """HR 手动「安排面试 / 运行评估」:对过初筛的候选人跑四阶段 Agent。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin"):
        return _forbidden("仅 HR/管理员可安排面试")
    app_obj = ENGINE.apps.get(app_id)
    if not app_obj:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    # 评估失败后转人工复核态:允许「重跑评估」(复用已保存的真实转写,不让候选人重答)
    is_error = bool(app_obj.report and any(
        f.type == "assess_error" for f in app_obj.report.findings))
    if app_obj.stage == Stage.SCREENING:
        await run_in_threadpool(ENGINE.run_assessment, app_id, actor=uid)
    elif is_error and app_obj.status != "done":
        await run_in_threadpool(ENGINE.retry_assessment, app_id, actor=uid)
    else:
        return _conflict(f"当前阶段 {app_obj.stage.value} 不可运行评估(仅「初筛通过/待面试」或评估失败可)")
    return JSONResponse({"ok": True, "app_id": app_id, "stage": ENGINE.apps[app_id].stage.value})


@app.get("/api/refer/{app_id}")
def api_refer_list(req: Request, app_id: str) -> Any:
    """跨部门精准内推:候选人对其他岗位的适配度排名(HR/管理员)。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin"):
        return _forbidden("仅 HR/管理员可查看跨部门内推")
    if app_id not in ENGINE.apps:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    return JSONResponse({"ok": True, "ranking": ENGINE.cross_dept_fit(app_id)})


@app.post("/api/refer/{app_id}")
async def api_refer_do(req: Request, app_id: str) -> Any:
    """把候选人转投到另一个岗位(同简历新建申请并初筛)。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    if _role_of(uid) not in ("hr", "admin"):
        return _forbidden("仅 HR/管理员可转投候选人")
    d = await req.json()
    r = ENGINE.refer_to(app_id, d.get("to_req", ""), actor=uid)
    return JSONResponse(r, status_code=200 if r.get("ok") else 400)


# ===================== 多源文档解析(简历 PDF/Word/txt 上传) ===================== #
_UPLOAD_HITS: Dict[str, list] = {}   # 公开上传简易限流(每 IP 60s 内次数)
_UPLOAD_MAX = 4 * 1024 * 1024


def _rate_ok(ip: str, bucket: Dict[str, list], limit: int = 12, window: float = 60.0) -> bool:
    now = time.time()
    if len(bucket) > 500:        # 清理过期冷 IP,避免长跑内存增长
        for k in [k for k, v in list(bucket.items()) if not v or now - v[-1] > window]:
            bucket.pop(k, None)
    hits = [t for t in bucket.get(ip, []) if now - t < window]
    if len(hits) >= limit:
        bucket[ip] = hits
        return False
    hits.append(now)
    bucket[ip] = hits
    return True


@app.post("/api/upload_resume")
async def api_upload_resume(req: Request, file: UploadFile = File(...)) -> Any:
    """解析上传的简历文件(PDF/Word/txt/md)→ 纯文本。公开:候选人投递页与 HR 录入都用。"""
    ip = (req.client.host if req.client else "?")
    if not _rate_ok(ip, _UPLOAD_HITS):
        return JSONResponse({"ok": False, "error": "上传过于频繁,请稍后再试"}, status_code=429)
    from ..tools import docparse
    if docparse.detect_format(file.filename or "") not in docparse.SUPPORTED:
        return JSONResponse({"ok": False, "error": "仅支持 PDF / Word(.docx) / txt / md"}, status_code=400)
    data = await file.read(_UPLOAD_MAX + 1)   # 至多读 4MB+1,超限即拒(不整包吞内存)
    if len(data) > _UPLOAD_MAX:
        return JSONResponse({"ok": False, "error": "文件过大(>4MB)"}, status_code=400)
    text, fmt = docparse.read_bytes(data, file.filename or "upload.txt")
    if not text or text.startswith("["):      # 解析失败/不支持 → 明确报错,不静默、不外泄细节
        return JSONResponse({"ok": False, "error": text or "解析为空,请检查文件", "format": fmt}, status_code=400)
    full = len(text)
    return JSONResponse({"ok": True, "format": fmt, "chars": full,
                         "truncated": full > 20000, "text": text[:20000]})


# ===================== 公开投递(候选人,无需登录) ===================== #
@app.get("/api/public/jobs")
def api_public_jobs() -> Any:
    """开放的岗位列表(候选人投递用,仅公开信息;只列 open 岗位)。"""
    return JSONResponse([{"req_id": r.req_id, "title": r.title, "department": r.department,
                          "objective": r.objective, "jd_text": r.jd_text}
                         for r in ENGINE.reqs.values() if getattr(r, "status", "open") == "open"])


@app.get("/api/public/status")
def api_public_status(app_id: str, name: str) -> Any:
    """候选人凭 app_id + 姓名 查粗粒度状态(不暴露分数/内部阶段细节)。"""
    a = ENGINE.apps.get(app_id)
    if not a or (a.candidate_name or "").strip() != (name or "").strip():
        return JSONResponse({"ok": False, "error": "未找到该投递,请核对编号与姓名"}, status_code=404)
    label = {"applied": "已收到,待初筛", "screening": "已通过初筛,等待安排面试",
             "interview": "面试评估中", "sandbox": "评估中",
             "human_interview": "评估完成,等待最终决定", "decision": "评估完成,等待最终决定",
             "offer": "恭喜!已进入录用环节,HR 将与你联系", "rejected": "很遗憾,本次未通过"}
    _rq = ENGINE.reqs.get(a.req_id)
    out = {"ok": True, "status": label.get(a.stage.value, a.stage.value),
           "candidate": a.candidate_name,
           "stage": a.stage.value,
           "job": _rq.title if _rq else "",
           "has_feedback": bool(a.report)}   # 评估已完成→前端可直达反馈
    # 未过初筛(且尚未进入面试评估)→ 附上可理解的原因,避免"被莫名挂掉"
    if a.stage == Stage.REJECTED and not a.report:
        rq = ENGINE.reqs.get(a.req_id)
        out["reason"] = _screen_reason(a, rq)
        out["gaps"] = _screen_gaps(a)
    return JSONResponse(out)


def _candidate_app(app_id: str, name: str):
    """候选人轻鉴权:app_id + 投递时姓名匹配(与 /api/public/status 一致)。返回 app 或 None。"""
    a = ENGINE.apps.get(app_id)
    if not a or (a.candidate_name or "").strip() != (name or "").strip():
        return None
    return a


@app.post("/api/public/interview/start")
async def api_public_interview_start(req: Request) -> Any:
    """候选人开始与 AI 面试官的实时对话面试(凭 app_id + 姓名)。"""
    d = await req.json()
    a = _candidate_app(d.get("app_id", ""), d.get("name", ""))
    if not a:
        return JSONResponse({"ok": False, "error": "未找到该投递,请核对编号与姓名"}, status_code=404)
    if a.stage.value == "rejected":
        rq = ENGINE.reqs.get(a.req_id)
        return JSONResponse({"ok": False, "error": "本次投递未通过初筛,暂不能进入面试",
                             "reason": _screen_reason(a, rq) if not a.report else None,
                             "gaps": _screen_gaps(a)}, status_code=400)
    return JSONResponse(await run_in_threadpool(ENGINE.start_interview, a.app_id))


@app.post("/api/public/interview/reply")
async def api_public_interview_reply(req: Request) -> Any:
    """候选人作答一轮(凭 app_id + 姓名);audio 字段预留给未来语音,当前忽略。"""
    d = await req.json()
    a = _candidate_app(d.get("app_id", ""), d.get("name", ""))
    if not a:
        return JSONResponse({"ok": False, "error": "未找到该投递"}, status_code=404)
    # NOTE(voice): 未来语音作答时,前端可传 d["audio"](base64/URL),此处接 ASR 转写后走同一逻辑。
    return JSONResponse(await run_in_threadpool(ENGINE.interview_reply, a.app_id, d.get("text", "")))


def _candidate_feedback(rep) -> Dict[str, Any]:
    """把内部评估报告转成**脱敏、鼓励性**的候选人反馈:只给方向,不给分数/内部标记。"""
    dims = sorted(rep.dimension_scores, key=lambda d: d.score, reverse=True)
    strengths = [d.dimension for d in dims[:2] if d.score >= (d.max_score * 0.6)]
    growth = [d.dimension for d in dims[::-1][:2] if d.score < (d.max_score * 0.6)]
    tone = {"strong_hire": "你的表现很突出", "hire": "你的整体表现不错",
            "hold": "感谢你认真完成面试", "reject": "感谢你参与本次面试"}.get(rep.recommendation, "感谢你参与本次面试")
    return {
        "greeting": f"{rep.candidate_name or '你'},{tone}。",
        "strengths": strengths or ["表达真诚、参与投入"],
        "growth": growth,
        "next": ("我们会尽快由 HR 复核并与你联系后续安排。" if rep.recommendation in ("strong_hire", "hire")
                 else "本次结果将由 HR 复核;无论结果如何,都欢迎你关注我们后续的岗位。"),
        "fairness": ("本次评估仅基于你在面试中展现的岗位相关能力证据,与姓名、性别、年龄、院校等无关;"
                     "评分维度与依据全程可审计。"),
    }


@app.get("/api/public/feedback")
def api_public_feedback(app_id: str, name: str) -> Any:
    """候选人自助查看**脱敏**面试反馈(凭 app_id + 姓名);仅在评估完成后可见。"""
    a = _candidate_app(app_id, name)
    if not a:
        return JSONResponse({"ok": False, "error": "未找到该投递,请核对编号与姓名"}, status_code=404)
    if not a.report:
        # 已答完、后台正在生成报告:给候选人一个明确、友好的「生成中」反馈,而非笼统报错
        if ENGINE.interview_finalizing(app_id):
            return JSONResponse({"ok": False, "status": "generating",
                                 "message": "你已完成 AI 面试,感谢认真作答!评估报告正在生成中(通常 1~2 分钟)。"
                                            "你可以稍后用同样的方式回来查看,最终结果也会由 HR 复核后邮件通知你。"},
                                status_code=202)
        return JSONResponse({"ok": False, "status": "not_done",
                             "message": "还没有可查看的反馈 —— 请先完成 AI 面试。若你刚投递还未面试,请先进入面试环节。"},
                            status_code=400)
    return JSONResponse({"ok": True, "feedback": _candidate_feedback(a.report)})


@app.post("/api/requisition/{rid}/close")
async def api_requisition_close(req: Request, rid: str) -> Any:
    """关闭岗位(不再对候选人开放投递)。HR/管理员/岗位创建者可操作。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    r = ENGINE.reqs.get(rid)
    if not r:
        return JSONResponse({"ok": False, "error": "岗位不存在"}, status_code=404)
    if _role_of(uid) not in ("hr", "admin") and uid != r.created_by:
        return _forbidden("仅 HR/管理员/岗位创建者可关闭岗位")
    r.status = "open" if getattr(r, "status", "open") == "closed" else "closed"
    ENGINE._persist()
    return JSONResponse({"ok": True, "req_id": rid, "status": r.status})


_HEADER_HINTS = ("任职要求", "岗位职责", "加分项", "团队协作", "责任", "职责", "requirements", "responsibilities")


def _screen_gaps(app) -> list:
    """从初筛匹配结果里取"未命中/部分命中"的硬需求(供候选人理解差距)。

    过滤掉被 JD 解析误当成需求的小标题(如"任职要求(必须)"),避免给候选人看无意义条目。
    """
    m = getattr(app, "match", None)
    if not m or not getattr(m, "items", None):
        return []
    gaps = []
    for it in m.items:
        if it.get("verdict") not in ("missing", "partial"):
            continue
        req = (it.get("requirement") or "").strip()
        low = req.lower()
        if not req or any(h in low for h in _HEADER_HINTS):
            continue
        gaps.append(req)
    return gaps[:4]


def _screen_reason(app, req) -> str:
    """初筛未过时,给候选人一段可理解、体面的原因(优先 LLM 润色,失败回退启发式)。"""
    m = getattr(app, "match", None)
    gaps = _screen_gaps(app)
    cov = round((getattr(m, "coverage", 0.0) or 0.0) * 100) if m else 0
    title = getattr(req, "title", "该岗位")
    if gaps:
        fb = (f"你的简历与「{title}」的硬性要求匹配度约 {cov}%,以下要求未能从简历中充分体现:"
              f"{'、'.join(gaps)}。建议补充相关的具体项目经历与可量化成果,或选择与你背景更契合的岗位。")
    else:
        fb = (f"你的简历与「{title}」的硬性要求匹配度不足(约 {cov}%),暂未进入面试环节。"
              f"建议补充更具体、可量化的岗位相关经历,或尝试更匹配的岗位。")
    try:
        if not SETTINGS.is_mock and getattr(SETTINGS, "has_llm_key", False):
            msgs = [
                {"role": "system", "content": "你是友善、尊重、鼓励的招聘助理。用 2-3 句中文向候选人说明"
                 "未通过初筛的原因,语气正向、给出可执行建议;不要提及分数、相似度或任何内部术语,不要夸大。"},
                {"role": "user", "content": f"岗位:{title}\n简历未充分体现的硬性要求:"
                 f"{'、'.join(gaps) or '与岗位硬性要求匹配度不足'}\n请给出简短、体面的反馈。"},
            ]
            out = (ENGINE.agent.llm.complete(msgs, task="screen_reason", max_tokens=600) or "").strip()
            if out:
                return out
    except Exception:  # noqa: BLE001
        pass
    return fb


@app.post("/api/public/apply")
async def api_public_apply(req: Request) -> Any:
    """候选人自助投递:仅能投已存在的岗位;投递后进初筛,不回传内部评分。"""
    d = await req.json()
    name = (d.get("name") or "").strip()
    resume = (d.get("resume_text") or "").strip()
    if not d.get("req_id") or not name or len(resume) < 10:
        return JSONResponse({"ok": False, "error": "请选择岗位并填写姓名与简历(简历至少 10 字)"}, status_code=400)
    rq = ENGINE.reqs.get(d["req_id"])
    if not rq or getattr(rq, "status", "open") != "open":
        return JSONResponse({"ok": False, "error": "该岗位已停止招聘"}, status_code=400)
    # 去重:同岗位 + 同姓名且未结案 → 视为重复投递,返回已有编号(防手抖双击/刷量)
    for a in ENGINE.apps.values():
        if a.req_id == d["req_id"] and (a.candidate_name or "").strip() == name and a.status != "done":
            return JSONResponse({"ok": True, "received": True, "app_id": a.app_id,
                                 "message": "你已投递过该岗位,我们正在处理,请勿重复投递。"})
    r = await run_in_threadpool(_intake, d["req_id"], name, resume, actor="candidate", group=d.get("group", "NA"))
    if not r.get("ok"):
        return JSONResponse(r, status_code=400)
    app_obj = ENGINE.apps.get(r["app_id"])
    # 未过初筛:回传可理解的原因 + 主要差距(不暴露分数),前端展示反馈卡而非进面试
    if app_obj and app_obj.stage == Stage.REJECTED:
        return JSONResponse({"ok": True, "received": True, "screened_out": True, "app_id": r["app_id"],
                             "reason": _screen_reason(app_obj, rq), "gaps": _screen_gaps(app_obj),
                             "message": "感谢投递,本次未通过初筛。"})
    # 过初筛:后台预热面试计划(解析 JD/简历 + 出题计划),候选人点"开始面试"时首题秒出
    ENGINE.prewarm_interview_async(r["app_id"])
    # 对候选人只回友好结果 + 查询编号(凭编号+姓名可查粗粒度状态);不暴露分数/内部阶段
    return JSONResponse({"ok": True, "received": True, "app_id": r["app_id"],
                         "message": "投递成功!请保存你的查询编号,可凭编号+姓名查询进度。"})


_SANDBOX_LABEL = {"mock": "确定性适配度", "sim": "模拟适配度(未绑定实操题库)",
                  "real": "实操沙盒·工具决策类(调用工具做决策,对标准答案判分)",
                  "real_data": "实操沙盒·数据分析类(实际编写并运行 Python 对标答)",
                  "gdpevo": "实操沙盒·企业业务类(真实企业业务任务,rubric 加权判分)"}


@app.get("/api/roles")
def api_roles(req: Request) -> Any:
    """岗位注册表:每个岗位的沙盒绑定与任务来源(体现多岗位平台/泛化)。登录可见。"""
    uid, deny = _guard(req)
    if deny:
        return deny
    # 注:不对外暴露具体数据集/来源名(benchmark/source),这些属于文档信息,不出现在平台 UI。
    rows = [{"role_id": r.role_id, "title": r.title, "sandbox_method": r.sandbox_method,
             "sandbox_label": _SANDBOX_LABEL.get(r.sandbox_method, r.sandbox_method),
             "benchmark": "", "source": "", "blurb": r.blurb,
             "domain": r.domain, "jd": r.load_jd()}
            for r in list_roles()]
    return JSONResponse({"roles": rows})


@app.get("/api/research")
def api_research(req: Request) -> Any:
    """研究证据面板:读取 results/ 下的离线评测产物(读简历保真度等),供看板可视化。

    这些是 CLI 评测脚本(run_resume_eval 等)的真实产物;缺失即返回空,不伪造。
    """
    uid, deny = _guard(req)
    if deny:
        return deny

    def _load(name: str) -> Any:
        p = os.path.join(ROOT, "results", name)
        if os.path.isfile(p):
            try:
                return json.load(open(p, encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return None
        return None

    out: Dict[str, Any] = {"resume_eval": None, "roles_tsr": None, "fairness": None, "cost": None}
    j = _load("resume_eval.json")
    if j:
        out["resume_eval"] = {"lang": j.get("lang"), "n": j.get("n"),
                              "accuracy_pct": j.get("accuracy_pct"), "by_level": j.get("by_level")}
    rj = _load("roles_eval.json")
    if rj:
        out["roles_tsr"] = {"model": rj.get("model"),
                            "roles": [{"title": r.get("title"), "sandbox_method": r.get("sandbox_method"),
                                       "benchmark": r.get("benchmark"), "source": r.get("source"),
                                       "tsr": r.get("tsr"), "n_correct": r.get("n_correct"),
                                       "n_cases": r.get("n_cases")} for r in rj.get("roles", [])]}
    fj = _load("resume_fairness.json")
    if fj and fj.get("fairness"):
        out["fairness"] = {"lang": fj.get("lang"), "shared_jd": fj.get("shared_jd"),
                           **fj["fairness"]}
    cj = _load("sandbox_eval.json")
    if cj and cj.get("rows"):
        s = cj.get("summary", {})
        rows = sorted(
            [{"model": r.get("model"), "tsr": r.get("overall_tsr"),
              "tokens": r.get("total_tokens"), "wall_sec": r.get("wall_sec")}
             for r in cj["rows"]],
            key=lambda x: (-(x["tsr"] or 0), x["tokens"] or 0))
        out["cost"] = {"benchmark": s.get("benchmark"), "domain": s.get("domain"),
                       "n_tasks": s.get("n_tasks"), "top_tsr": s.get("top_tsr"),
                       "cheapest_at_top": s.get("cost_efficient_at_top"),
                       "reference": s.get("reference_model"), "models": rows}
    return JSONResponse(out)


@app.get("/api/health")
def health() -> Any:
    from ..version import build_info
    return {"ok": True, "mode": SETTINGS.mode, "seeded": _SEEDED["done"], "build": build_info()}
