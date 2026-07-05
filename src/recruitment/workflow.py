"""招聘工作流引擎(ATS):驱动 TalentTwin,管理简历在公司流程中的流转。

真实公司场景(KDD 7.1 价值&真实 / 7.6 人机交互):
- 角色:部门(用人方)、HR、面试官 —— 各自顺手的入口与权限。
- 简历流转:需求(部门)→投递→初筛(匹配)→面试(Agent)→沙盒→决策(HR/部门会签)→offer/拒。
  每一步留痕(RoutingEvent),可转交/评论/指派/审批。
- 通知:流转到某人时触发 notify 回调(由 web 层注入,默认无操作)。
- 企业可上传自定义岗位场景(JobRequisition.jd_text/competency_domain)。

引擎为内存存储(可持久化 JSON),时间戳由调用方注入(沙盒内不取系统时钟)。
"""

from __future__ import annotations

import os
import threading
from typing import Any, Callable, Dict, List, Optional

from ..config import Settings, load_settings
from ..orchestrator import CandidateInput, TalentDataAgent
from ..schemas import (Application, JobRequisition, RoutingEvent, Stage, User)
from ..store import JsonStore

NotifyFn = Callable[[str, str], None]  # (open_id_or_chat, text) -> None


def _detect_lang(text: str) -> str:
    """按 CJK 字符占比粗判 JD 语言:CJK 极少 → 英文岗(en),否则中文(zh)。"""
    t = text or ""
    cjk = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
    letters = sum(1 for ch in t if ch.isalpha())
    if letters == 0:
        return "zh"
    return "en" if (cjk / letters) < 0.15 else "zh"


class WorkflowEngine:
    def __init__(self, settings: Optional[Settings] = None,
                 notify: Optional[NotifyFn] = None,
                 now: Optional[Callable[[], str]] = None,
                 store_path: Optional[str] = None):
        self.settings = settings or load_settings()
        self.agent = TalentDataAgent(self.settings)
        self.notify = notify or (lambda who, text: None)
        self.now = now or (lambda: "")
        self.users: Dict[str, User] = {}
        self.reqs: Dict[str, JobRequisition] = {}
        self.apps: Dict[str, Application] = {}
        # 候选人瞬态数据(简历文本/persona/脚本台词/分组)旁挂,避免污染 pydantic 模型
        self._cand: Dict[str, Dict[str, Any]] = {}
        # 交互式面试会话(候选人与 AI 面试官实时对话):app_id -> 会话状态(内存瞬态,不持久化)
        self._interviews: Dict[str, Dict[str, Any]] = {}
        # 面试计划预热缓存(内存瞬态):过初筛后后台提前算好 role/profile/plan,开场首题秒出
        self._plan_cache: Dict[str, Dict[str, Any]] = {}
        self._plan_locks: Dict[str, threading.Lock] = {}
        self._plan_locks_guard = threading.Lock()
        # JD 解析缓存(按 req_id):同岗位所有候选人共用,避免逐人重复 LLM 解析(开场提速关键)
        self._role_cache: Dict[str, Any] = {}
        self.cohort_csv: Optional[str] = None
        self.store = JsonStore(store_path)
        # 并发写锁:多个评估/面试可能被 FastAPI 放到线程池并行执行,序列化落盘避免 JSON 损坏。
        self._io_lock = threading.RLock()
        # 收尾评估锁:沙盒选择/用量统计是进程级全局态,序列化后台评估避免并发串扰。
        self._assess_lock = threading.Lock()
        self._load()

    # --- 持久化(JSON,重启不丢) --------------------------------------- #
    def _portable_path(self, path: Optional[str]) -> Optional[str]:
        """落盘时把位于仓库根内的绝对路径转成相对路径,避免把作者机器目录写进可提交的状态文件。"""
        if not path or not os.path.isabs(path):
            return path
        root = getattr(self.settings, "repo_root", "") or os.getcwd()
        try:
            root_abs = os.path.abspath(root)
            if os.path.commonpath([os.path.abspath(path), root_abs]) == root_abs:
                return os.path.relpath(path, root_abs)
        except (ValueError, OSError):
            pass
        return path

    def _persist(self) -> None:
        with self._io_lock:
            self.store.save({
                "reqs": {k: v.model_dump() for k, v in self.reqs.items()},
                "apps": {k: v.model_dump() for k, v in self.apps.items()},
                "cand": self._cand,
                "users": {k: v.model_dump() for k, v in self.users.items()},
                "cohort_csv": self._portable_path(self.cohort_csv),
                "interviews": self._interviews,   # 进行中面试会话(可序列化),重启后可续答
            })

    def reload_from_disk(self) -> Dict[str, int]:
        """清空内存态并从当前 store 文件重新载入(用于「重置到候选人基线版本」)。"""
        with self._io_lock:
            self.reqs.clear()
            self.apps.clear()
            self.users.clear()
            self._cand.clear()
            self._interviews.clear()
            self._plan_cache.clear()
            self._role_cache.clear()
            self._load()
        return {"apps": len(self.apps), "reqs": len(self.reqs), "users": len(self.users)}

    def _load(self) -> None:
        data = self.store.load()
        for k, v in (data.get("users") or {}).items():
            try:
                self.users[k] = User(**v)
            except Exception:  # noqa: BLE001
                pass
        for k, v in (data.get("reqs") or {}).items():
            try:
                self.reqs[k] = JobRequisition(**v)
            except Exception:  # noqa: BLE001
                pass
        for k, v in (data.get("apps") or {}).items():
            try:
                self.apps[k] = Application(**v)  # 嵌套 report/match 由 pydantic 自动还原
            except Exception:  # noqa: BLE001
                pass
        self._cand.update(data.get("cand") or {})
        self._interviews.update(data.get("interviews") or {})
        if data.get("cohort_csv"):
            self.cohort_csv = data["cohort_csv"]

    # --- 主数据 ---------------------------------------------------------- #
    def add_user(self, user: User) -> User:
        self.users[user.user_id] = user
        self._persist()
        return user

    def create_requisition(self, req: JobRequisition) -> JobRequisition:
        self.reqs[req.req_id] = req
        self._persist()
        return req

    def _log(self, app: Application, actor: str, action: str, note: str = "",
             to_stage: Optional[Stage] = None) -> None:
        ev = RoutingEvent(ts=self.now(), actor=actor, action=action,
                          from_stage=app.stage.value,
                          to_stage=to_stage.value if to_stage else None, note=note)
        app.history.append(ev)
        if to_stage:
            app.stage = to_stage
        self._persist()

    # --- 简历流转动作 ---------------------------------------------------- #
    def submit_application(self, app_id: str, req_id: str, candidate_id: str,
                           candidate_name: str, resume_text: str, group: str = "NA",
                           persona: str = "normal",
                           scripted_replies: Optional[List[str]] = None) -> Application:
        app = Application(app_id=app_id, req_id=req_id, candidate_id=candidate_id,
                          candidate_name=candidate_name, stage=Stage.APPLIED, owner="")
        app.comments.append({"author": "system", "text": "简历已投递"})
        self._cand[app_id] = {"resume_text": resume_text, "group": group,
                              "persona": persona, "scripted": scripted_replies}
        self.apps[app_id] = app
        self._log(app, actor=candidate_id, action="submit", note="投递简历")
        return app

    def screen(self, app_id: str, actor: str = "system") -> Application:
        """初筛:双画像匹配门控。过则进面试队列,否则拒。"""
        app = self.apps[app_id]
        req = self.reqs[app.req_id]
        from ..pipeline import matching, profiling
        role = profiling.parse_jd(req.jd_text, "role_" + req.req_id, self.settings)
        prof = profiling.parse_resume(self._cand.get(app_id, {}).get("resume_text", ""),
                                      app.candidate_id, app.candidate_name,
                                      self.settings, self.agent.llm)
        match = matching.match_requirements(role, prof, self.settings)
        app.match = match
        if match.passed_gate:
            self._log(app, actor, "advance", "初筛通过:简历与岗位要求语义匹配达标", Stage.SCREENING)
            self.notify(self._owner_open_id(req.created_by),
                        f"[初筛通过] {app.candidate_name} 投递「{req.title}」,简历与岗位要求匹配达标")
        else:
            self._log(app, actor, "reject", "未通过初筛:简历与岗位硬性要求匹配不足", Stage.REJECTED)
            app.status = "done"
        return app

    def run_assessment(self, app_id: str, actor: str = "system") -> Application:
        """跑 Agent:面试→评分→核验→报告→沙盒。完成后按是否需复核流转到决策。"""
        app = self.apps[app_id]
        req = self.reqs[app.req_id]
        cd = self._cand.get(app_id, {})
        cand = CandidateInput(candidate_id=app.candidate_id, name=app.candidate_name,
                              resume_text=cd.get("resume_text", ""),
                              persona=cd.get("persona", "normal"),
                              scripted_replies=cd.get("scripted"), group=cd.get("group", "NA"))
        self._log(app, actor, "advance", "进入交互面试", Stage.INTERVIEW)
        # 按岗位绑定真沙盒:该需求关联了注册表岗位时,临时把 agent 的沙盒选择切到对应 benchmark,
        # 评估完立即还原(单进程顺序执行;try/finally 保证不串岗)。
        _snap = self._apply_req_sandbox(req)
        _usage0 = self._usage_snapshot()
        try:
            run = self.agent.assess(objective=req.objective, jd_text=req.jd_text,
                                    candidate=cand, cohort_csv=self.cohort_csv,
                                    custom_dimensions=getattr(req, "custom_dimensions", None))
        except Exception as exc:  # noqa: BLE001 —— 评估中途异常不致命:落盘+转人工+可重跑
            return self._handle_assess_failure(app, req, exc)
        finally:
            self._restore_sandbox(_snap)
        if run.report:
            run.report.llm_usage = self._usage_delta(_usage0)
        app.report = run.report
        self._log(app, "agent", "advance", "数字分身沙盒完成", Stage.SANDBOX)
        # AI 评估(AI 面试 + 沙盒)完成 → 进入「人工复试」:人不被完全替代,
        # 由招聘方结合 AI 报告(维度证据 / 沙盒表现 / 建议追问)进一步面试后再做最终决策。
        app.owner = req.created_by
        self._log(app, "agent", "advance",
                  f"AI 评估完成(推荐={run.report.recommendation} 总分{run.report.total_score})→ 待人工复试",
                  Stage.HUMAN_INTERVIEW)
        self.notify(self._owner_open_id(req.created_by),
                    f"[待人工复试] {app.candidate_name}「{req.title}」AI 评估完成,总分{run.report.total_score} "
                    f"推荐={run.report.recommendation}{'(建议重点人工复核)' if run.report.needs_human_review else ''},"
                    f"请结合 AI 报告安排复试后决策。")
        return app

    def _apply_req_sandbox(self, req):
        """若需求关联了注册表岗位,按其绑定切换 agent 的沙盒选择;返回快照供还原。"""
        s = self.agent.settings
        snap = (s.sandbox_method, getattr(s, "job_bench_dataset", None), getattr(s, "sop_bench_name", None))
        role_id = getattr(req, "role_id", "") or ""
        if role_id:
            try:
                from ..roles import apply_role_sandbox, get_role
                role = get_role(role_id)
                if role:
                    apply_role_sandbox(s, role)
            except Exception:  # noqa: BLE001 —— 绑定失败不阻断评估,保持全局默认
                pass
        return snap

    def _restore_sandbox(self, snap) -> None:
        s = self.agent.settings
        s.sandbox_method, s.job_bench_dataset, s.sop_bench_name = snap

    # --- LLM 用量(成本/延迟可观测,7.5)------------------------------- #
    def _usage_snapshot(self) -> Dict[str, float]:
        return dict(self.agent.llm.usage)

    def _usage_delta(self, before: Dict[str, float]) -> Dict[str, Any]:
        """本次评估相较调用前的 LLM 增量用量(调用数/tokens/延迟)。"""
        now = self.agent.llm.usage
        calls = int(now["calls"] - before.get("calls", 0))
        ptok = int(now["prompt_tokens"] - before.get("prompt_tokens", 0))
        ctok = int(now["completion_tokens"] - before.get("completion_tokens", 0))
        lat = round(float(now["latency_sec"]) - float(before.get("latency_sec", 0.0)), 3)
        return {"calls": calls, "errors": int(now["errors"] - before.get("errors", 0)),
                "latency_sec": lat, "prompt_tokens": ptok, "completion_tokens": ctok,
                "total_tokens": ptok + ctok,
                "avg_latency_sec": round(lat / calls, 3) if calls else 0.0}

    # --- 容错:评估中途异常(LLM/网络/解析)不致命,可重跑 --------------- #
    def _error_report(self, app: Application, req: JobRequisition, err: str,
                      transcript: Optional[Any] = None):
        """评估失败时的兜底报告:置人工复核、保留已有转写、记录错误,支持稍后重跑。"""
        from ..pipeline import interviewer
        from ..schemas import AssessmentReport, VerificationFinding
        rep = AssessmentReport(
            candidate_id=app.candidate_id, candidate_name=app.candidate_name,
            role=interviewer.clean_role_title(req.title or ""),
            total_score=0.0, recommendation="hold", confidence=0.0,
            needs_human_review=True,
            findings=[VerificationFinding(
                type="assess_error", severity="warning",
                message=f"自动评估未完成(可在看板「重跑评估」),已转人工复核:{err[:200]}")],
            narrative=f"评估流程执行中中断({err[:120]})。系统已保留已收集的信息并转交人工复核,"
                      f"HR 可稍后重跑评估或依据面试转写人工判断。")
        if transcript is not None:
            rep.transcript = [t.model_dump() for t in transcript.turns]
        return rep

    def _handle_assess_failure(self, app: Application, req: JobRequisition,
                               exc: Exception, transcript: Optional[Any] = None) -> Application:
        """异常收口:落盘兜底报告 → 流转到决策(需人工复核)→ 通知负责人 → 持久化。"""
        err = f"{type(exc).__name__}: {exc}"
        app.report = self._error_report(app, req, err, transcript)
        app.comments.append({"author": "system", "text": f"⚠ 评估未完成(可重跑):{err[:200]}"})
        self._log(app, "agent", "route", f"评估异常→转人工复试:{err[:120]}", Stage.HUMAN_INTERVIEW)
        app.owner = req.created_by
        self.notify(self._owner_open_id(req.created_by),
                    f"[评估失败·需人工] {app.candidate_name}「{req.title}」评估中断:{err[:80]}。"
                    f"可在看板重跑评估。")
        self._persist()
        return app

    def retry_assessment(self, app_id: str, actor: str = "system") -> Application:
        """重跑评估:优先复用已保存的真实面试转写(不让候选人重答);无转写则重跑模拟评估。"""
        from ..schemas import DialogueTurn, InterviewTranscript
        app = self.apps[app_id]
        req = self.reqs[app.req_id]
        cd = self._cand.get(app_id, {})
        saved = (app.report.transcript if app.report else None) or []
        self._log(app, actor, "advance", "重跑评估", Stage.INTERVIEW)
        cand = CandidateInput(candidate_id=app.candidate_id, name=app.candidate_name,
                              resume_text=cd.get("resume_text", ""),
                              persona=cd.get("persona", "normal"),
                              scripted_replies=cd.get("scripted"), group=cd.get("group", "NA"))
        transcript = None
        if saved:
            try:
                transcript = InterviewTranscript(
                    candidate_id=app.candidate_id,
                    scenario=app.report.role if app.report else "",
                    turns=[DialogueTurn(**t) for t in saved])
            except Exception:  # noqa: BLE001 —— 转写损坏则退化为重新模拟
                transcript = None
        _snap = self._apply_req_sandbox(req)
        _usage0 = self._usage_snapshot()
        try:
            run = self.agent.assess(objective=req.objective, jd_text=req.jd_text, candidate=cand,
                                    cohort_csv=self.cohort_csv, interview_transcript=transcript,
                                    custom_dimensions=getattr(req, "custom_dimensions", None))
        except Exception as exc:  # noqa: BLE001
            return self._handle_assess_failure(app, req, exc, transcript)
        finally:
            self._restore_sandbox(_snap)
        if run.report:
            run.report.llm_usage = self._usage_delta(_usage0)
        app.report = run.report
        self._log(app, "agent", "advance", "重跑完成", Stage.SANDBOX)
        self._log(app, "agent", "route",
                  f"推荐={run.report.recommendation} 复核={run.report.needs_human_review}", Stage.DECISION)
        if run.report.needs_human_review:
            app.owner = req.created_by
        self._persist()
        return app

    # --- 交互式 AI 面试(候选人与 AI 面试官实时对话)-------------------- #
    _REPLY_WINDOW_SEC = 60
    _REPLY_MAX_PER_WINDOW = 20        # 单会话每分钟最多作答次数(防刷爆 LLM 成本)
    _MAX_SCAFFOLD = 2
    _MAX_REDIRECT = 2                 # 同一题被判离题的重试预算,用尽则强制推进
    _MAX_CLARIFY = 1                  # 同一题"空泛答"的澄清追问预算(用尽则推进,避免死循环)
    _MAX_COLLAB = 3                   # AI 同事协作演练每题的往复轮数(开场 + 2 次追进)
    _MAX_TOTAL_TURNS = 10             # 候选人作答总轮次硬上限:达上限即收尾评分(控时长/成本,体验更聚焦)

    def _last_candidate_text(self, sess: Dict[str, Any]) -> str:
        for t in reversed(sess.get("turns", [])):
            if t.get("speaker") == "candidate":
                return t.get("text", "")
        return ""

    def _plan_lock(self, app_id: str) -> threading.Lock:
        with self._plan_locks_guard:
            lk = self._plan_locks.get(app_id)
            if lk is None:
                lk = threading.Lock()
                self._plan_locks[app_id] = lk
            return lk

    def _interview_context(self, app_id: str) -> Dict[str, Any]:
        """构建(并缓存)一场面试所需的 role/profile/plan(含 LLM 解析)。

        这几步是开场耗时的主因(解析 JD + 解析简历 + 生成出题计划,各一次 LLM 调用)。
        同一 app 并发只计算一次;命中缓存直接返回,使"开始面试"首题几乎秒出。
        """
        cached = self._plan_cache.get(app_id)
        if cached:
            return cached
        with self._plan_lock(app_id):
            cached = self._plan_cache.get(app_id)   # 双检:等锁期间可能已被预热填好
            if cached:
                return cached
            from ..domains import get_competency
            from ..pipeline import interviewer, planner, profiling
            app = self.apps[app_id]
            req = self.reqs[app.req_id]
            s = self.settings
            domain = getattr(req, "competency_domain", None) or s.domain
            competency = get_competency(domain)
            # JD 对同岗位所有候选人一致 → 解析结果按 req_id 缓存复用,省掉逐人的 JD 解析 LLM 调用
            role = self._role_cache.get(req.req_id)
            if role is None:
                role = profiling.parse_jd(req.jd_text, "role_" + req.req_id, s, self.agent.llm)
                role.title = interviewer.clean_role_title(req.title or role.title)   # 展示用干净岗位名
                role.target_dimensions = competency.dimension_names()
                self._role_cache[req.req_id] = role
            profile = profiling.parse_resume(self._cand.get(app_id, {}).get("resume_text", ""),
                                             app.candidate_id, app.candidate_name, s, self.agent.llm)
            plan = planner.build_plan(competency, role, profile, s, self.agent.llm)
            probes = plan.probes[: s.interview_max_turns]
            # 协作演练固定为最后一道考题:把沟通/协作维度统一移到末尾
            probes = ([p for p in probes if not self._is_collab_dim(p.dimension)]
                      + [p for p in probes if self._is_collab_dim(p.dimension)])
            lang = _detect_lang(req.jd_text)   # 英文 JD → 英文提问,避免跨语言错配
            ctx = {"role": role, "domain": domain, "profile": profile, "probes": probes, "lang": lang}
            self._plan_cache[app_id] = ctx
            return ctx

    def prewarm_interview(self, app_id: str) -> None:
        """后台预热:候选人过初筛后提前算好面试计划,点"开始面试"时首题秒出。失败不影响正常开场。"""
        app = self.apps.get(app_id)
        if not app or app.stage not in (Stage.SCREENING, Stage.INTERVIEW):
            return
        if app_id in self._plan_cache or app_id in self._interviews:
            return
        try:
            self._interview_context(app_id)
        except Exception:
            pass

    def prewarm_interview_async(self, app_id: str) -> None:
        """非阻塞触发预热(投递响应无需等待)。"""
        threading.Thread(target=self.prewarm_interview, args=(app_id,), daemon=True).start()

    def start_interview(self, app_id: str) -> Dict[str, Any]:
        """开一场候选人主导的实时面试:构建出题计划,返回面试官第一题。

        - 需候选人已过初筛(stage=SCREENING/INTERVIEW)。
        - 会话状态**可序列化持久化**(重启不丢);若已有进行中会话则**断点续答**,返回当前待答问题。
        - role/profile/plan 复用初筛后预热的缓存(命中则首题几乎秒出)。
        """
        from ..pipeline import interviewer
        app = self.apps.get(app_id)
        if not app:
            return {"ok": False, "error": "投递不存在"}
        # 断点续答:已有会话直接返回最后一个面试官问题
        sess = self._interviews.get(app_id)
        if sess and sess.get("finalizing"):   # 已答完、后台评估中:不重开,直接给收尾语
            return {"ok": True, "done": True, "closing": self._CLOSING_MSG, "message": self._CLOSING_MSG}
        if sess:
            last_q = next((t for t in reversed(sess["turns"]) if t["speaker"] == "interviewer"), None)
            if last_q:
                # 回传完整轮次(仅 text/speaker/维度),让前端断点续答时重建气泡
                hist = [{"speaker": t["speaker"], "text": t["text"],
                         "dimension": t.get("probe_dimension"), "move": t.get("move")}
                        for t in sess["turns"]]
                return {"ok": True, "done": False, "resumed": True, "question": last_q["text"],
                        "dimension": last_q.get("probe_dimension"), "turn": sess["pi"],
                        "total": len(sess["probes"]), "answered": self._answered(sess),
                        "history": hist}
        if app.stage not in (Stage.SCREENING, Stage.INTERVIEW):
            return {"ok": False, "error": "当前阶段不可开始面试(需先通过初筛)"}
        req = self.reqs[app.req_id]
        s = self.settings
        ctx = self._interview_context(app_id)   # 命中预热缓存则跳过 3 次 LLM 解析,直接出首题
        role, domain, profile = ctx["role"], ctx["domain"], ctx["profile"]
        probes, lang = ctx["probes"], ctx["lang"]
        if not probes:
            return {"ok": False, "error": "无法生成面试题"}
        itv = interviewer.Interviewer(s, role, self.agent.llm, lang=lang, use_llm=s.interview_llm)
        collab_round = 0
        collab_extra: Dict[str, Any] = {}
        # 协作/沟通维度作为最后一题:面试官只说"引入 AI 同事"的过渡语,不再夹带其它维度考察问题(避免杂糅)
        greet = itv.opening(app.candidate_name)
        if self._is_collab_dim(probes[0].dimension):
            intro = greet + "\n\n" + itv.colleague_intro(probes[0])
            turns = [{"index": 0, "speaker": "interviewer", "text": intro,
                      "move": "advance", "probe_dimension": probes[0].dimension}]
            opening = itv.colleague_turn(probes[0], round_idx=1)
            turns.append({"index": 1, "speaker": "ai_colleague", "text": opening,
                          "probe_dimension": probes[0].dimension})
            start_idx = 1
            collab_round = 1
            q = intro
            collab_extra = {"colleague_join": True, "colleague_name": interviewer._COLLEAGUE_NAME,
                            "colleague": {"name": interviewer._COLLEAGUE_NAME, "text": opening}}
        else:
            q = greet + "\n\n" + itv.ask(probes[0], "advance")
            turns = [{"index": 0, "speaker": "interviewer", "text": q,
                      "probe_dimension": probes[0].dimension}]
            start_idx = 0
        # 只存**可 JSON 序列化**的状态(model_dump),重启后可无损重建对象
        self._interviews[app_id] = {
            "req_id": req.req_id, "competency_domain": domain, "lang": lang,
            "role": role.model_dump(), "profile": profile.model_dump(),
            "probes": [p.model_dump() for p in probes],
            "pi": 0, "idx": start_idx, "covered": [], "scaffolds": 0, "redirects": 0, "clarifies": 0,
            "collab_round": collab_round,
            "reply_ts": [],
            "turns": turns,
        }
        self._plan_cache.pop(app_id, None)   # 会话已建,预热缓存可释放
        self._log(app, app.candidate_id, "advance", "开始 AI 交互面试", Stage.INTERVIEW)
        return {"ok": True, "done": False, "question": q, "dimension": probes[0].dimension,
                "turn": 0, "total": len(probes), "answered": 0, **collab_extra}

    @staticmethod
    def _is_collab_dim(dim: str) -> bool:
        return ("沟通" in (dim or "")) or ("协作" in (dim or ""))

    def interview_progress(self, app_id: str) -> Optional[Dict[str, Any]]:
        """进行中面试的进度(供看板/详情展示 N/M);无进行中会话返回 None。"""
        sess = self._interviews.get(app_id)
        if not sess:
            return None
        total = len(sess["probes"])
        # 按"当前进行到第几道主题题"展示(而非原始作答轮次:含追问/协作会超过题量,导致 N>M 观感异常)
        answered = min(sess.get("pi", 0) + 1, total)
        return {"active": True, "answered": answered,
                "total": total, "dimension": sess["probes"][sess["pi"]]["dimension"]}

    def interview_finalizing(self, app_id: str) -> bool:
        """候选人已答完、后台正在生成评估报告(报告尚未就绪)时为 True。"""
        sess = self._interviews.get(app_id)
        return bool(sess and sess.get("finalizing"))

    def interview_reply(self, app_id: str, text: str) -> Dict[str, Any]:
        """候选人作答一轮:记录回答→自适应决策→返回下一题;题目覆盖完则收尾评分。"""
        import time as _time

        from ..pipeline import adaptive, voice
        from ..pipeline import interviewer as _itv_mod
        from ..schemas import DialogueTurn, InterviewPlan, Probe, RoleSpec
        sess = self._interviews.get(app_id)
        if not sess:
            return {"ok": False, "error": "面试会话不存在或已结束,请重新开始"}
        if sess.get("finalizing"):     # 已答完、后台评估中:幂等返回收尾语,不再收新作答
            return {"ok": True, "done": True, "closing": self._CLOSING_MSG, "message": self._CLOSING_MSG}
        text = (text or "").strip()
        if not text:
            return {"ok": False, "error": "回答不能为空"}
        if len(text) > 4000:
            return {"ok": False, "error": "回答过长(上限 4000 字),请精简。"}
        # 限流:单会话滑窗内作答次数上限,防刷爆 LLM 成本
        now = _time.time()
        sess["reply_ts"] = [t for t in sess.get("reply_ts", []) if now - t < self._REPLY_WINDOW_SEC]
        if len(sess["reply_ts"]) >= self._REPLY_MAX_PER_WINDOW:
            return {"ok": False, "error": "作答过于频繁,请稍候几秒再试。"}
        sess["reply_ts"].append(now)

        # 从可序列化状态重建对象(支持重启后续答)
        probes = [Probe(**p) for p in sess["probes"]]
        role = RoleSpec(**sess["role"])
        plan = InterviewPlan(probes=probes, coverage_dimensions=list({p.dimension for p in probes}))
        pi = sess["pi"]
        probe = probes[pi]
        idx = sess["idx"] + 1
        c_turn = DialogueTurn(index=idx, speaker="candidate", text=text, probe_dimension=probe.dimension)
        c_turn.engagement = adaptive.detect_engagement(c_turn)
        if self.settings.enable_voice:
            c_turn.voice = voice.analyze_voice(idx, text)
        sess["turns"].append(c_turn.model_dump())
        sess["idx"] = idx
        sess["covered"].append(probe.dimension)
        # 传**富参考**(维度+意图+场景)而非仅短意图,让跑题判定用词覆盖更全、更少误伤
        probe_ref = " ".join(str(x) for x in (probe.dimension, probe.intent,
                                              getattr(probe, "scenario_hook", "") or "") if x)
        decision = adaptive.decide_next(c_turn, probe.dimension, probe_ref, sess["covered"], plan)
        itv = _itv_mod.Interviewer(self.settings, role, self.agent.llm, lang=sess.get("lang", "zh"),
                                   use_llm=self.settings.interview_llm)
        move = decision["move"] if self.settings.enable_adaptive else "advance"

        # 硬上限:候选人作答达 _MAX_TOTAL_TURNS 轮即收尾,不再追问/续进(控时长与成本)
        hard_stop = self._answered(sess) >= self._MAX_TOTAL_TURNS

        # 协作/沟通维度:AI 同事(Allen)多轮协作演练——未达轮数上限时,由 Allen 据候选人上一答继续追进
        if not hard_stop and self._is_collab_dim(probe.dimension) and sess.get("collab_round", 0) < self._MAX_COLLAB:
            sess["collab_round"] = sess.get("collab_round", 0) + 1
            idx += 1
            ct = itv.colleague_turn(probe, prev_answer=text, round_idx=sess["collab_round"])
            sess["turns"].append({"index": idx, "speaker": "ai_colleague", "text": ct,
                                  "probe_dimension": probe.dimension})
            sess["idx"] = idx
            self._persist()
            # Allen 独立发言(前端渲染为「AI 同事」气泡,不再拼进面试官问题)
            return {"ok": True, "done": False, "question": "",
                    "colleague": {"name": _itv_mod._COLLEAGUE_NAME, "text": ct},
                    "dimension": probe.dimension, "move": "collab",
                    "turn": pi, "total": len(probes), "answered": self._answered(sess)}

        # 低参与→脚手架追问(有预算),停在当前题
        if not hard_stop and move == "scaffold" and sess["scaffolds"] < self._MAX_SCAFFOLD:
            sess["scaffolds"] += 1
            idx += 1
            sq = itv.ask(probe, "scaffold", prev_answer=text)
            sess["turns"].append({"index": idx, "speaker": "interviewer", "text": sq,
                                  "move": "scaffold", "probe_dimension": probe.dimension})
            sess["idx"] = idx
            self._persist()
            return {"ok": True, "done": False, "question": sq, "dimension": probe.dimension,
                    "move": "scaffold", "turn": pi, "total": len(probes), "answered": self._answered(sess)}

        # 离题→**重述当前维度**(不跳下一维),重试预算用尽才推进
        if not hard_stop and move == "redirect" and sess["redirects"] < self._MAX_REDIRECT:
            sess["redirects"] += 1
            idx += 1
            rq = itv.ask(probe, "redirect", prev_answer=text)
            sess["turns"].append({"index": idx, "speaker": "interviewer", "text": rq,
                                  "move": "redirect", "probe_dimension": probe.dimension})
            sess["idx"] = idx
            self._persist()
            return {"ok": True, "done": False, "question": rq, "dimension": probe.dimension,
                    "move": "redirect", "turn": pi, "total": len(probes), "answered": self._answered(sess)}

        # 空泛作答(在题但缺量化/细节)→ 就同一维度做一次澄清追问(有预算),停在当前题
        if not hard_stop and move == "clarify" and sess.get("clarifies", 0) < self._MAX_CLARIFY:
            sess["clarifies"] = sess.get("clarifies", 0) + 1
            idx += 1
            cq = itv.ask(probe, "clarify", prev_answer=text)
            sess["turns"].append({"index": idx, "speaker": "interviewer", "text": cq,
                                  "move": "clarify", "probe_dimension": probe.dimension})
            sess["idx"] = idx
            self._persist()
            return {"ok": True, "done": False, "question": cq, "dimension": probe.dimension,
                    "move": "clarify", "turn": pi, "total": len(probes), "answered": self._answered(sess)}

        # 推进到下一题;收尾/题目用尽/达轮次硬上限 → 结束评分
        if hard_stop or move == "wrap_up" or pi + 1 >= len(probes):
            res = self._finalize_interview(app_id)
            # 协作演练是最后一道考题:结束时让 Allen 交还给面试官并"退出聊天"
            if res.get("done") and self._is_collab_dim(probe.dimension):
                res["colleague_leave"] = True
                res["colleague_name"] = _itv_mod._COLLEAGUE_NAME
                res["handback"] = "这轮配合得挺顺,线上就先按咱们说的止血。我先撤了,面试交还给面试官~"
            return res
        sess["pi"] = pi + 1
        sess["redirects"] = 0            # 进入新题重置离题预算
        sess["clarifies"] = 0            # 进入新题重置澄清预算
        sess["collab_round"] = 0         # 进入新题重置协作演练轮数
        nxt = probes[sess["pi"]]
        idx += 1
        collab_extra: Dict[str, Any] = {}
        # 协作/沟通维度作为最后一题:面试官只说过渡语引入 AI 同事,不再把上一维度的考察问题夹带进来(避免杂糅)
        if self._is_collab_dim(nxt.dimension):
            intro = itv.colleague_intro(nxt, prev_answer=text)
            sess["turns"].append({"index": idx, "speaker": "interviewer", "text": intro,
                                  "move": "advance", "probe_dimension": nxt.dimension})
            idx += 1
            opening = itv.colleague_turn(nxt, round_idx=1)
            sess["turns"].append({"index": idx, "speaker": "ai_colleague", "text": opening,
                                  "probe_dimension": nxt.dimension})
            sess["idx"] = idx
            sess["collab_round"] = 1
            q = intro
            collab_extra = {"colleague_join": True, "colleague_name": _itv_mod._COLLEAGUE_NAME,
                            "colleague": {"name": _itv_mod._COLLEAGUE_NAME, "text": opening}}
        else:
            q = itv.ask(nxt, "advance", prev_answer=text)
            sess["turns"].append({"index": idx, "speaker": "interviewer", "text": q,
                                  "move": "advance", "probe_dimension": nxt.dimension})
            sess["idx"] = idx
        self._persist()
        return {"ok": True, "done": False, "question": q, "dimension": nxt.dimension,
                "move": "advance", "turn": sess["pi"], "total": len(probes),
                "answered": self._answered(sess), **collab_extra}

    @staticmethod
    def _answered(sess: Dict[str, Any]) -> int:
        return len([t for t in sess["turns"] if t["speaker"] == "candidate"])

    _CLOSING_MSG = ("您已完成本次 AI 面试的全部环节,感谢您抽出时间参与!"
                    "我们会在 3 个工作日内通过邮件通知您本次评估结果,请留意查收。")

    def _finalize_interview(self, app_id: str) -> Dict[str, Any]:
        """面试收尾:**立即**给候选人返回收尾语,完整评分/核验/沙盒链路丢后台线程跑,
        避免候选人在最后一轮干等 1~2 分钟(评估含真跑沙盒,耗时较长)。"""
        from ..schemas import DialogueTurn, InterviewTranscript
        # 不立即 pop:评估异常时保住候选人的真实转写(候选人已答完,绝不能让其重答)。
        sess = self._interviews.get(app_id)
        app = self.apps.get(app_id)
        if not sess or not app:
            return {"ok": False, "error": "会话已结束"}
        _done_msg = {"ok": True, "done": True, "closing": self._CLOSING_MSG, "message": self._CLOSING_MSG}
        if sess.get("finalizing"):     # 幂等:后台评估已在跑,重复请求直接返回收尾语
            return _done_msg
        req = self.reqs[app.req_id]
        cd = self._cand.get(app_id, {})
        role_title = sess["role"].get("title", "") if isinstance(sess["role"], dict) else ""
        transcript = InterviewTranscript(
            candidate_id=app.candidate_id, scenario=role_title,
            turns=[DialogueTurn(**t) for t in sess["turns"]])
        cand = CandidateInput(candidate_id=app.candidate_id, name=app.candidate_name,
                              resume_text=cd.get("resume_text", ""), group=cd.get("group", "NA"))
        sess["finalizing"] = True      # 标记收尾中:阻止再作答/重开,反馈接口稍后可取到报告
        threading.Thread(target=self._run_finalize, args=(app_id, req, cand, transcript),
                         daemon=True).start()
        return _done_msg

    def _run_finalize(self, app_id: str, req: JobRequisition,
                      cand: "CandidateInput", transcript) -> None:
        """后台线程:跑完整评估并流转到人工复试。沙盒选择/用量为进程级全局态,用锁串行化。"""
        app = self.apps.get(app_id)
        if not app:
            return
        with self._assess_lock:
            _snap = self._apply_req_sandbox(req)
            _usage0 = self._usage_snapshot()
            try:
                run = self.agent.assess(objective=req.objective, jd_text=req.jd_text, candidate=cand,
                                        cohort_csv=self.cohort_csv, interview_transcript=transcript,
                                        custom_dimensions=getattr(req, "custom_dimensions", None))
            except Exception as exc:  # noqa: BLE001 —— 评估失败:保留转写、转人工,对候选人仍显示完成
                self._interviews.pop(app_id, None)
                self._handle_assess_failure(app, req, exc, transcript)
                return
            finally:
                self._restore_sandbox(_snap)
            if run.report:
                run.report.llm_usage = self._usage_delta(_usage0)
        self._interviews.pop(app_id, None)
        app.report = run.report
        self._log(app, "agent", "advance", "AI 面试完成,数字分身沙盒完成", Stage.SANDBOX)
        # AI 评估完成 → 进入人工复试(人借助 AI 报告进一步面试后再决策)
        app.owner = req.created_by
        self._log(app, "agent", "advance",
                  f"AI 评估完成(推荐={run.report.recommendation} 总分{run.report.total_score})→ 待人工复试",
                  Stage.HUMAN_INTERVIEW)
        self.notify(self._owner_open_id(req.created_by),
                    f"[待人工复试] {app.candidate_name}「{req.title}」AI 面试完成,总分{run.report.total_score},"
                    f"请结合 AI 报告安排复试后决策。")
        self._persist()

    def delete_application(self, app_id: str) -> Dict[str, Any]:
        """彻底删除一条候选人申请:移除申请、简历、进行中面试会话等所有本地记录并落盘。"""
        app = self.apps.get(app_id)
        if not app:
            return {"ok": False, "error": "候选人不存在或已删除"}
        name = app.candidate_name
        with self._io_lock:
            self.apps.pop(app_id, None)
            self._cand.pop(app_id, None)
            self._interviews.pop(app_id, None)
        self._persist()
        return {"ok": True, "app_id": app_id, "candidate": name}

    def route_to(self, app_id: str, actor: str, to_owner: str, note: str = "") -> Application:
        app = self.apps[app_id]
        app.owner = to_owner
        self._log(app, actor, "route", note or f"转交给 {to_owner}")
        self.notify(self._owner_open_id(to_owner), f"[简历转交] {app.candidate_name} 已转交给你,请处理。")
        return app

    def override_score(self, app_id: str, actor: str, dimension: str,
                       new_score: float, rationale: str = "") -> Dict[str, Any]:
        """人工纠正维度分:覆写 → 重算总分/推荐 → 审计留痕 → 回流跨会话记忆(7.6 支持用户纠正)。"""
        from ..domains import get_competency
        from ..pipeline.scorer import resolve_weights
        app = self.apps.get(app_id)
        if not app or not app.report:
            return {"ok": False, "error": "无评估报告可纠正"}
        rep = app.report
        ds = next((d for d in rep.dimension_scores if d.dimension == dimension), None)
        if ds is None:
            return {"ok": False, "error": f"维度「{dimension}」不存在"}
        try:
            val = max(0.0, min(float(ds.max_score), float(new_score)))
        except (TypeError, ValueError):
            return {"ok": False, "error": "分数非法"}
        old = ds.score
        ds.score = round(val, 2)
        ds.confidence = 1.0                       # 人工判定 → 置信满
        # 重算总分:按胜任力权重(与打分同一 AHP/权重口径),仅计入有效维度
        req = self.reqs.get(app.req_id)
        domain = getattr(req, "competency_domain", None) or self.settings.domain
        try:
            comp = get_competency(domain)
            weights, _ = resolve_weights(comp)
            wmap = {d.name: w for d, w in zip(comp.dimensions, weights)}
        except Exception:  # noqa: BLE001
            wmap = {}
        # 仅基础通用维度(group=core)计入加权总分;岗位特定 Rubric(custom)单列展示、不入总分
        core_ds = [d for d in rep.dimension_scores if getattr(d, "group", "core") != "custom"]
        n = len(core_ds) or 1
        frac = used = 0.0
        for d in core_ds:
            w = wmap.get(d.dimension, 1.0 / n)
            if d.max_score and d.max_score > 0:
                frac += w * min(1.0, d.score / d.max_score)
                used += w
        rep.total_score = round((frac / used if used else 0.0) * 100.0, 2)
        # 重算推荐(带状判定;critical/需复核仍不自动 advance)
        threshold = rep.calibration.pass_threshold if rep.calibration else 70.0
        std = rep.calibration.std if (rep.calibration and rep.calibration.std == rep.calibration.std) else 10.0
        band = max(3.0, 0.3 * std)
        if rep.total_score >= threshold:
            rec = "advance"
        elif rep.total_score < threshold - band:
            rec = "reject"
        else:
            rec = "hold"
        if any(f.severity == "critical" for f in rep.findings) and rec == "advance":
            rec = "hold"
        rep.recommendation = rec
        rep.human_locked = True
        rep.overrides.append({"ts": self.now(), "actor": actor, "dimension": dimension,
                              "old": round(old, 2), "new": ds.score, "rationale": rationale[:300]})
        self._log(app, actor, "override",
                  f"人工纠正「{dimension}」{old}→{ds.score};总分→{rep.total_score},推荐→{rec}。{rationale[:80]}")
        # 回流跨会话记忆:纠正信号可用于识别系统性偏严/偏松
        try:
            self.agent.memory.record_correction(rep.role, app.candidate_id, dimension, old, ds.score, actor)
        except Exception:  # noqa: BLE001
            pass
        self._persist()
        return {"ok": True, "total_score": rep.total_score, "recommendation": rec,
                "dimension": dimension, "new_score": ds.score}

    # --- 报告追问 Q&A(7.6 支持追问:基于已存转写+报告,带轮次引用)-------- #
    def ask_report(self, app_id: str, question: str) -> Dict[str, Any]:
        """就已生成的评估报告追问(如"为什么沟通协作分低?"),答案基于报告与转写并标注轮次引用。"""
        app = self.apps.get(app_id)
        if not app or not app.report:
            return {"ok": False, "error": "尚无评估报告,无法追问"}
        q = (question or "").strip()
        if not q:
            return {"ok": False, "error": "问题不能为空"}
        if len(q) > 500:
            return {"ok": False, "error": "问题过长(上限 500 字)"}
        rep = app.report
        # 非 mock 且配置了真实模型 → LLM 依据报告+转写作答;否则确定性启发式作答(仍可用,离线)
        if (not self.settings.is_mock) and self.settings.has_llm_key:
            from ..llm import build_messages
            dims = "\n".join(
                (f"- {d.dimension}: {d.score}/{d.max_score}"
                 + (f" 证据[轮次{d.evidence[0].turn_index}]「{d.evidence[0].quote[:60]}」" if d.evidence else ""))
                for d in rep.dimension_scores)
            finds = "\n".join(f"- [{f.severity}] {f.message}" for f in rep.findings) or "无"
            from ..privacy import mask_pii
            turns = "\n".join(
                f"[轮次{t.get('index')}|{t.get('speaker')}] "
                f"{mask_pii(str(t.get('text', ''))[:200], self.settings.pii_masking)[0]}"
                for t in (rep.transcript or []))
            sys = ("你是招聘评估助理。仅依据给定的评估报告与面试转写回答 HR 的追问,不得编造;"
                   "凡引用候选人原话须标注[轮次N]。回答简洁客观(3~6 句)。")
            usr = (f"问题:{q}\n\n【总分】{rep.total_score}/100 推荐={rep.recommendation} "
                   f"置信={rep.confidence}\n【各维度】\n{dims}\n【核验发现】\n{finds}\n"
                   f"【面试转写】\n{turns[:4000]}")
            try:
                # 成本分层(7.5):追问答疑属轻任务 → 走便宜的 policy 端点(judge 留给打分/核验)
                ans = self.agent.llm.complete(build_messages(sys, usr), endpoint=self.settings.policy,
                                              task="report_qa", max_tokens=1500, temperature=0.3, force=True)
                ans = (ans or "").strip()
                if ans:
                    return {"ok": True, "answer": ans, "mode": "llm"}
            except Exception:  # noqa: BLE001 —— 回退启发式
                pass
        return {"ok": True, "answer": self._ask_report_heuristic(rep, q), "mode": "heuristic"}

    @staticmethod
    def _ask_report_heuristic(rep, q: str) -> str:
        """确定性追问回答:命中维度名 → 给该维度分+证据轮次;否则给强弱项+风险摘要。"""
        hit = next((d for d in rep.dimension_scores if d.dimension and d.dimension in q), None)
        if hit:
            base = f"「{hit.dimension}」得分 {hit.score}/{hit.max_score}(置信 {hit.confidence})。"
            if hit.evidence:
                ev = hit.evidence[0]
                base += f"主要依据见[轮次{ev.turn_index}]「{ev.quote[:80]}」——{ev.rationale}"
            else:
                base += "该维度缺少可接地的转写证据,建议人工复核或追加面试。"
            return base
        ds = sorted(rep.dimension_scores, key=lambda d: d.score / (d.max_score or 1))
        weak = "、".join(d.dimension for d in ds[:2]) if ds else "—"
        strong = "、".join(d.dimension for d in ds[-2:][::-1]) if ds else "—"
        crit = [f.message for f in rep.findings if f.severity in ("critical", "warning")][:2]
        return (f"综合总分 {rep.total_score}/100,推荐「{rep.recommendation}」。相对突出:{strong};"
                f"相对薄弱:{weak}。" + (f"需关注:{' / '.join(crit)}" if crit else "未见重大风险。"))

    def comment(self, app_id: str, actor: str, text: str) -> Application:
        app = self.apps[app_id]
        app.comments.append({"author": actor, "text": text})
        self._log(app, actor, "comment", text[:40])
        return app

    def propose_decision(self, app_id: str, actor: str, decision: str, note: str = "") -> Application:
        """两段会签第一段:HR 提议 offer/reject → 路由用人部门复签(不结案)。"""
        app = self.apps[app_id]
        app.pending_decision = decision
        app.pending_by = actor
        app.owner = self.reqs[app.req_id].created_by if app.req_id in self.reqs else app.owner
        self._log(app, actor, "cosign_request", f"HR 提议「{decision}」,待用人部门会签。{note}")
        self.notify(self._owner_open_id(app.owner),
                    f"[待会签] {app.candidate_name}:HR 提议 {decision},请复核并会签。")
        return app

    def hold(self, app_id: str, actor: str, note: str = "") -> Application:
        """暂缓:保留在决策阶段、不结案;取消任何待会签提议(回到决策开放态)。"""
        app = self.apps[app_id]
        if app.pending_decision:                       # 暂缓 = 撤销 HR 提议
            app.pending_decision = None
            app.pending_by = ""
        self._log(app, actor, "hold", note or "暂缓/再观察(保留在决策阶段)")
        return app

    def decide(self, app_id: str, actor: str, decision: str, note: str = "") -> Application:
        """最终会签/终签:offer 或 reject → 结案;清空待会签状态。"""
        app = self.apps[app_id]
        to = Stage.OFFER if decision == "offer" else Stage.REJECTED
        app.status = "done"
        app.pending_decision = None
        app.pending_by = ""
        self._log(app, actor, "approve" if decision == "offer" else "reject", note, to)
        return app

    # --- 视图(按角色) -------------------------------------------------- #
    def inbox(self, user_id: str, role: str = "") -> List[Application]:
        """待办:分配给我的(owner)。HR/管理员额外看到所有待决策(decision 阶段、未结案)的候选人。"""
        out = [a for a in self.apps.values() if a.owner == user_id and a.status != "done"]
        seen = {a.app_id for a in out}
        # 角色兜底待办:HR/管理员看所有待复试+待决策;面试官/用人部门看待人工复试(可参与复试),
        # 用人部门的待会签(决策)则通过 owner 路由(HR 提议后 owner→部门)体现,不在此兜底以维持"仅看相关"。
        extra_stages = ((Stage.HUMAN_INTERVIEW, Stage.DECISION) if role in ("hr", "admin")
                        else (Stage.HUMAN_INTERVIEW,) if role in ("interviewer", "department") else ())
        if extra_stages:
            for a in self.apps.values():
                if a.status != "done" and a.stage in extra_stages and a.app_id not in seen:
                    out.append(a)
        return out

    def human_interview_aid(self, app_id: str) -> Dict[str, Any]:
        """人工复试辅助:基于 AI 评估报告,给招聘方生成"重点核实清单 + 建议追问",
        让人不被替代——而是被 AI 放大:带着结构化线索做更有针对性的复试。"""
        app = self.apps.get(app_id)
        rep = app.report if app else None
        if not rep:
            return {"summary": "", "suggestions": [], "focus": []}
        dims = list(getattr(rep, "dimension_scores", []) or [])

        def _ratio(d: Any) -> float:
            mx = float(getattr(d, "max_score", 0) or 0) or 1.0
            return float(getattr(d, "score", 0) or 0) / mx
        dims_sorted = sorted(dims, key=_ratio)
        weak = dims_sorted[:2]
        strong = dims_sorted[-1] if dims_sorted else None
        suggestions: List[str] = []
        focus: List[str] = []
        # 1) 最弱 1-2 维:定向追问,要可核验细节
        for d in weak:
            name = getattr(d, "dimension", "")
            focus.append(name)
            suggestions.append(
                f"围绕「{name}」再要一个亲历案例:请候选人讲清具体动作、量化结果与可核验细节"
                f"(AI 评分 {getattr(d, 'score', '')}/{getattr(d, 'max_score', '')},置信 {getattr(d, 'confidence', '')})。")
        # 2) 最强维:验真,避免"面试装点"——请其现场深挖到边界
        if strong is not None and _ratio(strong) >= 0.8:
            sname = getattr(strong, "dimension", "")
            suggestions.append(
                f"就其最强项「{sname}」当面深挖到能力边界:追问最难的一次、失败/踩坑经历与取舍,"
                f"验证高分是真实力而非表达优势。")
        # 3) AI 标记的风险点:逐条核实
        for f in (getattr(rep, "findings", []) or []):
            if getattr(f, "severity", "") in ("critical", "warning"):
                suggestions.append(f"核实 AI 标记的风险点:{getattr(f, 'message', '')}")
        # 4) 面试↔沙盒一致性差距
        sb = getattr(rep, "sandbox", None)
        if sb is not None:
            cons = getattr(sb, "consistency_with_interview", {}) or {}
            if cons.get("flag"):
                suggestions.append(
                    f"面试自评与沙盒实际表现差距较大(gap={cons.get('gap')}):当面复核其真实动手能力与边界。")
        # 5) 低置信维度:补证据
        low_conf = [d for d in dims if float(getattr(d, "confidence", 1) or 1) < 0.7]
        if low_conf:
            names = "、".join(getattr(d, "dimension", "") for d in low_conf[:2])
            suggestions.append(f"「{names}」证据不足、置信偏低:复试补充追问以形成明确判断。")
        # 6) 兜底软性维度,确保始终给到有价值的复试抓手(≥3 条)
        soft = [
            "动机与稳定性:确认求职动机、对本岗位的真实兴趣与近 1-2 年职业规划。",
            "文化与协作:给一个跨团队冲突/分歧场景,观察其沟通方式与团队适配。",
            "到岗与预期:核对到岗时间、薪资预期与工作方式(远程/出差/加班)是否匹配。",
        ]
        i = 0
        while len(suggestions) < 3 and i < len(soft):
            suggestions.append(soft[i]); i += 1
        # 去重并截断到 5 条
        seen = set(); uniq = []
        for s in suggestions:
            if s not in seen:
                seen.add(s); uniq.append(s)
        summary = (f"AI 评估:加权总分 {rep.total_score}/100,推荐「{rep.recommendation}」,"
                   f"置信 {rep.confidence}。{'建议重点复核。' if rep.needs_human_review else '各项较一致,复试可做确认性核实。'}")
        return {"summary": summary, "suggestions": uniq[:5], "focus": focus}

    def record_human_interview(self, app_id: str, actor: str, notes: str = "",
                               rating: Optional[float] = None) -> Application:
        """记录人工复试意见(可含 1-5 复试评分),并把候选人流转到「决策」阶段等待终签。"""
        app = self.apps[app_id]
        rec = {"by": actor, "ts": self.now(),
               "rating": rating, "notes": (notes or "").strip()}
        app.human_interview = rec
        bits = []
        if rating is not None:
            bits.append(f"复试评分 {rating}/5")
        if notes:
            bits.append(notes.strip()[:200])
        note = "人工复试:" + ("；".join(bits) if bits else "已完成复试")
        self._log(app, actor, "advance", note, Stage.DECISION)
        return app

    def stage_age(self, app: Application) -> str:
        """候选人在当前阶段的停留时长(取最后一次流转事件到现在),人类可读:刚刚/N 小时/N 天。"""
        ts = app.history[-1].ts if app.history else None
        if not ts:
            return ""
        from datetime import datetime
        try:
            secs = (datetime.now() - datetime.fromisoformat(ts)).total_seconds()
        except (ValueError, TypeError):
            return ""
        if secs < 3600:
            return "刚刚"
        if secs < 86400:
            return f"{int(secs // 3600)} 小时"
        return f"{int(secs // 86400)} 天"

    def board(self, req_id: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
        """简历流转看板:按 stage 分列。"""
        cols: Dict[str, List[Dict[str, Any]]] = {s.value: [] for s in Stage}
        for a in self.apps.values():
            if req_id and a.req_id != req_id:
                continue
            r = self.reqs.get(a.req_id)
            rep = a.report
            sb = getattr(rep, "sandbox", None) if rep else None
            cons = (getattr(sb, "consistency_with_interview", {}) or {}) if sb else {}
            rej_from = None
            if a.stage.value == "rejected":
                ev = next((e for e in reversed(a.history) if e.to_stage == "rejected"), None)
                rej_from = ev.from_stage if ev else None
            cols[a.stage.value].append({
                "app_id": a.app_id, "candidate": a.candidate_name, "owner": a.owner,
                "req_id": a.req_id, "req_title": r.title if r else a.req_id,
                "total": rep.total_score if rep else None,
                "recommendation": rep.recommendation if rep else None,
                "needs_review": rep.needs_human_review if rep else False,
                "similarity": a.match.similarity if a.match else None,
                # 沙盒实操分 + 面试↔沙盒背离(项目亮点:客观实操 vs 面试印象的交叉校验)
                "sandbox_overall": getattr(sb, "overall", None) if sb else None,
                "sandbox_method": getattr(sb, "method", None) if sb else None,
                "sandbox_gap": cons.get("gap"),
                "sandbox_flag": bool(cons.get("flag")),
                "sandbox_has_run": bool(getattr(sb, "run", None)) if sb else False,  # 是否有真沙盒运行流程(写码/执行/判分),用于看板引导
                "has_hi": bool(getattr(a, "human_interview", None)),  # 是否有人工复试记录(不通过原因:人工评价按钮是否可点)
                "has_report": bool(rep),                          # 是否已跑过 AI 评估(不通过原因:AI 评价来源)
                "rejected_from": rej_from,                        # 不通过发生在哪个阶段(初筛/AI评估/人工复试/决策)
                "waiting": self.stage_age(a),                     # 当前阶段停留时长(看板/待办展示)
                "interview": self.interview_progress(a.app_id),   # 进行中面试进度 N/M(否则 None)
            })
        return cols

    # --- 跨部门精准内推(0619 亮点:本岗未过→看其他部门匹配度) ----------- #
    def cross_dept_fit(self, app_id: str) -> List[Dict[str, Any]]:
        """用候选人技能画像,对其他岗位算适配度排名(供"转投其他部门"决策)。"""
        from ..pipeline import profiling
        from ..sandbox.sandbox import role_fit
        app = self.apps.get(app_id)
        if not app:
            return []
        cd = self._cand.get(app_id, {})
        profile = profiling.parse_resume(cd.get("resume_text", ""), app.candidate_id,
                                         app.candidate_name, self.settings, self.agent.llm)
        twin = {"skills": profile.skills}
        out: List[Dict[str, Any]] = []
        for rid, req in self.reqs.items():
            if rid == app.req_id:
                continue
            role = profiling.parse_jd(req.jd_text, "role_" + rid, self.settings)
            out.append({"req_id": rid, "title": req.title, "department": req.department,
                        "fit": round(role_fit(role.model_dump(), twin), 3)})
        out.sort(key=lambda x: -x["fit"])
        return out

    def refer_to(self, app_id: str, to_req: str, actor: str = "hr") -> Dict[str, Any]:
        """把候选人转投到另一个岗位(用同一份简历新建一条申请并初筛)。"""
        app = self.apps.get(app_id)
        if not app or to_req not in self.reqs:
            return {"ok": False, "error": "申请或目标岗位不存在"}
        if to_req == app.req_id:
            return {"ok": False, "error": "不能转投到当前岗位"}
        cd = self._cand.get(app_id, {})
        new_id = f"{app.candidate_id}@{to_req}"
        if new_id in self.apps:
            return {"ok": False, "error": "该候选人已投递此岗位", "app_id": new_id}
        self.submit_application(new_id, to_req, app.candidate_id, app.candidate_name,
                               cd.get("resume_text", ""), group=cd.get("group", "NA"))
        self._log(app, actor, "refer", f"跨部门内推 → {self.reqs[to_req].title}")
        self.screen(new_id, actor=actor)
        return {"ok": True, "app_id": new_id, "stage": self.apps[new_id].stage.value,
                "to_title": self.reqs[to_req].title}

    def _owner_open_id(self, user_id: str) -> str:
        """通知目标标识(供 notify 回调使用);当前直接用 user_id。"""
        return user_id
