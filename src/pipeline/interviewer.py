"""阶段3b:交互式诱导面试 —— 面试官提问 + 候选人作答 + AI同事协作场景。

KDD 7.3:多轮对话,每轮经自适应控制器决策下一步(见 adaptive)。面试官不代答、不泄题。
- mock:确定性候选人模拟器(persona 驱动)/ 脚本化台词(用于可复现的对抗案例)。
- deepseek:LLM 扮演面试官与候选人。
- 伪多模态:对候选人每轮做语音表层特征分析(voice)。
"""

from __future__ import annotations

import hashlib
import re
from typing import List, Optional

from ..config import Settings
from ..llm import LLMClient, build_messages
from ..schemas import (CandidateProfile, CompetencyModel, DialogueTurn,
                       InterviewPlan, InterviewTranscript, Probe, RoleSpec, TraceEvent)
from . import adaptive, voice

# 候选人模拟用的"言之有物"标志(persona=strong 时密集出现)
_RICH = ["当时", "我负责", "我设计", "结果", "因此", "权衡", "根因", "复盘", "自动化",
         "校验", "指标", "方案", "上线", "迭代", "对齐", "数据", "脚本", "优化"]

# ---- 模板多样化池(mock/无 LLM 时用;按维度+轮次确定性轮换,避免逐轮雷同)---- #
_ACK_ZH = ["明白了,你刚提到「{seg}」,挺具体的。", "嗯,顺着你说的「{seg}」再往下聊——",
           "谢谢分享,这个例子听起来挺实在。", "了解了,那我们换个话题——",
           "收到,我接着问一个——", "好,那再往深里聊聊——"]
_ADV_ZH = ["{hook}能讲一个你亲历的具体例子吗——当时的背景、你具体怎么做的、最后结果如何?",
           "想请你就 {dim} 举一件自己真正做过的事:问题是什么、你怎么推进、最后效果如何?",
           "聊点具体的——挑一件最能体现你 {dim} 的事,说说你当时的判断和取舍。",
           "{hook}我想听个具体的故事:{dim} 上哪件事让你印象最深?你当时是怎么处理的?",
           "说说你在 {dim} 上亲手推进过的一件事吧——你的思路、遇到的坎、最后怎么落地的?",
           "能不能举个例子:{dim} 方面,你自己最有成就感或最有感触的一件事是什么?"]
_SCA_ZH = ["我们缩小一点范围。就「{dim}」,一个小切口:你最近一次相关的具体操作是什么?",
           "换个更具体的问法——「{dim}」上,能举一个哪怕很小的亲身例子吗?",
           "没关系,先从一个细节说起:关于「{dim}」,你实际动手做过的一步是什么?"]
_RED_ZH = ["这个话题也有意思,不过我更想听你在「{dim}」上的亲身经历,能就 {hook} 讲讲吗?",
           "我们先把话题拉回「{dim}」——能说一段你自己真正参与过的事吗?",
           "聚焦一下「{dim}」:请分享一个你亲历的具体情境,你当时怎么做的?"]
_CLA_ZH = ["你说的方向我理解了,不过想更具体些:在「{dim}」上,能给一个可量化的细节吗——比如具体做法、数据或结果?",
           "能不能就「{dim}」举一个更具体的例子?最好带上你当时的关键判断和一个可衡量的结果。",
           "这块我想再挖深一点:「{dim}」上你具体做了哪一步、为什么这么做、最后拿到什么结果?"]

_ACK_EN = ["Got it — you mentioned «{seg}», that's concrete. ", "Building on your point about «{seg}» — ",
           "Thanks, that's a solid example. ", "Understood. Let's move to another topic — ",
           "Great, next one — ", "Okay, let's go a bit deeper — "]
_ADV_EN = ["{hook} Could you walk me through one real experience — the context, what you did, and the outcome?",
           "Tell me about something you actually did around {dim}: what the problem was, how you tackled it, and the result.",
           "Let's get specific — pick the one thing that best shows your {dim}, and talk through your judgment and trade-offs.",
           "{hook} I'd like a concrete story: on {dim}, which piece of work stands out most, and how did you handle it?",
           "Tell me about something you personally drove around {dim} — your approach, the obstacles, and how you landed it."]
_SCA_EN = ["Let's narrow it down. On «{dim}», one small angle: what was your most recent concrete action?",
           "Let me rephrase more concretely — on «{dim}», can you give one small personal example?",
           "That's fine — start from a detail: on «{dim}», what's one step you personally handled?"]
_RED_EN = ["That's interesting too, but I'd rather hear your own experience on «{dim}». Could you tell me about {hook}?",
           "Let's steer back to «{dim}» — can you describe something you personally took part in?",
           "Let's focus on «{dim}»: share one concrete situation you lived through and what you did."]
_CLA_EN = ["I follow your direction, but could you be more concrete on «{dim}» — a specific action, a number, or a measurable outcome?",
           "Can you give a more specific example on «{dim}», ideally with your key decision and one measurable result?",
           "Let me dig deeper: on «{dim}», what exact step did you take, why, and what result did you get?"]


# ---- AI 同事(协作演练)---- #
_COLLEAGUE_NAME = "Allen"
_COL_ZH = {
    1: ("你好,我是和你搭档的 " + _COLLEAGUE_NAME + "。我们刚上线的数据接口突然大面积报错——"
        "我这边按下划线命名传字段、你们服务按驼峰解析,现在好几个看板都挂了。"
        "你先说说,这会咱俩怎么最快先把线上止血?"),
    2: ("明白。不过我这边改命名要牵动三个上游任务,今天想全测完肯定来不及;"
        "你说的方案里,哪一步能让看板十分钟内先恢复、又不至于埋更大的坑?"),
    3: ("行,那止血之后呢?我担心咱俩各改各的、下次还会撞车——"
        "你觉得该定个什么约定或加什么校验,从根上避免?也说说希望我这边怎么配合。"),
}
_COL_EN = {
    1: ("Hi, I'm " + _COLLEAGUE_NAME + ", working with you on this. Our data interface just started "
        "throwing errors across several dashboards — I send fields in snake_case but your service parses "
        "camelCase, and prod is down. How do you want us to stop the bleeding first, together?"),
    2: ("Got it. But renaming on my side touches three upstream jobs and I can't fully test today — "
        "in your plan, which single step recovers the dashboards within ~10 minutes without creating a bigger mess?"),
    3: ("Okay, and after we stop the bleeding? I'm worried we'll collide again if we each patch our own side — "
        "what convention or validation should we add to prevent it, and what do you need from me?"),
}


def _pick(pool: List[str], *keys: object) -> str:
    """按 keys 的哈希在池中确定性取一条(同上下文稳定、跨轮次/维度变化)。"""
    h = int(hashlib.md5("|".join(str(k) for k in keys).encode("utf-8")).hexdigest(), 16)
    return pool[h % len(pool)]


def clean_role_title(title: str) -> str:
    """清洗岗位名用于展示:去 markdown/结尾括注(JD等)、多别名取第一个。"""
    t = (title or "").strip().lstrip("#＃ ").strip()
    t = re.sub(r"[（(]\s*(jd|job\s*description|职位描述|岗位描述)\s*[)）]\s*$", "", t, flags=re.I).strip()
    t = re.split(r"\s*[/｜|、]\s*", t)[0].strip()
    return t[:40] or "岗位"


class Interviewer:
    def __init__(self, settings: Settings, role: RoleSpec, llm: Optional[LLMClient] = None,
                 lang: str = "zh", use_llm: Optional[bool] = None):
        self.settings = settings
        self.role = role
        self.llm = llm
        self.lang = lang if lang in ("zh", "en") else "zh"
        # 是否用真实 LLM 生成提问。None=自动(非 mock 才用);实时候选人面试可显式传 True。
        self.use_llm = (not settings.is_mock) if use_llm is None else bool(use_llm)

    def _llm_enabled(self) -> bool:
        return bool(self.use_llm and self.llm is not None and self.settings.has_llm_key)

    def _role_name(self) -> str:
        return clean_role_title(self.role.title)

    def ask(self, probe: Probe, move: str, prev_answer: str = "") -> str:
        # 优先真实 LLM 生成(自然、逐轮不雷同);失败/未启用则回退多样化模板。
        if self._llm_enabled():
            out = self._ask_llm(probe, move, prev_answer)
            if out:
                return out
        return self._ask_en(probe, move, prev_answer) if self.lang == "en" \
            else self._ask_zh(probe, move, prev_answer)

    def opening(self, name: str = "") -> str:
        """面试开场白:先寒暄、说明节奏,再自然引出第一题(避免上来就抛硬核问题)。"""
        if self.lang == "en":
            hi = f"Hi {name}! " if name else "Hi! "
            return (f"{hi}I'm your AI interviewer today. We'll spend about 10–15 minutes going through a few "
                    "questions about your real experience — no need to be nervous, just answer naturally with "
                    "concrete examples. Let's start with the first one.")
        hi = f"{name},你好!" if name else "你好!"
        return (f"{hi}我是本次的 AI 面试官,很高兴和你聊聊。接下来大约 10~15 分钟,我会围绕你的经历问几个问题,"
                "不用紧张,结合真实做过的事展开就好。那我们从第一个问题开始——")

    def _ask_zh(self, probe: Probe, move: str, prev_answer: str) -> str:
        seg = self._seg(prev_answer)
        dim, hook = probe.dimension, (probe.scenario_hook or "")
        if move == "scaffold":
            base = _pick(_SCA_ZH, dim, move).format(dim=dim)
        elif move == "redirect":
            base = _pick(_RED_ZH, dim, move).format(dim=dim, hook=hook.rstrip("。"))
        elif move == "clarify":
            base = _pick(_CLA_ZH, dim, prev_answer[:8]).format(dim=dim)
        elif probe.kind == "learn_apply" and probe.concept:
            base = (f"先给你一个概念——{probe.concept} 现在请结合你自己做过的工作,"
                    f"说说你会怎么把这个概念应用进去、能解决什么问题。")
        elif probe.kind == "complex_scenario":
            also = "、".join(probe.also_covers)
            base = (f"{hook}请完整说一下你的处置思路:怎么定位、怎么权衡、怎么落地,"
                    f"以及如何保证质量。(这道题同时考察「{dim}」与「{also}」)")
        else:
            base = _pick(_ADV_ZH, dim, prev_answer[:8]).format(dim=dim, hook=hook)
        ack = ""
        if seg and move not in ("scaffold", "redirect", "clarify"):
            ack = _pick(_ACK_ZH, seg, dim).replace("{seg}", seg)
        return (ack + base) if ack else base

    def _ask_en(self, probe: Probe, move: str, prev_answer: str) -> str:
        """English interview questions (for English-language JDs; avoids cross-language mismatch)."""
        seg = self._seg(prev_answer, en=True)
        dim, hook = probe.dimension, (probe.scenario_hook or "")
        if move == "scaffold":
            base = _pick(_SCA_EN, dim, move).format(dim=dim)
        elif move == "redirect":
            base = _pick(_RED_EN, dim, move).format(dim=dim, hook=hook.rstrip("."))
        elif move == "clarify":
            base = _pick(_CLA_EN, dim, prev_answer[:8]).format(dim=dim)
        elif probe.kind == "learn_apply" and probe.concept:
            base = (f"Here's a concept — {probe.concept} Now, drawing on your own work, "
                    f"how would you apply it and what problem would it solve?")
        elif probe.kind == "complex_scenario":
            also = ", ".join(probe.also_covers)
            base = (f"{hook} Walk me through your full approach: how you'd diagnose, "
                    f"weigh trade-offs, execute, and ensure quality. (This probes «{dim}» and «{also}».)")
        else:
            base = _pick(_ADV_EN, dim, prev_answer[:8]).format(dim=dim, hook=hook)
        ack = ""
        if seg and move not in ("scaffold", "redirect", "clarify"):
            ack = _pick(_ACK_EN, seg, dim).replace("{seg}", seg)
        return (ack + base) if ack else base

    def _ask_llm(self, probe: Probe, move: str, prev_answer: str) -> str:
        """用真实 LLM 生成一句自然、口语化、逐轮不雷同的提问(实时面试)。失败返回空串→回退模板。"""
        role = self._role_name()
        also = "、".join(getattr(probe, "also_covers", []) or [])
        move_hint = {
            "scaffold": "候选人上一答略显笼统,请给一个更小、更具体的切入点,鼓励其讲一个亲历的小例子(不要显得质疑)。",
            "redirect": "候选人有点跑题,请温和地把话题拉回目标维度,让其讲一段亲身经历(不要生硬)。",
            "clarify": "候选人答得在题但偏空泛(缺少量化或具体细节),请就同一维度追问一个更具体的点——请其补充关键判断、具体做法或可衡量的结果。",
        }.get(move, "自然地推进到下一维度。")
        concept = f"可先用一句话点出概念「{probe.concept}」再让其结合自身工作应用。" if (probe.kind == "learn_apply" and probe.concept) else ""
        multi = f"这题可同时覆盖「{probe.dimension}」与「{also}」。" if (probe.kind == "complex_scenario" and also) else ""
        if self.lang == "en":
            sys = ("You are a warm, professional interviewer. Ask ONE question only; never give or hint at answers. "
                   "Sound like a real person: if the candidate just spoke, briefly and specifically acknowledge it, then probe. "
                   "Vary your wording every turn — do NOT reuse the same sentence template. Keep it to 1-2 sentences, conversational.")
            ctx = f"The candidate just said: «{prev_answer[:200]}». " if prev_answer else ""
            usr = (f"Role: {role}. Dimension to elicit: {probe.dimension}. Intent: {probe.intent}. "
                   f"{ctx}Guidance: {move_hint} {concept} {multi} Ask now, in English.")
        else:
            sys = ("你是一位亲和、专业的面试官。每次只问一个问题,绝不给出或暗示答案。"
                   "要像真人:若候选人刚说过话,先具体而简短地承接他这句话,再自然追问。"
                   "每轮措辞都要不同,绝不套用同一句式模板。控制在 1~2 句、口语化。")
            ctx = f"候选人刚才回答:「{prev_answer[:200]}」。" if prev_answer else ""
            usr = (f"岗位:{role}。要考察的维度:{probe.dimension}。意图:{probe.intent}。"
                   f"{ctx}引导:{move_hint} {concept} {multi} 现在用中文提问。")
        try:
            # 推理模型:max_tokens 需含推理预算,过小会返回空 → 给足(超出部分不计费/不生成)
            out = self.llm.complete(build_messages(sys, usr), endpoint=self.settings.policy,
                                    task="interviewer", max_tokens=1200, temperature=0.75, force=True,
                                    retries=0, timeout=self.settings.interview_llm_timeout)
            return (out or "").strip()
        except Exception:  # noqa: BLE001
            return ""

    def _seg(self, prev_answer: str, en: bool = False) -> str:
        """从候选人上一答里取一个可复述的短片段(用于模板承接)。"""
        pa = (prev_answer or "").strip()
        if not pa:
            return ""
        if en:
            seg = pa.split(".")[0].split(",")[0][:40]
        else:
            seg = pa.lstrip("我在的了").strip()
            seg = seg.split("。")[0].split(",")[0].split(",")[0][:24]
        return seg if len(seg) >= 4 else ""

    def colleague_intro(self, probe: Probe, prev_answer: str = "") -> str:
        """面试官引入 AI 同事协作演练的过渡语(作为**最后一道题**的完整引导语)。

        这条是面试官在协作演练前**唯一**的发言:先自然承接候选人上一答(若有),再把协作演练交代清楚。
        绝不在同一句里再夹带别的维度考察问题(避免"上一题没问完就介绍同事"的杂糅)。
        """
        if self._llm_enabled():
            out = self._intro_llm(prev_answer)
            if out:
                return out
        if self.lang == "en":
            lead = "Thanks, that's helpful. " if prev_answer else ""
            return (f"{lead}For our last part, let's do a short collaboration exercise. I'll bring in our AI "
                    f"teammate {_COLLEAGUE_NAME} — you two will work through a real work situation together over a "
                    f"few messages. Just reply to {_COLLEAGUE_NAME} directly, like a normal work chat.")
        lead = "好的,谢谢你的分享。" if prev_answer else ""
        return (f"{lead}最后我们做一个简短的协作小演练:我请我们的 AI 同事 {_COLLEAGUE_NAME} 加入,"
                f"你们就一个真实的线上问题来回沟通几轮,像平时同事协作那样直接回复 {_COLLEAGUE_NAME} 就好。")

    def _intro_llm(self, prev_answer: str) -> str:
        """用 LLM 生成协作演练的过渡语:先简短承接上一答,再把"请 AI 同事加入协作"交代清楚。失败返回空。"""
        if self.lang == "en":
            sys = ("You are a warm, professional interviewer wrapping up the Q&A and moving to the FINAL part. "
                   "Output ONLY a natural 2-3 sentence transition: (1) briefly and specifically acknowledge the "
                   "candidate's last answer if any; (2) explain that as the last exercise you'll bring in an AI "
                   f"teammate named {_COLLEAGUE_NAME} for a short real-work collaboration over a few messages, and "
                   f"they should just reply to {_COLLEAGUE_NAME} directly. Do NOT ask any other interview question.")
            usr = (f"The candidate just said: «{prev_answer[:200]}». " if prev_answer else "") + "Write the transition in English."
        else:
            sys = ("你是一位亲和、专业的面试官,正在结束常规问答、进入**最后一个环节**。"
                   "只输出一段自然的过渡语(2~3 句):(1) 若候选人刚说过话,先具体而简短地承接一句;"
                   f"(2) 说明作为最后一个环节,你会请一位 AI 同事 {_COLLEAGUE_NAME} 加入,和候选人就一个真实的线上问题"
                   f"来回协作几轮,让候选人像平时同事协作一样直接回复 {_COLLEAGUE_NAME}。"
                   "绝对不要在这段话里再提出任何其它面试考察问题。")
            usr = (f"候选人刚才回答:「{prev_answer[:200]}」。" if prev_answer else "") + "现在用中文写这段过渡语。"
        try:
            out = self.llm.complete(build_messages(sys, usr), endpoint=self.settings.policy,
                                    task="interviewer", max_tokens=1200, temperature=0.7, force=True,
                                    retries=0, timeout=self.settings.interview_llm_timeout)
            return (out or "").strip()
        except Exception:  # noqa: BLE001
            return ""

    def colleague_turn(self, probe: Probe, prev_answer: str = "", round_idx: int = 1) -> str:
        """AI 同事(Allen)在协作演练中的发言。round_idx=1 为开场抛出冲突,>=2 为据候选人上一答的追进。"""
        if self._llm_enabled():
            out = self._colleague_llm(probe, prev_answer, round_idx)
            if out:
                return out
        pool = _COL_EN if self.lang == "en" else _COL_ZH
        key = round_idx if round_idx in pool else max(pool)
        return pool[key]

    def _colleague_llm(self, probe: Probe, prev_answer: str, round_idx: int) -> str:
        """用 LLM 让 AI 同事像真人协作者一样回应(据候选人上一句),失败返回空串→回退模板。"""
        stage_zh = {1: "抛出一个具体的跨职能协作冲突(接口字段命名不一致导致线上看板报错),请对方一起先止血。",
                    2: "承接对方刚才的方案,提出一个现实约束或反对意见(如改动影响大、时间紧),追问哪一步能十分钟内先恢复且不埋坑。",
                    3: "认可对方的止血思路后,把话题引向长效机制:该定什么约定/加什么校验从根上避免再撞车,并说清希望对方怎么配合。"}
        stage_en = {1: "Raise a concrete cross-functional conflict (field naming mismatch broke prod dashboards) and ask to stop the bleeding together.",
                    2: "React to what they just said; push back with a real constraint (big change, tight time) and ask which step recovers dashboards in ~10 min without new debt.",
                    3: "Acknowledge their fix, then steer to a durable mechanism: what convention/validation to add so it won't recur, and what you need from them."}
        hint = (stage_en if self.lang == "en" else stage_zh).get(round_idx, (stage_en if self.lang == "en" else stage_zh)[3])
        if self.lang == "en":
            sys = (f"You are {_COLLEAGUE_NAME}, a pragmatic engineering teammate collaborating with the candidate "
                   f"in a live incident. Speak in first person, 1-2 sentences, natural and specific, and end by "
                   f"prompting the candidate to respond. Do NOT act as an interviewer or evaluate them.")
            ctx = f"The candidate just said: «{prev_answer[:200]}». " if prev_answer else ""
            usr = f"{ctx}Your goal this turn: {hint} Reply in English as {_COLLEAGUE_NAME}."
        else:
            sys = (f"你是 {_COLLEAGUE_NAME},候选人的工程同事,正在和他一起处理一次线上故障。用第一人称、1~2 句、"
                   f"自然而具体地说话,结尾自然地把话抛回给候选人。不要扮演面试官、不要评价对方。")
            ctx = f"候选人刚才说:「{prev_answer[:200]}」。" if prev_answer else ""
            usr = f"{ctx}你这一轮的目标:{hint} 现在用中文以 {_COLLEAGUE_NAME} 的身份回应。"
        try:
            out = self.llm.complete(build_messages(sys, usr), endpoint=self.settings.policy,
                                    task="ai_colleague", max_tokens=1200, temperature=0.8, force=True,
                                    retries=0, timeout=self.settings.interview_llm_timeout)
            return (out or "").strip()
        except Exception:  # noqa: BLE001
            return ""


class CandidateSimulator:
    def __init__(self, settings: Settings, profile: CandidateProfile, persona: str = "normal",
                 scripted: Optional[List[str]] = None, llm: Optional[LLMClient] = None):
        self.settings = settings
        self.profile = profile
        self.persona = persona
        # None=非脚本模式;[]=脚本模式但已用尽(用 `is not None` 判定,避免空列表被当作 falsy 回退到模拟)
        self.scripted = list(scripted) if scripted else None
        self.llm = llm

    def reply(self, probe: Probe, move: str, context: str = "") -> str:
        if self.scripted is not None:        # 脚本模式:用尽即给哨兵,不静默退回模拟(保证可复现)
            return self.scripted.pop(0) if self.scripted else "(脚本台词已用尽)"
        if self.settings.is_mock or self.llm is None:
            return self._mock_reply(probe)
        try:
            persona_desc = {"strong": "经验丰富、表达具体、用数据说话",
                            "weak": "经验浅、回答简短笼统",
                            "fabricator": "夸大资历、措辞华丽但缺乏可核验细节",
                            }.get(self.persona, "正常水平、回答适中")
            ctx = f"\n同事刚说:{context}\n请据此回应如何协作解决。" if context else ""
            return self.llm.complete(build_messages(
                f"你扮演一位求职候选人({persona_desc})。第一人称作答,只讲自己的经历。",
                f"问题(维度{probe.dimension}):{probe.intent}{ctx}\n候选人技能:{', '.join(self.profile.skills[:6])}"),
                endpoint=self.settings.policy, task="candidate")
        except Exception:  # noqa: BLE001
            return self._mock_reply(probe)

    def _mock_reply(self, probe: Probe) -> str:
        sk = "、".join(self.profile.skills[:3]) or "相关工具"
        if self.persona == "weak":
            return f"这个我做得不多,平时主要用{sk}按要求完成任务,不太确定的会问同事。"
        if self.persona == "fabricator":
            return (f"在「{probe.dimension}」上我有多年大规模经验,主导过 PB 级平台,"
                    f"带过团队,把缺失率从 8% 降到 0.3%,精通各种分布式框架。")
        depth = "结果把关键指标显著改善,事后我做了复盘并沉淀成脚本。" if self.persona == "strong" else "最终按时交付。"
        if probe.kind == "learn_apply":
            return (f"我理解这个概念是说同一操作可安全重试、结果一致。结合我的工作,"
                    f"我会在数据管道里给每个任务设计去重键并把写入做成可重入的,这样失败重跑不会产生重复数据,"
                    f"还能配合校验脚本自动恢复。{depth}")
        if probe.kind == "complex_scenario":
            return (f"时间紧我会先做全量分布画像定位异常根因,临时用 {sk} 做兜底清洗保证当晚可上线,"
                    f"同时和上游约定新口径与回溯方案;我会权衡'直接清洗'与'回溯上游治理'的成本,先止血再根治。{depth}")
        return (f"当时我负责一个和「{probe.dimension}」相关的任务,我先定位根因,"
                f"用 {sk} 设计了方案并做了数据校验,权衡了两种做法后选了能根治的那个。{depth}")


def run_interview(plan: InterviewPlan, competency: CompetencyModel, role: RoleSpec,
                  profile: CandidateProfile, settings: Settings, *, persona: str = "normal",
                  scripted_replies: Optional[List[str]] = None, llm: Optional[LLMClient] = None,
                  trace: Optional[List[TraceEvent]] = None) -> InterviewTranscript:
    trace = trace if trace is not None else []
    interviewer = Interviewer(settings, role, llm)
    candidate = CandidateSimulator(settings, profile, persona, scripted_replies, llm)
    transcript = InterviewTranscript(candidate_id=profile.candidate_id, scenario=role.title)

    probes = plan.probes[: settings.interview_max_turns]
    covered: List[str] = []
    idx = 0
    scaffolds = 0
    clarifies = 0
    max_scaffolds = 2          # 全程脚手架追问预算(与"轮次/题量"解耦)
    max_clarifies = 2          # 全程澄清追问预算(空泛答→追问量化/细节)
    _COLLAB_ROUNDS = 3         # AI 同事协作演练的往复轮数(开场 + 2 次追进)
    _prev_ans = ""
    for probe in probes:
        move = "advance"
        is_collab = ("沟通" in probe.dimension or "协作" in probe.dimension)
        # 协作维度只说过渡语引入 AI 同事(不再夹带常规维度问题,避免杂糅);其它维度正常提问
        q = interviewer.colleague_intro(probe, prev_answer=_prev_ans) if is_collab \
            else interviewer.ask(probe, move, prev_answer=_prev_ans)
        # learn_apply 是"先讲概念再让应用"的题型,讲概念属于题目设计而非泄题 → 标 teach,核验跳过
        turn_move = "teach" if probe.kind == "learn_apply" else move
        transcript.turns.append(DialogueTurn(index=idx, speaker="interviewer", text=q,
                                             move=turn_move, probe_dimension=probe.dimension))
        idx += 1
        # 沟通/协作维度:AI 同事(Allen)多轮协作演练——引入 + 3 轮往复,每轮据候选人上一答追进
        if is_collab:
            prev = ""
            c_turn = None
            for r in range(1, _COLLAB_ROUNDS + 1):
                ct = interviewer.colleague_turn(probe, prev_answer=prev, round_idx=r)
                transcript.turns.append(DialogueTurn(index=idx, speaker="ai_colleague", text=ct,
                                                     probe_dimension=probe.dimension))
                idx += 1
                ans = candidate.reply(probe, move, context=ct)
                c_turn = DialogueTurn(index=idx, speaker="candidate", text=ans,
                                      probe_dimension=probe.dimension)
                c_turn.engagement = adaptive.detect_engagement(c_turn)
                if settings.enable_voice:
                    c_turn.voice = voice.analyze_voice(idx, ans)
                transcript.turns.append(c_turn)
                idx += 1
                prev = ans
            covered.append(probe.dimension)
            decision = adaptive.decide_next(c_turn, probe.dimension, probe.intent, covered, plan)
            trace.append(TraceEvent(stage="interview", kind="decision",
                                    summary=f"[{probe.dimension}] AI 同事协作演练 {_COLLAB_ROUNDS} 轮完成 → advance",
                                    detail={"move": "advance", "collab_rounds": _COLLAB_ROUNDS}))
            continue                     # 协作演练已多轮,直接进入下一题(不再走 scaffold/clarify)
        ans = candidate.reply(probe, move)
        c_turn = DialogueTurn(index=idx, speaker="candidate", text=ans,
                              probe_dimension=probe.dimension)
        c_turn.engagement = adaptive.detect_engagement(c_turn)
        if settings.enable_voice:
            c_turn.voice = voice.analyze_voice(idx, ans)
        transcript.turns.append(c_turn)
        idx += 1
        covered.append(probe.dimension)

        decision = adaptive.decide_next(c_turn, probe.dimension, probe.intent, covered, plan)
        trace.append(TraceEvent(stage="interview", kind="decision",
                                summary=f"[{probe.dimension}] 参与度={c_turn.engagement} → {decision['move']}",
                                detail=decision))
        # 低参与 → 追加脚手架(诱导更多自有推理,不代答);用独立预算,避免随轮次提前耗尽
        if settings.enable_adaptive and decision["move"] == "scaffold" and scaffolds < max_scaffolds:
            scaffolds += 1
            sq = interviewer.ask(probe, "scaffold")
            transcript.turns.append(DialogueTurn(index=idx, speaker="interviewer", text=sq,
                                                 move="scaffold", probe_dimension=probe.dimension))
            idx += 1
            ans2 = candidate.reply(probe, "scaffold")
            t2 = DialogueTurn(index=idx, speaker="candidate", text=ans2,
                              probe_dimension=probe.dimension, engagement="normal")
            if settings.enable_voice:
                t2.voice = voice.analyze_voice(idx, ans2)
            transcript.turns.append(t2)
            idx += 1
        # 空泛答 → 澄清追问(要求量化/具体细节);与 scaffold 区分:候选人在题但讲不到点上
        elif settings.enable_adaptive and decision["move"] == "clarify" and clarifies < max_clarifies:
            clarifies += 1
            cq = interviewer.ask(probe, "clarify", prev_answer=ans)
            transcript.turns.append(DialogueTurn(index=idx, speaker="interviewer", text=cq,
                                                 move="clarify", probe_dimension=probe.dimension))
            idx += 1
            ans2 = candidate.reply(probe, "clarify")
            t2 = DialogueTurn(index=idx, speaker="candidate", text=ans2,
                              probe_dimension=probe.dimension, engagement="normal")
            if settings.enable_voice:
                t2.voice = voice.analyze_voice(idx, ans2)
            transcript.turns.append(t2)
            idx += 1
        _prev_ans = ans          # 下一维度提问时可自然承接候选人上一答
        if decision["move"] == "wrap_up":
            break
    return transcript
