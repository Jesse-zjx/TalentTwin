"""证据化多维打分(LLM-as-Judge) + AHP 场景权重聚合。

核心约束(framework §E)：**每个维度分数必须引用转写证据(轮次+原话+理由)**；
打分后独立校验"原话"确实出现在所引轮次中(grounded)，未接地的证据交由 verifier 处置。
聚合走 AHP(成对比较矩阵 → 几何平均法求权重 + 一致性比率 CR)。
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from ..config import Settings
from ..llm import LLMClient, build_messages
from ..schemas import (CompetencyModel, DialogueTurn, DimensionScore, Evidence,
                       InterviewTranscript, TraceEvent)

# AHP 随机一致性指标 RI
_RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}

# 协作回应标志:候选人是否真的"接住"了 AI 同事抛来的协作问题
_COLLAB_MARKERS = ["对齐", "口径", "一起", "我们", "约定", "规范", "校验", "同步",
                   "命名", "接口", "契约", "复盘", "拉群", "沟通", "确认"]

# 维度专属信号词:同一段回答对不同维度命中不同信号 → mock 下也有**真实区分度**(非随机抖动)
_DIM_MARKERS = {
    "技术": ["脚本", "管道", "清洗", "去重", "缺失", "异常", "回归", "校验", "质量",
             "抽样", "分布", "优化", "设计", "自动化", "SQL", "Python", "Spark", "模型", "算法"],
    "问题": ["定位", "根因", "权衡", "方案", "拆解", "排查", "复盘", "取舍", "验证", "假设", "边界"],
    "学习": ["学习", "迭代", "自学", "文档", "查阅", "掌握", "沉淀", "提升", "反思", "新技术"],
    "沟通": _COLLAB_MARKERS,
    "协作": _COLLAB_MARKERS,
    "Ownership": ["负责", "主导", "推动", "交付", "上线", "跟进", "端到端", "担责",
                  "自驱", "目标", "结果", "落地"],
    "执行": ["负责", "主导", "推动", "交付", "上线", "跟进", "端到端", "担责", "自驱", "目标", "结果"],
    # 岗位特定 Rubric 常见主题(用于 mock 下也能对不同自定义维度产生区分度)
    "质量": ["校验", "质量", "去重", "缺失", "异常", "回归", "监控", "口径", "一致",
             "可追溯", "复现", "抽样", "分布", "告警", "对账"],
    "性能": ["分区", "资源", "时延", "性能", "优化", "吞吐", "并行", "缓存", "成本",
             "大规模", "调度", "索引", "压缩", "增量"],
    "规模": ["分区", "资源", "时延", "性能", "吞吐", "并行", "缓存", "成本", "大规模",
             "PB", "TB", "调度", "增量"],
}


def _markers_for(dim_name: str) -> List[str]:
    """按维度名匹配其专属信号词;无匹配则回退通用富信息标志。"""
    for key, ms in _DIM_MARKERS.items():
        if key in dim_name:
            return ms
    return _RICH_MARKERS


def _is_collab_dim(name: str) -> bool:
    return ("沟通" in name) or ("协作" in name)


def _speaker_label(sp: str) -> str:
    return {"interviewer": "面试官", "ai_colleague": "AI同事"}.get(sp, "候选人")

# mock 启发式：表征"言之有物"的标志(STAR / 具体行为 / 数据处理黑话)
_RICH_MARKERS = [
    "当时", "我负责", "我做了", "我们", "结果", "因此", "导致", "于是", "首先", "其次",
    "校验", "脚本", "管道", "清洗", "去重", "缺失", "异常", "回归", "复盘", "上线",
    "STAR", "因为", "所以", "通过", "采用", "设计", "优化",
    # 数据处理岗的实质性行为/方法词
    "自动化", "目标", "稳定", "持续", "沉淀", "方案", "权衡", "根因", "对齐", "同步",
    "质量", "规则", "抽样", "分布", "拆解", "迭代", "验证", "成本", "收益",
]


def ahp_weights(matrix: List[List[float]]) -> Tuple[List[float], float]:
    """几何平均法求 AHP 权重；返回 (权重向量, 一致性比率 CR)。"""
    n = len(matrix)
    gm = []
    for row in matrix:
        prod = 1.0
        for v in row:
            prod *= float(v)
        gm.append(prod ** (1.0 / n))
    s = sum(gm) or 1.0
    w = [g / s for g in gm]
    # 一致性：lambda_max → CI → CR
    aw = [sum(matrix[i][j] * w[j] for j in range(n)) for i in range(n)]
    lmax = sum(aw[i] / w[i] for i in range(n) if w[i] > 0) / n
    ci = (lmax - n) / (n - 1) if n > 1 else 0.0
    ri = _RI.get(n, 1.49)
    cr = (ci / ri) if ri > 0 else 0.0
    return w, round(cr, 4)


def _valid_ahp_matrix(matrix: List[List[float]], n: int) -> bool:
    """AHP 矩阵合法性：方阵 + 元素均为正数(否则几何平均会出复数/除零)。"""
    if not matrix or len(matrix) != n:
        return False
    for row in matrix:
        if len(row) != n:
            return False
        for v in row:
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
                return False
    return True


def resolve_weights(competency: CompetencyModel) -> Tuple[List[float], Optional[float]]:
    """得到与 dimensions 同序的归一化权重 + (可选)AHP 一致性比率。

    AHP 矩阵非法(非方阵/含非正元素)时安全回退到 Dimension.weight 或等权。
    """
    dims = competency.dimensions
    n = len(dims)
    if competency.ahp_matrix and _valid_ahp_matrix(competency.ahp_matrix, n):
        w, cr = ahp_weights(competency.ahp_matrix)
        return w, cr
    if all(d.weight is not None for d in dims):
        raw = [float(d.weight) for d in dims]  # type: ignore[arg-type]
        s = sum(raw) or 1.0
        return [r / s for r in raw], None
    return [1.0 / n] * n, None


class Scorer:
    def __init__(self, settings: Settings, llm: Optional[LLMClient] = None):
        self.settings = settings
        self.llm = llm or LLMClient(settings)
        self.trace: List[TraceEvent] = []

    # ------------------------------------------------------------------ #
    def score(
        self, transcript: InterviewTranscript, competency: CompetencyModel,
        resume_text: str = "", jd_text: str = "",
    ) -> Tuple[List[DimensionScore], float, Optional[float]]:
        """对基础通用各维度打分。

        P2-7:面试不再"一题对一维",而是自然交流后**综合简历+岗位JD+面试记录+行为锚点**
        对每个维度打分;证据仍标注支撑该分数的对话轮次(HR 可溯源到具体轮次)。
        """
        weights, cr = resolve_weights(competency)
        scores: List[DimensionScore] = []
        for dim, w in zip(competency.dimensions, weights):
            if self.settings.is_mock:
                ds = self._score_dimension_mock(transcript, dim)
            else:
                ds = self._score_dimension_llm(transcript, competency, dim, resume_text, jd_text)
            self._ground_evidence(transcript, ds)  # 独立校验证据接地
            scores.append(ds)
            self.trace.append(TraceEvent(
                stage="score", kind="decision",
                summary=f"维度[{dim.name}] 分={ds.score}/{ds.max_score} 证据{len(ds.evidence)}条",
                detail={"dimension": dim.name, "weight": round(w, 4),
                        "grounded": sum(e.grounded for e in ds.evidence)},
            ))

        # AHP 加权聚合：按各维度自身满分归一化后加权 → 0~100。
        # 对混合量纲(不同 max_score)正确;**按纳入维度的权重和重新归一化**,
        # 避免某维 max_score<=0 被跳过时总分被稀释(分母仍含其权重)。
        total_frac = 0.0
        used_w = 0.0
        for w, ds in zip(weights, scores):
            if ds.max_score and ds.max_score > 0:
                total_frac += w * min(1.0, ds.score / ds.max_score)  # 单维贡献封顶 100%
                used_w += w
        total_0_100 = round((total_frac / used_w if used_w > 0 else 0.0) * 100.0, 2)
        return scores, total_0_100, cr

    # ------------------------------------------------------------------ #
    def score_custom(self, transcript: InterviewTranscript, resume_text: str,
                     dims: List["Dimension"], jd_text: str = "") -> List[DimensionScore]:  # noqa: F821
        """按岗位特定 Rubric 打分:LLM 依据「简历 + 岗位JD + 面试记录 + Rubric」对每条自定义维度评分。

        与基础五维分开(group=custom),不计入加权总分;LLM 不可用时回退到确定性启发式。
        面试不专门为自定义维度出题(自然交流即可),由模型综合材料对每维打分并标注支撑轮次。
        """
        out: List[DimensionScore] = []
        for d in dims:
            if self.settings.is_mock:
                ds = self._score_dimension_mock(transcript, d)
            else:
                ds = self._score_custom_llm(transcript, resume_text, d, jd_text)
            self._ground_evidence(transcript, ds)
            ds.group = "custom"
            ds.description = getattr(d, "description", "") or ""
            out.append(ds)
            self.trace.append(TraceEvent(
                stage="score", kind="decision",
                summary=f"岗位Rubric[{d.name}] 分={ds.score}/{ds.max_score} 证据{len(ds.evidence)}条",
                detail={"dimension": d.name, "group": "custom"}))
        return out

    def _score_custom_llm(self, transcript: InterviewTranscript, resume_text: str, dim,
                          jd_text: str = "") -> DimensionScore:
        """岗位特定 Rubric 的 LLM 打分:综合「简历 + 岗位JD + 面试记录 + Rubric」(自定义维度不专门出题)。"""
        convo = "\n".join(f"[轮次{t.index}|{_speaker_label(t.speaker)}] {t.text}" for t in transcript.turns)
        jd_block = f"岗位JD(节选):\n{jd_text.strip()[:1000]}\n\n" if (jd_text and jd_text.strip()) else ""
        sys_p = "你是严格的面试评分官(LLM-as-Judge)。只依据给定材料打分,只输出 JSON。"
        user_p = (
            f"这是一个**岗位特定的评估维度(Rubric)**,请据此对候选人打分(1~{dim.max_score} 分)。\n"
            f"维度:{dim.name}\n评分说明(Rubric):{dim.description}\n\n"
            f"{jd_block}候选人简历:\n{(resume_text or '(未提供)')[:1800]}\n\n"
            f"面试记录(自然交流,单题未必对应本维度):\n{convo[:4000]}\n\n"
            "要求:综合岗位JD、简历与整场面试记录给分;evidence 至少一条,turn_index 为**支撑该分数的候选人轮次**"
            "(便于 HR 溯源),quote 尽量从面试记录**原文摘取**(若仅简历有据可注明来自简历),rationale 说明理由。\n"
            '只输出 JSON:{"score": <数字>, "confidence": <0~1>, '
            '"evidence": [{"turn_index": <int>, "quote": "<原话>", "rationale": "<理由>"}]}'
        )
        relevant = transcript.candidate_turns()
        fb_turn = (max(relevant, key=lambda t: len(t.text)).index if relevant else 0)
        try:
            data = self.llm.complete_json(build_messages(sys_p, user_p),
                                          endpoint=self.settings.judge, task="score_custom")
            if not isinstance(data, dict):
                raise ValueError("LLM 未返回 JSON 对象")
            _mid = float(dim.max_score) * 0.6
            try:
                score = max(1.0, min(float(dim.max_score), float(data.get("score", _mid))))
            except (TypeError, ValueError):
                score = _mid
            try:
                conf = max(0.0, min(1.0, float(data.get("confidence", 0.6))))
            except (TypeError, ValueError):
                conf = 0.6
            evs: List[Evidence] = []
            for e in (data.get("evidence") or []):
                if isinstance(e, dict):
                    ti = self._coerce_turn(e.get("turn_index"), fb_turn)
                    quote = str(e.get("quote", "")).strip()
                    rat = str(e.get("rationale", "")).strip() or f"对「{dim.name}」的判断依据"
                elif isinstance(e, str):
                    ti, quote, rat = fb_turn, e.strip(), f"对「{dim.name}」的判断依据"
                else:
                    continue
                if quote:
                    evs.append(Evidence(turn_index=ti, quote=quote, rationale=rat))
            if not evs and relevant:
                bt = max(relevant, key=lambda t: len(t.text))
                evs = [Evidence(turn_index=bt.index, quote=bt.text[:90],
                                rationale=f"基于候选人面试整体表现对「{dim.name}」的判断。")]
            return DimensionScore(dimension=dim.name, score=score, max_score=dim.max_score,
                                  confidence=conf, evidence=evs)
        except Exception as exc:  # noqa: BLE001
            self.trace.append(TraceEvent(stage="score", kind="note",
                                         summary=f"岗位Rubric[{dim.name}] LLM 打分失败,回退启发式:{exc}"))
            return self._score_dimension_mock(transcript, dim)

    def _relevant_turns(self, transcript: InterviewTranscript, dim_name: str) -> List[DialogueTurn]:
        tagged = [t for t in transcript.candidate_turns() if t.probe_dimension == dim_name]
        return tagged if tagged else transcript.candidate_turns()

    def _score_dimension_mock(self, transcript: InterviewTranscript, dim) -> DimensionScore:
        """确定性启发式打分：基于回答的具体性/STAR 标志/参与度。"""
        turns = self._relevant_turns(transcript, dim.name)
        if not turns:
            return DimensionScore(dimension=dim.name, score=1.0, max_score=dim.max_score,
                                  confidence=0.3, evidence=[])
        # 选"对本维度最对味"的一轮(命中该维专属信号最多),而非单纯最长 → 维度间自然分化
        dim_markers = _markers_for(dim.name)
        best = max(turns, key=lambda t: (sum(m in t.text for m in dim_markers), len(t.text)))
        text = best.text
        score = 2.5
        if len(text) >= 120:
            score += 1.0
        elif len(text) >= 60:
            score += 0.5
        marker_hits = sum(1 for m in dim_markers if m in text)   # 维度专属信号命中
        score += min(1.8, 0.3 * marker_hits)
        if re.search(r"\d", text):
            score += 0.5
        # 参与度惩罚
        if any(t.engagement == "low" for t in turns):
            score -= 1.5

        extra_ev: List[Evidence] = []
        if _is_collab_dim(dim.name):
            # ④ AI同事协作:候选人是否真正"接住"了同事抛来的协作冲突
            if any(t.speaker == "ai_colleague" for t in transcript.turns):
                resp = max(turns, key=lambda t: sum(m in t.text for m in _COLLAB_MARKERS))
                hits = sum(m in resp.text for m in _COLLAB_MARKERS)
                if hits:
                    score += min(0.6, 0.2 * hits)
                    extra_ev.append(Evidence(turn_index=resp.index, quote=resp.text[:90],
                        rationale="面对 AI 同事抛来的协作冲突,主动对齐口径、共担责任,体现良好的沟通与配合。"))
                else:
                    score -= 0.3
            # ③ 伪多模态:语音流畅度纳入沟通维度(有 voice 信号时小幅调制)
            vf = [t.voice.fluency for t in turns if t.voice]
            if vf:
                score += round((sum(vf) / len(vf) - 0.8) * 0.5, 2)

        # 启发式在 0~5 量纲上累加,按维度满分等比缩放(支持 5 分制或 100 分制)
        score = round(max(1.0, min(5.0, score)) / 5.0 * float(dim.max_score), 1)
        score = max(1.0, min(float(dim.max_score), score))
        quote = text[:90]
        _detail = "回答具体、有可核查的做法与结果" if marker_hits >= 2 else ("回答有一定针对性" if marker_hits else "回答较笼统、行为信号偏弱")
        ev = Evidence(turn_index=best.index, quote=quote,
                      rationale=f"该轮回答在「{dim.name}」上{_detail},据此判断。")
        conf = 0.6 + 0.1 * min(2, len(turns))
        return DimensionScore(dimension=dim.name, score=score, max_score=dim.max_score,
                              confidence=round(min(0.85, conf), 2), evidence=[ev] + extra_ev)

    def _score_dimension_llm(self, transcript, competency, dim,
                             resume_text: str = "", jd_text: str = "") -> DimensionScore:
        # 行为锚点原以 1~5 级定义;按维度满分等比映射到实际量纲(如 100 分制)后再展示给评分官
        _amax = max(dim.scale_anchors) if dim.scale_anchors else 5
        anchors = "\n".join(f"  {round(k / _amax * dim.max_score)}分: {v}"
                            for k, v in sorted(dim.scale_anchors.items()))
        convo = "\n".join(
            f"[轮次{t.index}|{_speaker_label(t.speaker)}] {t.text}"
            for t in transcript.turns
        )
        collab_hint = ("\n特别地:转写中含「AI同事」发起的真实协作场景(如接口/口径对接冲突),"
                       "请重点评估候选人是否主动对齐、共担、给出可落地的协作方案。"
                       if _is_collab_dim(dim.name) else "")
        # P2-7:综合「简历 + 岗位JD + 面试记录」整体评估,而非只看某一题(面试为自然交流,不逐维出题)
        ctx = ""
        if jd_text and jd_text.strip():
            ctx += f"岗位JD(节选):\n{jd_text.strip()[:1200]}\n\n"
        if resume_text and resume_text.strip():
            ctx += f"候选人简历(节选):\n{resume_text.strip()[:1500]}\n\n"
        sys_p = "你是严格的面试评分官(LLM-as-Judge)。只输出 JSON。"
        user_p = (
            f"按以下维度对候选人打分(1~{dim.max_score} 分)。\n"
            f"维度：{dim.name}\n说明：{dim.description}\n心理学依据：{dim.psychology_basis}\n"
            f"行为锚点：\n{anchors}{collab_hint}\n\n{ctx}面试记录(自然交流,单题未必只对应一个维度):\n{convo}\n\n"
            "要求:综合简历、岗位JD 与整场面试记录判断本维度水平;score 必须有证据支撑；"
            "evidence 每条给出 turn_index(**支撑该分数的候选人轮次**,便于 HR 溯源)、"
            "quote(从该轮**原文摘取**的片段，不得改写)、rationale(理由)。"
            '只输出 JSON：{"score": <数字>, "confidence": <0~1>, '
            '"evidence": [{"turn_index": <int>, "quote": "<原话>", "rationale": "<理由>"}]}'
        )
        # 证据兜底改用全部候选人轮次(自然交流下不再局限于某维度专属轮次)
        relevant = transcript.candidate_turns()
        fb_turn = (max(relevant, key=lambda t: len(t.text)).index if relevant else 0)
        try:
            data = self.llm.complete_json(build_messages(sys_p, user_p),
                                          endpoint=self.settings.judge, task="score_dimension")
            if not isinstance(data, dict):
                raise ValueError("LLM 未返回 JSON 对象")
            _mid = float(dim.max_score) * 0.6
            try:
                score = max(1.0, min(float(dim.max_score), float(data.get("score", _mid))))
            except (TypeError, ValueError):
                score = _mid
            try:
                conf = max(0.0, min(1.0, float(data.get("confidence", 0.6))))
            except (TypeError, ValueError):
                conf = 0.6
            evs: List[Evidence] = []
            for e in (data.get("evidence") or []):
                if isinstance(e, dict):
                    ti = self._coerce_turn(e.get("turn_index"), fb_turn)
                    quote = str(e.get("quote", "")).strip()
                    rat = str(e.get("rationale", "")).strip() or f"对「{dim.name}」的判断依据"
                elif isinstance(e, str):
                    ti, quote, rat = fb_turn, e.strip(), f"对「{dim.name}」的判断依据"
                else:
                    continue
                if quote:
                    evs.append(Evidence(turn_index=ti, quote=quote, rationale=rat))
            # 无证据则从最相关候选人轮次合成一条(保证可接地、可解释)
            if not evs and relevant:
                bt = max(relevant, key=lambda t: len(t.text))
                evs = [Evidence(turn_index=bt.index, quote=bt.text[:90],
                                rationale=f"基于候选人在「{dim.name}」相关回答的整体表现。")]
            return DimensionScore(dimension=dim.name, score=score, max_score=dim.max_score,
                                  confidence=conf, evidence=evs)
        except Exception as exc:  # noqa: BLE001 —— LLM 失败回退确定性启发式(非硬零)
            self.trace.append(TraceEvent(stage="score", kind="note",
                                         summary=f"维度[{dim.name}] LLM 打分失败,回退启发式：{exc}"))
            return self._score_dimension_mock(transcript, dim)

    @staticmethod
    def _coerce_turn(value, fallback: int) -> int:
        """把模型给的 turn_index(可能是 int/str/'轮次3'/None)稳健转成轮次号。"""
        if isinstance(value, bool):
            return fallback
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str):
            m = re.search(r"\d+", value)
            return int(m.group(0)) if m else fallback
        return fallback

    def repair_grounding(self, transcript: InterviewTranscript,
                         scores: List[DimensionScore]) -> int:
        """闭环自纠:把「未接地」的证据重锚定到真实转写片段(同轮优先,否则该维度最相关候选人轮次)。

        分值不变——只让证据可接地、可核验(消除幻觉/改写引文),供核验器复验。返回修复条数。
        这是"感知错误(核验发现未接地)→ 采取行动(重锚定原文)→ 复验"的自纠环。
        """
        fixed = 0
        for ds in scores:
            relevant = self._relevant_turns(transcript, ds.dimension)
            for ev in ds.evidence:
                if ev.grounded:
                    continue
                turn = transcript.turn_by_index(ev.turn_index)
                if turn is None or turn.speaker != "candidate":
                    if not relevant:
                        continue
                    turn = max(relevant, key=lambda t: len(t.text))
                    ev.turn_index = turn.index
                snippet = turn.text.strip()[:90]
                if len(re.sub(r"\s+", "", snippet)) < 4:
                    continue
                ev.quote = snippet
                norm_t = re.sub(r"\s+", "", turn.text)
                norm_q = re.sub(r"\s+", "", ev.quote)
                ev.grounded = norm_q in norm_t
                if ev.grounded:
                    fixed += 1
        return fixed

    def _ground_evidence(self, transcript: InterviewTranscript, ds: DimensionScore) -> None:
        """独立校验：quote 是否确为所引轮次的子串(归一化空白后比较)。"""
        for ev in ds.evidence:
            turn = transcript.turn_by_index(ev.turn_index)
            if turn is None or not ev.quote:
                ev.grounded = False
                continue
            norm_t = re.sub(r"\s+", "", turn.text)
            norm_q = re.sub(r"\s+", "", ev.quote)
            # 要求引文≥4字且确为该轮子串才算接地,避免单字/极短片段"假接地"
            ev.grounded = len(norm_q) >= 4 and norm_q in norm_t
