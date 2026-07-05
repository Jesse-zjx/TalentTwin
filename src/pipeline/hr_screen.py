"""HR 面评估:从动机陈述/简历评估价值观与职业动机,产出文化匹配度。

技术面之外的单独评估(葛韩杰方案)。mock 走关键词启发式;deepseek 走 LLM 打分。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..config import Settings
from ..domains.hr_culture import build_hr_model
from ..llm import LLMClient, build_messages
from ..schemas import CandidateProfile, DimensionScore, Evidence, VerificationFinding

_KW = {
    "求职动机": ["兴趣", "热爱", "成长", "认同", "长期", "方向", "投入", "喜欢", "挑战"],
    "职业规划": ["规划", "目标", "方向", "三年", "五年", "深耕", "发展", "成为"],
    "工作价值观": ["责任", "诚信", "团队", "协作", "靠谱", "担当", "结果", "用户"],
}


class HRScreener:
    def __init__(self, settings: Settings, llm: Optional[LLMClient] = None):
        self.settings = settings
        self.llm = llm
        self.model = build_hr_model()

    def assess(self, profile: CandidateProfile, motivation_text: str = ""
               ) -> Tuple[List[DimensionScore], float, List[VerificationFinding]]:
        text = motivation_text or (profile.summary + " " + " ".join(profile.experiences))
        scores: List[DimensionScore] = []
        findings: List[VerificationFinding] = []

        if self.settings.is_mock or self.llm is None:
            for d in self.model.dimensions:
                hits = [k for k in _KW.get(d.name, []) if k in text]
                score = max(1.0, min(5.0, 2.0 + 0.6 * len(hits) + (1.0 if len(text) > 40 else 0.0)))
                ev = []
                if hits:
                    ev = [Evidence(turn_index=-1, quote=hits[0], rationale=f"HR面:命中价值观/动机信号「{hits[0]}」",
                                   grounded=True)]
                scores.append(DimensionScore(dimension=d.name, score=round(score, 1),
                                             max_score=5, confidence=0.6, evidence=ev))
        else:
            try:
                data = self.llm.complete_json(build_messages(
                    "你是 HR 面试官,评估候选人的价值观与职业动机。只输出 JSON。",
                    f"候选人材料/动机:{text}\n按 1~5 分给出:"
                    f"{{\"求职动机\":<分>,\"职业规划\":<分>,\"工作价值观\":<分>,\"rationale\":\"\"}}"),
                    endpoint=self.settings.judge, task="hr_screen")
                for d in self.model.dimensions:
                    sc = max(1.0, min(5.0, float(data.get(d.name, 3))))
                    scores.append(DimensionScore(dimension=d.name, score=sc, max_score=5,
                                                 confidence=0.7,
                                                 evidence=[Evidence(turn_index=-1, quote=str(data.get("rationale", ""))[:60],
                                                                    rationale="HR面 LLM 评估", grounded=True)]))
            except Exception:  # noqa: BLE001
                s2 = Settings(); s2.mode = "mock"
                return HRScreener(s2).assess(profile, motivation_text)

        weights = {d.name: (d.weight or 1.0 / len(self.model.dimensions)) for d in self.model.dimensions}
        culture_fit = round(sum(weights[s.dimension] * s.score for s in scores) / 5.0 * 100.0, 1)
        if culture_fit < 50:
            findings.append(VerificationFinding(
                type="culture_fit", severity="warning",
                message=f"HR面文化匹配度偏低({culture_fit}/100),建议 HR 复核价值观/动机。"))
        return scores, culture_fit, findings
