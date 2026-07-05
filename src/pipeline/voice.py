"""伪多模态:语音 → 文字 → 表层特征(流畅度/停顿/语速)。

会议共识(张宗宝):当前不做端到端语音特质识别,先"伪多模态"——语音转文字后,
用规则检测流畅度/停顿/语气词作为沟通能力的补充指标。真多模态后续演进。
"""

from __future__ import annotations

import re

from ..schemas import VoiceSignal

_FILLERS = ["嗯", "啊", "呃", "那个", "就是", "然后那个", "这个那个", "um", "uh"]


def transcribe(audio_ref: str) -> str:
    """占位:真实部署接 ASR;当前假定上游已转写,直接返回文本引用。"""
    return audio_ref


def analyze_voice(turn_index: int, text: str, duration_sec: float = 0.0) -> VoiceSignal:
    """从(转写)文本估计表层语音特征。"""
    n_chars = max(1, len(text))
    filler_hits = sum(text.count(f) for f in _FILLERS)
    # 停顿信号:省略号 / 连续标点 / 破折号(口语停顿在转写里的常见痕迹)
    pauses = len(re.findall(r"\.{3,}|…+|。。。|，{2,}|、{2,}|——|\s[-—]\s", text))
    filler_ratio = round(min(1.0, filler_hits / max(1, n_chars / 20)), 3)
    fluency = round(max(0.0, 1.0 - 0.5 * filler_ratio - 0.05 * pauses), 3)
    # 注:语速(wpm)需真实音频时长;伪多模态(纯转写)无音频时长 → 0,接 ASR 后填充。
    wpm = round((n_chars / duration_sec * 60.0), 1) if duration_sec > 0 else 0.0
    return VoiceSignal(turn_index=turn_index, fluency=fluency, pauses=pauses,
                       filler_ratio=filler_ratio, words_per_min=wpm)
