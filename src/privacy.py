"""PII 掩码 + 审计(KDD 7.5 隐私/可靠):把 email / 电话 / 身份证 / 银行卡等敏感串在**外送 LLM 前**脱敏。

原则(数据最小化):
- 本地保留原文(HR 需完整信息用于决策;本地检索/接地也用原文);
- 仅在把简历/转写等发给**第三方模型**时做最小化掩码,并返回命中计数供审计留痕;
- 掩码保留可读前后缀(如手机号 138****88),既脱敏又便于人工二次核对。

零依赖、确定性(可复现、可测)。
"""

from __future__ import annotations

import re
from typing import Dict, Tuple

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_ID_CN = re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")     # 身份证(18 位)
_BANK = re.compile(r"(?<!\d)(\d{16,19})(?!\d)")          # 银行卡(16~19 位)
_PHONE_CN = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")    # 大陆手机号(11 位)


def _mask_email(m: "re.Match") -> str:
    e = m.group(0)
    name, _, dom = e.partition("@")
    keep = name[:2]
    return f"{keep}{'*' * max(1, len(name) - 2)}@{dom}"


def _mask_phone(m: "re.Match") -> str:
    p = m.group(1)
    return f"{p[:3]}****{p[-2:]}"


def mask_pii(text: str, enabled: bool = True) -> Tuple[str, Dict[str, int]]:
    """脱敏并返回 (脱敏文本, 命中计数)。enabled=False 时原样返回,便于开关。

    掩码顺序:先长数字串(身份证/银行卡)再手机号,避免误伤/重叠。
    """
    if not text or not enabled:
        return text or "", {}
    counts: Dict[str, int] = {}

    def _sub(pattern: "re.Pattern", repl, key: str, s: str) -> str:
        n = [0]

        def _r(m: "re.Match") -> str:
            n[0] += 1
            return repl(m) if callable(repl) else repl

        out = pattern.sub(_r, s)
        if n[0]:
            counts[key] = n[0]
        return out

    t = text
    t = _sub(_EMAIL, _mask_email, "email", t)
    t = _sub(_ID_CN, "<ID_MASKED>", "id_card", t)
    t = _sub(_BANK, "<CARD_MASKED>", "bank_card", t)
    t = _sub(_PHONE_CN, _mask_phone, "phone", t)
    return t, counts
