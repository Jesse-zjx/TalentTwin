"""LLM 客户端：OpenAI 兼容(DeepSeek 校园代理) + 鲁棒 JSON 解析 + 可观测 trace。

约定
----
- 真实推理走 `deepseek` 模式：openai SDK 指向代理端点(无需 key)。
- `mock` 模式下不应调用 `complete()`；各业务模块自带确定性分支
  (见 scorer/verifier/data_analyst)，保证零网络、可复现地端到端跑通。
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

from .config import LLMEndpoint, Settings
from .schemas import TraceEvent


def build_messages(system: str, user: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def extract_json(text: str) -> Any:
    """从模型输出中鲁棒地抽取 JSON(对象或数组)。

    处理：```json 代码围栏、前后说明文字、第一个平衡括号块。
    """
    if text is None:
        raise ValueError("空响应，无法解析 JSON")
    s = text.strip()

    # 去掉 ```json ... ``` / ``` ... ``` 围栏
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()

    # 直接尝试
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # 扫描第一个平衡的 {..} 或 [..]
    for opener, closer in (("{", "}"), ("[", "]")):
        start = s.find(opener)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    chunk = s[start:i + 1]
                    try:
                        return json.loads(chunk)
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"无法从响应中解析出 JSON：{text[:200]!r}")


class LLMClient:
    """对两个端点的统一封装。mock 模式下 complete() 主动报错以暴露误用。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._clients: Dict[str, Any] = {}  # 按端点缓存,避免双端点(policy/judge)串用
        self.trace: List[TraceEvent] = []
        # 成本/延迟可观测(KDD 7.5:小模型省成本是卖点,需有实测数据支撑)
        self.usage: Dict[str, float] = {"calls": 0, "errors": 0, "latency_sec": 0.0,
                                        "prompt_tokens": 0, "completion_tokens": 0}

    def usage_summary(self) -> Dict[str, Any]:
        u = self.usage
        c = max(1, int(u["calls"]))
        return {**u, "avg_latency_sec": round(u["latency_sec"] / c, 3),
                "total_tokens": int(u["prompt_tokens"] + u["completion_tokens"])}

    # ----------------------------------------------------------------- #
    def _get_client(self, endpoint: LLMEndpoint):
        key = f"{endpoint.base_url}|{endpoint.timeout}"
        if key not in self._clients:
            from openai import OpenAI  # 延迟导入，mock 模式无需安装亦可

            self._clients[key] = OpenAI(
                base_url=endpoint.base_url,
                api_key=endpoint.api_key or "EMPTY",
                timeout=endpoint.timeout,
                max_retries=0,  # 自己控制重试以便记录 trace
            )
        return self._clients[key]

    def complete(
        self,
        messages: List[Dict[str, str]],
        endpoint: Optional[LLMEndpoint] = None,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        task: str = "",
        retries: int = 2,
        force: bool = False,
        timeout: Optional[float] = None,
    ) -> str:
        # force=True:允许在 mock 全局模式下发起真实调用(仅用于"实时候选人面试"的自然提问,
        # 需已配置真实端点/密钥)。种子模拟/评分等仍走确定性分支,不传 force。
        if self.settings.is_mock and not force:
            raise RuntimeError(
                "mock 模式不应调用 LLMClient.complete()；业务模块应走确定性分支。"
            )
        ep = endpoint or self.settings.judge
        # 允许单次调用覆写超时(如实时面试提问需 fail-fast,端点慢/挂时快速回退模板,不冻结候选人)
        if timeout is not None and timeout != ep.timeout:
            import dataclasses as _dc
            ep = _dc.replace(ep, timeout=float(timeout))
        client = self._get_client(ep)
        temp = ep.temperature if temperature is None else temperature
        mtok = ep.max_tokens if max_tokens is None else max_tokens

        last_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            t0 = time.time()
            try:
                resp = client.chat.completions.create(
                    model=ep.model,
                    messages=messages,
                    temperature=temp,
                    max_tokens=mtok,
                )
                content = resp.choices[0].message.content or ""
                dt = time.time() - t0
                self.usage["calls"] += 1
                self.usage["latency_sec"] += dt
                u = getattr(resp, "usage", None)
                if u is not None:
                    self.usage["prompt_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
                    self.usage["completion_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
                self.trace.append(TraceEvent(
                    stage=task or "llm",
                    kind="llm_call",
                    summary=f"{ep.model} ok ({len(content)} chars)",
                    detail={
                        "task": task,
                        "attempt": attempt,
                        "duration_sec": round(time.time() - t0, 3),
                        "prompt_chars": sum(len(m["content"]) for m in messages),
                    },
                ))
                return content
            except Exception as exc:  # noqa: BLE001 —— 记录后重试
                last_err = exc
                self.usage["errors"] += 1
                self.usage["latency_sec"] += time.time() - t0
                self.trace.append(TraceEvent(
                    stage=task or "llm",
                    kind="llm_call",
                    summary=f"{ep.model} 失败(尝试{attempt})：{type(exc).__name__}",
                    detail={"task": task, "error": str(exc)[:300]},
                ))
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM 调用失败({task})：{last_err}")

    _RAISE = object()  # 哨兵:未传 default 时维持"失败即抛"的旧行为

    def complete_json(
        self,
        messages: List[Dict[str, str]],
        endpoint: Optional[LLMEndpoint] = None,
        *,
        task: str = "",
        default: Any = _RAISE,
        **kw: Any,
    ) -> Any:
        """调用并解析 JSON。传 default 则失败(调用/解析异常)时返回 default 而非抛出,
        便于各处统一优雅回退(LLM 在 max_tokens 截断时常返回非法 JSON)。"""
        try:
            raw = self.complete(messages, endpoint, task=task, **kw)
            return extract_json(raw)
        except Exception:  # noqa: BLE001
            if default is LLMClient._RAISE:
                raise
            return default

    # ----------------------------------------------------------------- #
    def note(self, stage: str, summary: str, **detail: Any) -> None:
        self.trace.append(TraceEvent(stage=stage, kind="note", summary=summary, detail=detail))
