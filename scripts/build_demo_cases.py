"""用真实大模型完整跑一遍演示流程,把生成的真实案例(报告/转写/沙盒)持久化到 data/demo_state.json。

之后 web 启动会直接加载这些"真实 LLM 案例",不再每次现跑、也不走 mock。

    AI_INTERVIEWER_MODE=live python scripts/build_demo_cases.py     # 用 .env 里的真实端点

注意:会调用真实 LLM(约 20~30 分钟、若干次调用),仅需在案例需要刷新时运行一次。
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 强制真实模型(即使命令行没显式设,也不允许 mock 生成"假案例")
if os.getenv("AI_INTERVIEWER_MODE", "").strip().lower() in ("", "mock"):
    os.environ["AI_INTERVIEWER_MODE"] = "live"
os.environ.setdefault("INTERVIEW_LLM", "1")
os.environ["DEMO_REBUILD"] = "1"   # 跳过 golden→state 自举,强制真实重跑(否则 seed_demo 会因已加载而早退)

STATE = os.getenv("DEMO_STATE_PATH", os.path.join(ROOT, "data", "demo_state.json"))
if os.path.exists(STATE):
    os.remove(STATE)                     # 清掉旧案例,确保 seed_demo 会重新真实生成
    print(f"[build] 已删除旧案例:{STATE}")

# 导入必须在删除之后:导入时会创建 ENGINE 并尝试从 STATE 加载(此刻为空)
from src.web import server  # noqa: E402

print(f"[build] 模式={server.SETTINGS.mode} 模型={server.SETTINGS.policy.model} "
      f"policy_max_tokens={server.SETTINGS.policy.max_tokens} judge_max_tokens={server.SETTINGS.judge.max_tokens}")
assert not server.SETTINGS.is_mock, "拒绝在 mock 下生成案例(那会是假数据)"

t0 = time.time()
server.seed_demo()                        # 真实跑完整流程并逐步持久化到 STATE
dt = time.time() - t0

e = server.ENGINE
print(f"\n[build] 完成,用时 {dt/60:.1f} 分钟。候选人 {len(e.apps)} 位:")
for a in e.apps.values():
    rep = a.report
    print(f"  · {a.candidate_name:<22} stage={a.stage.value:<9} "
          f"total={getattr(rep,'total_score',None)} rec={getattr(rep,'recommendation',None)} "
          f"turns={len(getattr(rep,'transcript',[]) or [])}")
u = e.agent.llm.usage_summary()
print(f"[build] LLM 用量:calls={int(u['calls'])} errors={int(u['errors'])} "
      f"tokens={int(u['total_tokens'])} avg={u['avg_latency_sec']}s/call")

# 同步写入 golden 基线(入库,只读):运行时工作副本(demo_state.json)缺失时会从它拷贝
import shutil  # noqa: E402
GOLDEN = os.path.join(ROOT, "data", "demo_cases.json")
shutil.copyfile(STATE, GOLDEN)
print(f"[build] 案例已存:{STATE}\n[build] golden 基线:{GOLDEN}")
