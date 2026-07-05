"""端到端冒烟:启动 web 服务 → 用无头浏览器登录并遍历每个视图 → 断言无 console 报错、关键视图有内容。

用途:防前端回归(多岗位面板 / 数据洞察骨架屏 / 详情 transcript 等)。CI 与本地皆可跑:

    python scripts/e2e_smoke.py                 # 自起服务 + 自测(缺 playwright/浏览器则跳过并返回 0)
    E2E_BASE=http://127.0.0.1:8080 python scripts/e2e_smoke.py   # 复用已在跑的服务

依赖:pip install playwright && python -m playwright install chromium
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIEWS = ["overview", "board", "candidates", "inbox", "analytics", "jobs", "req", "new", "guide"]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _wait_health(base: str, timeout: float = 30.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    return False


def _run(base: str) -> int:
    from playwright.sync_api import sync_playwright

    errors, problems = [], []
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 1360, "height": 900})
        page = ctx.new_page()
        page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        ctx.request.post(base + "/api/login",
                         data=json.dumps({"username": "admin", "password": "admin123"}),
                         headers={"Content-Type": "application/json"})
        page.goto(base, wait_until="networkidle")
        page.wait_for_timeout(1200)
        for v in VIEWS:
            page.evaluate(f"nav('{v}')")
            page.wait_for_timeout(1500 if v != "analytics" else 9000)
            html = page.inner_html(f"#v-{v}")
            if len(html.strip()) < 20:
                problems.append(f"view {v} 内容为空")

        # 候选人门户:投递 → 开始 AI 面试 → 作答一轮(守护交互面试后端链路)
        try:
            jobs = ctx.request.get(base + "/api/public/jobs").json()
            rid = next((j["req_id"] for j in jobs if j["req_id"] == "req01"), jobs[0]["req_id"])
            nm = "E2E候选人" + str(int(time.time()))   # 每次唯一,避免与历史投递去重冲突
            resume = ("资深数据工程师，5 年经验。精通 Python 与 SQL，熟练 pandas；有 5 年数据清洗、ETL 管道"
                      "与数据分析经验；擅长数据质量校验与异常处理。熟悉 Airflow、Spark，主导过 PB 级数据平台建设，"
                      "负责数据质量治理与口径对齐，带队协作，注重可验证与可复现。")
            ap = ctx.request.post(base + "/api/public/apply", data=json.dumps(
                {"req_id": rid, "name": nm, "resume_text": resume}),
                headers={"Content-Type": "application/json"}).json()
            aid = ap.get("app_id", "")
            st = ctx.request.post(base + "/api/public/interview/start", data=json.dumps(
                {"app_id": aid, "name": nm}), headers={"Content-Type": "application/json"}).json()
            if not st.get("ok") or not st.get("question"):
                problems.append(f"候选人门户:开始面试失败 {st}")
            else:
                ans = "关于技术能力与问题解决:我在项目里主导 ETL 管道设计，遇到线上问题先定位再权衡方案，和团队沟通对齐后落地，交付前自测边界情况。"
                done = False
                for _ in range(14):
                    rp = ctx.request.post(base + "/api/public/interview/reply", data=json.dumps(
                        {"app_id": aid, "name": nm, "text": ans}),
                        headers={"Content-Type": "application/json"}).json()
                    if not rp.get("ok"):
                        problems.append(f"候选人门户:面试作答失败 {rp}")
                        break
                    if rp.get("done"):
                        done = True
                        break
                # 断点续答:未结束时 start 应返回 resumed+history
                if not done:
                    rs = ctx.request.post(base + "/api/public/interview/start", data=json.dumps(
                        {"app_id": aid, "name": nm}), headers={"Content-Type": "application/json"}).json()
                    if not rs.get("resumed") or not rs.get("history"):
                        problems.append(f"候选人门户:断点续答失效 {rs}")
                else:
                    from urllib.parse import quote
                    # 面试收尾后评估在后台线程异步生成报告,反馈可能先返回 generating;轮询到就绪(mock 下数秒完成)
                    fb = {}
                    for _ in range(30):
                        fb = ctx.request.get(
                            base + f"/api/public/feedback?app_id={aid}&name={quote(nm)}").json()
                        if fb.get("ok") or fb.get("status") != "generating":
                            break
                        time.sleep(1)
                    if not fb.get("ok") or "fairness" not in (fb.get("feedback") or {}):
                        problems.append(f"候选人门户:自助反馈失效 {fb}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"候选人门户流程异常: {exc}")
        b.close()
    if errors:
        problems.append("console 报错: " + " | ".join(errors[:10]))
    if problems:
        print("E2E FAIL:\n  - " + "\n  - ".join(problems))
        return 1
    print(f"E2E PASS: {len(VIEWS)} 个视图渲染正常 + 候选人门户 AI 面试链路 OK,0 console 报错")
    return 0


def main() -> int:
    try:
        import playwright  # noqa: F401
    except ImportError:
        print("[e2e] 未安装 playwright,跳过(pip install playwright && playwright install chromium)")
        return 0

    base = os.getenv("E2E_BASE")
    proc = None
    tmp_state = ""
    try:
        if not base:
            port = _free_port()
            base = f"http://127.0.0.1:{port}"
            # 冒烟用一份**一次性状态文件**(从 golden 案例自举),避免污染仓库里的 data/demo_state.json;
            # 并强制 mock(确定性、零网络)+ 宽松初筛门控:本测试只验证前端渲染与交互面试后端链路,
            # 不应受 .env(live/密钥)、初筛阈值波动或历史投递去重影响。
            import tempfile
            tmp_state = os.path.join(tempfile.gettempdir(), f"e2e_state_{port}.json")
            if os.path.exists(tmp_state):
                os.remove(tmp_state)   # 不存在则服务启动时从 data/demo_cases.json 自举
            _env = {**os.environ, "AI_INTERVIEWER_MODE": "mock",
                    "MATCH_GATE_THRESHOLD": "0.05", "DEMO_STATE_PATH": tmp_state}
            proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "src.web.server:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=ROOT, env=_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not _wait_health(base):
            print("[e2e] 服务未就绪")
            return 1
        try:
            return _run(base)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "Executable doesn't exist" in msg or "libnspr4" in msg or "shared libraries" in msg:
                print("[e2e] 浏览器/系统依赖缺失,跳过:", msg[:120])
                return 0
            raise
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                proc.kill()
        if tmp_state and os.path.exists(tmp_state):
            try:
                os.remove(tmp_state)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
