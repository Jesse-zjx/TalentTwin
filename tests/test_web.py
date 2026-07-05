"""Web 服务(FastAPI TestClient):登录鉴权/看板/详情/上传场景/概览/导出 端点。"""

import os

os.environ.setdefault("AI_INTERVIEWER_MODE", "mock")

import pytest
from fastapi.testclient import TestClient

from src.web.server import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # 触发 startup → seed 演示数据
        r = c.post("/api/login", json={"username": "admin", "password": "admin123"})
        assert r.status_code == 200 and r.json()["ok"]   # 登录后 cookie 随 client 保持
        yield c


def test_health(client):
    r = client.get("/api/health").json()
    assert r["ok"] is True and r["seeded"] is True


def test_requires_login():
    """未登录访问受保护接口应 401。"""
    with TestClient(app) as anon:
        assert anon.get("/api/board").status_code == 401
        assert anon.get("/api/overview").status_code == 401
        assert anon.post("/api/decide", json={"app_id": "a01", "decision": "reject"}).status_code == 401


def test_login_bad_password():
    with TestClient(app) as anon:
        assert anon.post("/api/login", json={"username": "hr", "password": "wrong"}).status_code == 401


def test_me(client):
    me = client.get("/api/me").json()
    assert me["login"] is True and me["user"]["role"] == "admin"


def test_board_seeded(client):
    board = client.get("/api/board").json()
    assert sum(len(v) for v in board.values()) >= 3   # 三位 seed 候选人


def test_roles_endpoint_multi_role(client):
    """多岗位注册表接进 web:返回含真沙盒绑定的多个岗位。"""
    d = client.get("/api/roles").json()
    roles = {r["role_id"]: r for r in d["roles"]}
    assert {"biostatistician", "accountant_auditor", "kyb_compliance"}.issubset(roles)
    assert roles["biostatistician"]["sandbox_method"] == "real_data"
    # 平台 UI 不再暴露具体数据集/来源名(改为文档说明);API 返回空字符串。
    assert roles["biostatistician"]["source"] == ""


def test_seeded_multi_role_requisitions(client):
    """启动 seed 应建出多岗位需求,让看板呈现多岗位平台。"""
    o = client.get("/api/overview").json()
    titles = {r["title"] for r in o["reqs"]}
    assert "生物统计师" in titles and "合规/风控分析师" in titles


def test_research_endpoint(client):
    """研究证据端点存在(有无 results 均返回合法结构,不报错)。"""
    r = client.get("/api/research")
    assert r.status_code == 200 and "resume_eval" in r.json()


def test_overview_kpi(client):
    o = client.get("/api/overview").json()
    assert o["total"] >= 3 and o["needs_review"] >= 1   # 造假候选人需复核
    assert "stages" in o and o["mode"] == "mock"


def test_export_csv(client):
    r = client.get("/api/export.csv")
    assert r.status_code == 200 and "text/csv" in r.headers["content-type"]
    assert "candidate" in r.text and "王强" in r.text


def test_app_detail_fraud_flagged(client):
    d = client.get("/api/app/a02").json()
    assert d["report"]["needs_human_review"] is True   # 造假候选人需复核


def test_requisition_then_intake_then_manual_assess(client):
    """完整流程:发起需求 → 录入候选人(只到初筛)→ HR 手动运行评估 → 进决策。"""
    rq = client.post("/api/requisition", json={"title": "测试岗", "jd_text": "精通 Python 与 SQL,2 年数据分析经验。"}).json()
    assert rq["ok"]
    ap = client.post("/api/apply", json={"req_id": rq["req_id"], "name": "赵敏",
                                         "resume_text": "我精通 Python、SQL,有 3 年数据分析与清洗经验。"}).json()
    assert ap["ok"] and ap["stage"] in ("screening", "rejected")   # 投递只到初筛,不自动跑评估
    if ap["passed"]:
        r = client.post(f"/api/assess/{ap['app_id']}").json()       # 运行 AI 评估(AI 面试 + 沙盒)
        # AI 评估完成后落到「人工复试」,由人借助 AI 报告面试后再决策
        assert r["ok"] and r["stage"] in ("human_interview", "decision", "sandbox", "interview")


def test_public_apply_no_auth():
    """公开投递无需登录;只回友好结果,不暴露内部评分/阶段。"""
    with TestClient(app) as anon:
        jobs = anon.get("/api/public/jobs").json()
        assert isinstance(jobs, list) and len(jobs) >= 1            # seed 的 req01
        r = anon.post("/api/public/apply", json={
            "req_id": jobs[0]["req_id"], "name": "公开候选人",
            "resume_text": "我有三年 Python 与 SQL 数据分析经验,做过数据清洗与可视化。"}).json()
        assert r["ok"] and r.get("received") is True
        assert "stage" not in r and "score" not in r and "similarity" not in r


def test_public_apply_validation():
    with TestClient(app) as anon:
        bad = anon.post("/api/public/apply", json={"req_id": "req01", "name": "", "resume_text": "短"})
        assert bad.status_code == 400


def test_role_and_stage_enforcement():
    """部门无权安排面试(403);非决策阶段不可决策(409)。"""
    with TestClient(app) as c:
        c.post("/api/login", json={"username": "dept", "password": "dept123"})
        rq = c.post("/api/requisition", json={"title": "角色测试岗", "jd_text": "精通 Python 与 SQL,2 年数据分析经验。"}).json()
        ap = c.post("/api/apply", json={"req_id": rq["req_id"], "name": "测试人",
                                        "resume_text": "我精通 Python、SQL,有 3 年数据分析与清洗经验。"}).json()
        if ap.get("passed"):
            assert c.post(f"/api/assess/{ap['app_id']}").status_code == 403   # 部门不能安排面试
            assert c.post("/api/decide", json={"app_id": ap["app_id"], "decision": "offer"}).status_code == 409  # 非决策阶段


def test_csv_formula_injection_neutralized(client):
    """候选人名若为公式,导出需被前缀中和。"""
    rq = client.post("/api/requisition", json={"title": "注入岗", "jd_text": "精通 Python 与 SQL,2 年数据分析经验。"}).json()
    client.post("/api/apply", json={"req_id": rq["req_id"], "name": "=HYPERLINK(1)",
                                    "resume_text": "我精通 Python、SQL,有 3 年数据分析经验。"})
    txt = client.get("/api/export.csv").text
    assert "'=HYPERLINK(1)" in txt and "\n=HYPERLINK" not in txt


def test_cross_dept_referral(client):
    """跨部门内推:对已评估候选人 a01 算其他岗位适配度,并可转投。"""
    # 先确保有第二个岗位存在
    rq = client.post("/api/requisition", json={"title": "算法岗", "department": "算法部",
                                               "jd_text": "精通 Python、机器学习、模型迭代与实验设计,3 年经验。"}).json()
    lst = client.get("/api/refer/a01").json()
    assert lst["ok"] and isinstance(lst["ranking"], list) and len(lst["ranking"]) >= 1
    moved = client.post("/api/refer/a01", json={"to_req": rq["req_id"]}).json()
    assert moved["ok"] and moved["app_id"].endswith(rq["req_id"])


def test_board_has_job_title(client):
    b = client.get("/api/board").json()
    flat = [x for v in b.values() for x in v]
    assert flat and all("req_title" in x for x in flat)   # 看板卡片可显示所属岗位


def test_decision_hold_keeps_stage(client):
    """暂缓:保留在 decision 阶段、不结案。"""
    # a01 完成 AI 评估后处于「人工复试」;先记录人工复试意见 → 流转到「决策」再测暂缓
    client.post("/api/human_interview", json={"app_id": "a01", "notes": "复试通过", "rating": 4})
    r = client.post("/api/decide", json={"app_id": "a01", "decision": "hold"}).json()
    assert r["ok"] and r["decision"] == "hold"
    d = client.get("/api/app/a01").json()
    assert d["application"]["stage"] == "decision" and d["application"]["status"] != "done"
    assert "resume_text" in d   # 详情回传原始简历


def test_requisition_close_blocks_public_apply():
    with TestClient(app) as c:
        c.post("/api/login", json={"username": "admin", "password": "admin123"})
        rid = c.post("/api/requisition", json={"title": "临时岗", "jd_text": "精通 Python 与 SQL,2 年经验。"}).json()["req_id"]
        assert any(j["req_id"] == rid for j in c.get("/api/public/jobs").json())
        cl = c.post(f"/api/requisition/{rid}/close").json()
        assert cl["ok"] and cl["status"] == "closed"
        assert not any(j["req_id"] == rid for j in c.get("/api/public/jobs").json())  # 关闭后不再公开
        bad = c.post("/api/public/apply", json={"req_id": rid, "name": "张三",
                                                "resume_text": "我有三年 Python 与 SQL 数据分析与清洗经验。"})
        assert bad.status_code == 400   # 关闭岗位不可投递


def test_public_status_check():
    with TestClient(app) as anon:
        jobs = anon.get("/api/public/jobs").json()
        ap = anon.post("/api/public/apply", json={"req_id": jobs[0]["req_id"], "name": "状态查询人",
                                                  "resume_text": "我有三年 Python 与 SQL 数据分析与可视化经验。"}).json()
        st = anon.get("/api/public/status", params={"app_id": ap["app_id"], "name": "状态查询人"}).json()
        assert st["ok"] and st["status"]
        assert anon.get("/api/public/status", params={"app_id": ap["app_id"], "name": "冒名"}).status_code == 404


def test_analytics_cohort_mining(client):
    """群体数据挖掘:沙盒真算+交叉核验一致;造假者 c02 被标异常。"""
    a = client.get("/api/analytics").json()
    assert a["ok"] and a["n"] >= 2
    assert a["cohort"]["verified"] is True and a["mining"]["verified"] is True
    assert a["mining"]["drivers"] and "clusters" in a["mining"]
    assert "c02" in a["mining"]["anomalies"]["outlier_ids"]      # 造假候选人离群
    assert a["mining"]["tool_exec"]["ok"] and "RESULT" in a["mining"]["tool_exec"]["code"]  # 真跑的 Python


def test_analytics_requires_login():
    with TestClient(app) as anon:
        assert anon.get("/api/analytics").status_code == 401


def test_cohort_dataset_analytics(client):
    """多源数据集分析:接入→质量(沙盒核验)→清洗→挖掘;含数据处理与公平性。"""
    a = client.get("/api/cohort_analytics").json()
    if a["n"] == 0:
        pytest.skip("未生成数据集(scripts/gen_dataset.py)")
    dp = a["data_processing"]
    assert len(dp["sources"]) == 3 and dp["quality"]["verified"] is True
    assert dp["quality"]["duplicates"] >= 1 and dp["clean_steps"]["dedup_removed"] >= 1   # 去重生效
    assert dp["clean_steps"]["imputed"] >= 1 and dp["clean_steps"]["clamped"] >= 1          # 填补/钳制生效
    assert a["cohort"]["verified"] is True and a["mining"]["verified"] is True
    assert a["mining"]["clusters"]["k"] >= 2 and a["mining"]["drivers"]                     # 分群+驱动
    assert "impact_ratio" in a["cohort"]["fairness"]                                        # 公平性
    assert a["mining"]["anomalies"]["outlier_ids"]                                          # 含造假/异常离群


def test_upload_resume_multiformat(client):
    """多格式简历解析:txt 直读;若数据集有 docx 则用 python-docx 解析。"""
    r = client.post("/api/upload_resume",
                    files={"file": ("a.txt", "我精通 Python 与 SQL,有 3 年数据分析经验。".encode("utf-8"), "text/plain")}).json()
    assert r["ok"] and r["format"] == "TXT" and r["chars"] > 5
    import glob
    dx = glob.glob("data/cohort/resumes/*.docx")
    if dx:
        with open(dx[0], "rb") as f:
            rd = client.post("/api/upload_resume", files={"file": (
                "r.docx", f.read(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}).json()
        assert rd["ok"] and rd["format"] == "DOCX" and rd["chars"] > 20


def test_upload_resume_rejects_garbage(client):
    bad = client.post("/api/upload_resume", files={"file": ("x.doc", b"\x00\x01rubbish", "application/msword")})
    assert bad.status_code == 400   # 旧 .doc 不支持 → 明确报错,不静默


def test_two_stage_cosign():
    """两段会签:HR 首签=提议(待会签、不结案);用人部门终签=结案。"""
    with TestClient(app) as c:
        c.post("/api/login", json={"username": "dept", "password": "dept123"})
        rq = c.post("/api/requisition", json={"title": "会签岗", "jd_text": "精通 Python 与 SQL,2 年数据分析经验。"}).json()
        c.post("/api/login", json={"username": "hr", "password": "hr123"})
        ap = c.post("/api/apply", json={"req_id": rq["req_id"], "name": "会签测试",
                                        "resume_text": "我精通 Python、SQL,有 3 年数据分析与清洗经验。"}).json()
        if not ap.get("passed"):
            import pytest
            pytest.skip("未过初筛")
        aid = ap["app_id"]
        c.post(f"/api/assess/{aid}")                       # AI 评估 → 人工复试
        # 人工复试(HR 借助 AI 报告复试)→ 流转到「决策」
        r_hi = c.post("/api/human_interview", json={"app_id": aid, "notes": "复试通过", "rating": 4}).json()
        assert r_hi["ok"] and r_hi.get("stage") == "decision"
        # 绕过防护:部门在无 HR 提议时直接终签 → 409(两段强制)
        c.post("/api/login", json={"username": "dept", "password": "dept123"})
        assert c.post("/api/decide", json={"app_id": aid, "decision": "offer"}).status_code == 409
        # HR 首签 = 提议
        c.post("/api/login", json={"username": "hr", "password": "hr123"})
        r1 = c.post("/api/decide", json={"app_id": aid, "decision": "offer"}).json()
        assert r1["ok"] and r1.get("stage") == "cosign_pending"
        d1 = c.get(f"/api/app/{aid}").json()
        assert d1["application"]["pending_decision"] == "offer" and d1["application"]["status"] != "done"
        # 职责分离:HR 不能为自己的提议会签 → 403
        assert c.post("/api/decide", json={"app_id": aid, "decision": "offer"}).status_code == 403
        # 用人部门终签 = 结案,且 pending 清空
        c.post("/api/login", json={"username": "dept", "password": "dept123"})
        r2 = c.post("/api/decide", json={"app_id": aid, "decision": "offer"}).json()
        assert r2["ok"] and r2.get("stage") == "final"
        d2 = c.get(f"/api/app/{aid}").json()["application"]
        assert d2["status"] == "done" and not d2["pending_decision"]


def test_inbox(client):
    r = client.get("/api/inbox", params={"user_id": "dep01"}).json()
    assert isinstance(r, list)
