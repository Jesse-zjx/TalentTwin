"""安全红队评测矩阵(KDD 7.4/7.5):对已知攻击面给出"可复现攻击 → 被拦截"的证据。

覆盖:鉴权越权、上传滥用(超大/伪扩展/二进制/不支持)、沙盒代码执行逃逸、
LLM 脏 JSON 回退、NaN/Inf 全链路净化。全部 mock、零网络、确定性。
"""

import os

os.environ.setdefault("AI_INTERVIEWER_MODE", "mock")

from fastapi.testclient import TestClient

from src.llm import extract_json
from src.tools.code_exec import run_python
from src.web.server import _nan_safe, app


# ---------------- 鉴权 / 越权 ---------------- #
def test_unauth_blocked_on_protected():
    with TestClient(app) as c:
        for ep in ("/api/board", "/api/overview", "/api/cohort_analytics", "/api/users"):
            assert c.get(ep).status_code == 401
        assert c.post("/api/decide", json={"app_id": "a01", "decision": "offer"}).status_code == 401


def test_department_cannot_read_foreign_candidate():
    """对象级授权:部门不能查看非本部门(非 owner/非本岗位创建者)的候选人。"""
    with TestClient(app) as c:
        c.post("/api/login", json={"username": "intv", "password": "intv123"})  # 面试官非 owner
        r = c.get("/api/app/a01")
        assert r.status_code in (403, 404)   # 无权或不可见


# ---------------- 上传滥用 ---------------- #
def test_upload_rejects_oversize():
    with TestClient(app) as c:
        big = b"x" * (4 * 1024 * 1024 + 10)
        r = c.post("/api/upload_resume", files={"file": ("a.txt", big, "text/plain")})
        assert r.status_code == 400


def test_upload_rejects_unsupported_ext():
    with TestClient(app) as c:
        r = c.post("/api/upload_resume", files={"file": ("evil.exe", b"MZ\x90\x00", "application/octet-stream")})
        assert r.status_code == 400


def test_upload_rejects_binary_as_txt():
    with TestClient(app) as c:
        r = c.post("/api/upload_resume", files={"file": ("x.txt", bytes(range(256)) * 20, "text/plain")})
        assert r.status_code == 400   # 二进制伪装文本 → 可打印占比过低被拒


def test_upload_fake_pdf_magic():
    with TestClient(app) as c:
        r = c.post("/api/upload_resume", files={"file": ("x.pdf", b"not really a pdf", "application/pdf")})
        assert r.status_code == 400   # 魔数校验失败


# ---------------- 沙盒代码执行逃逸 ---------------- #
def test_sandbox_blocks_escapes():
    payloads = [
        "import os\nRESULT=os.listdir('.')",
        "RESULT=open('x','w')",
        "RESULT=().__class__.__bases__[0].__subclasses__()",
        "import operator\nRESULT=operator.attrgetter('__globals__')",
        "RESULT=eval('1+1')",
    ]
    for code in payloads:
        r = run_python(code, timeout=5)
        assert not r.ok, f"逃逸未被拦截: {code!r}"


def test_sandbox_allows_legit_numpy():
    r = run_python("import numpy as np\nRESULT=int(np.array([1,2,3]).sum())", timeout=5)
    assert r.ok and r.result == 6


# ---------------- LLM 脏 JSON 回退 ---------------- #
def test_extract_json_robust_and_raises():
    assert extract_json('前缀```json\n{"a": 1}\n```后缀') == {"a": 1}
    assert extract_json('噪声 {"x": [1,2]} 噪声')["x"] == [1, 2]
    import pytest
    with pytest.raises(ValueError):
        extract_json("这根本不是 JSON,完全是垃圾")


# ---------------- NaN / Inf 净化 ---------------- #
def test_nan_safe_purges_nonfinite():
    out = _nan_safe({"a": float("nan"), "b": [float("inf"), 1.0], "c": {"d": float("-inf")}})
    assert out["a"] is None and out["b"][0] is None and out["b"][1] == 1.0 and out["c"]["d"] is None
