"""多岗位注册表测试(离线):岗位↔JD↔沙盒绑定齐全且自洽。"""

import os

from src.config import load_settings
from src.roles import ROLES, apply_role_sandbox, get_role, list_roles


def test_registry_nonempty_and_jd_files_exist():
    roles = list_roles()
    assert len(roles) >= 5
    for r in roles:
        assert os.path.isfile(r.jd_path()), f"{r.role_id} 缺 JD 文件"
        assert r.load_jd().strip(), f"{r.role_id} JD 为空"


def test_sandbox_bindings_consistent():
    for r in ROLES.values():
        assert r.sandbox_method in ("mock", "sim", "real", "real_data", "gdpevo")
        if r.sandbox_method == "real_data":
            assert r.dataset and not r.sop      # real_data 绑 dataset
        if r.sandbox_method == "real":
            assert r.sop and not r.dataset      # real 绑 sop
        if r.sandbox_method == "gdpevo":
            assert r.dataset and not r.sop      # gdpevo 用 dataset 字段承载任务名


def test_gdpevo_role_binding_sets_task():
    s = load_settings()
    apply_role_sandbox(s, get_role("erp_fin_ops"))
    assert s.sandbox_method == "gdpevo" and getattr(s, "gdpevo_task", "") == "erp_expense_close"


def test_apply_role_sandbox_sets_settings():
    s = load_settings()
    apply_role_sandbox(s, get_role("biostatistician"))
    assert s.sandbox_method == "real_data" and s.job_bench_dataset == "framingham"
    apply_role_sandbox(s, get_role("accountant_auditor"))
    assert s.sandbox_method == "real_data" and s.job_bench_dataset == "accounting"
    apply_role_sandbox(s, get_role("kyb_compliance"))
    assert s.sandbox_method == "real" and s.sop_bench_name == "know_your_business"


def test_bench_backed_roles_cover_multiple_domains():
    sources = {r.source for r in ROLES.values()}
    assert {"Job-Bench", "SOP-Bench"}.issubset(sources)   # 多来源→多岗位泛化
