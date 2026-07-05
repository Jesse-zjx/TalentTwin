"""文档一致性守护:README/REPORT 的关键数字必须与代码/数据一致(防手写漂移)。"""

import os

os.environ.setdefault("AI_INTERVIEWER_MODE", "mock")

import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.check_docs import check, computed_numbers


def test_doc_numbers_consistent():
    issues = check()
    assert issues == [], "文档数字漂移:\n" + "\n".join(issues)


def test_computed_numbers_sane():
    n = computed_numbers()
    assert n["n_tests"] >= 60 and n["calib_n"] == 80 and 60 <= n["pass_threshold"] <= 80
