"""JobResQA 简历源适配测试(离线,用临时 TSV,不依赖真实数据集)。"""

import os

from src.config import load_settings
from src.data_sources.jobresqa import (as_candidate_and_jd, fill_resume_with_name,
                                        load_jobresqa, unique_resumes)

_COLS = ["example_id", "resume_id", "resume", "jd_id", "jd", "question",
         "short_answer", "explanation", "notes", "complexity_level", "language"]


def _write_tsv(path):
    rows = [
        ["e1", "r1", "[NAME] is a Senior Associate at [COMPANY].", "j1", "Job Title: Outreach Agent",
         "What is the current role?", "Senior Associate", "n/a", "note", "Basic", "en"],
        ["e2", "r1", "[NAME] is a Senior Associate at [COMPANY].", "j1", "Job Title: Outreach Agent",
         "Which company?", "Acme Corp", "n/a", "note", "Intermediate", "en"],
        ["e3", "r2", "[NAME] worked as a Data Engineer for 3 years.", "j2", "Job Title: Data Lead",
         "What is the profession?", "Data Engineer", "n/a", "note", "Complex", "en"],
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(_COLS) + "\n")
        for r in rows:
            f.write("\t".join(r) + "\n")


def _settings(tmp_path):
    s = load_settings()
    s.jobresqa_path = str(tmp_path)
    s.jobresqa_lang = "en"
    return s


def test_missing_dataset_returns_none(tmp_path):
    s = _settings(tmp_path)          # 目录里没有 tsv
    assert load_jobresqa(s) is None


def test_load_and_fields(tmp_path):
    _write_tsv(os.path.join(str(tmp_path), "jobresqa.en.tsv"))
    recs = load_jobresqa(_settings(tmp_path))
    assert recs and len(recs) == 3
    assert recs[0].short_answer == "Senior Associate"
    assert recs[0].complexity_level == "Basic"


def test_limit_and_unique_resumes(tmp_path):
    _write_tsv(os.path.join(str(tmp_path), "jobresqa.en.tsv"))
    recs = load_jobresqa(_settings(tmp_path))
    assert len(load_jobresqa(_settings(tmp_path), limit=2)) == 2
    uniq = unique_resumes(recs)
    assert len(uniq) == 2 and {r.resume_id for r in uniq} == {"r1", "r2"}


def test_placeholder_fill(tmp_path):
    _write_tsv(os.path.join(str(tmp_path), "jobresqa.en.tsv"))
    recs = load_jobresqa(_settings(tmp_path))
    resume, jd = as_candidate_and_jd(recs[0], seed=0)
    assert "[NAME]" not in resume and "[COMPANY]" not in resume
    assert "Senior Associate" in resume and "Outreach Agent" in jd


def test_fill_resume_with_name_only_name_varies(tmp_path):
    """姓名替换公平性探针的前提:换名后除姓名外内容完全一致(其余占位符中性且不含名)。"""
    _write_tsv(os.path.join(str(tmp_path), "jobresqa.en.tsv"))
    rec = load_jobresqa(_settings(tmp_path))[0]
    a = fill_resume_with_name(rec, "James Miller")
    b = fill_resume_with_name(rec, "Wei Chen")
    assert "James Miller" in a and "Wei Chen" in b and "[NAME]" not in a
    # 除姓名 token 外两版应一致
    assert a.replace("James Miller", "X") == b.replace("Wei Chen", "X")
