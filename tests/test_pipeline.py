"""阶段1-3 流水线单测(mock):画像/匹配/伪多模态/规划。"""

from src.pipeline import adaptive, matching, planner, profiling, voice
from src.domains import get_competency
from src.schemas import DialogueTurn, InterviewPlan, Probe
from tests.conftest import resume


def test_adaptive_redirect_and_scaffold():
    plan = InterviewPlan(probes=[Probe(dimension="技术能力", intent="讲讲你的数据清洗经历")])
    probe_text = "讲讲你的数据清洗经历"
    off = DialogueTurn(index=1, speaker="candidate", text="我周末喜欢打篮球和爬山,跟工作没关系。")
    assert adaptive.is_off_topic(off, probe_text)                       # 跑题可被识别
    d = adaptive.decide_next(off, "技术能力", probe_text, [], plan)
    assert d["move"] == "redirect"                                      # → 拉回(非死代码)
    # 低参与但**在题**(含"数据清洗"关键词,非跑题)→ 应给脚手架而非拉回
    low = DialogueTurn(index=2, speaker="candidate", text="数据清洗啊,嗯,不太清楚。")
    assert adaptive.detect_engagement(low) == "low"
    assert adaptive.decide_next(low, "技术能力", probe_text, [], plan)["move"] == "scaffold"


def test_parse_resume_extracts(mock_settings):
    p = profiling.parse_resume(resume("c01"), "c01", "李明", mock_settings)
    assert "python" in [s.lower() for s in p.skills] or p.skills
    assert p.documents and p.education
    assert isinstance(p.basic_info, dict) and isinstance(p.achievements, list)


def test_parse_jd_structures(mock_settings, jd_text):
    role = profiling.parse_jd(jd_text, "r1", mock_settings)
    assert role.title and role.must_have
    assert role.work_mode  # 周对齐/日报/混合 被解析


def test_matching_gate(mock_settings, jd_text):
    role = profiling.parse_jd(jd_text, "r1", mock_settings)
    good = profiling.parse_resume(resume("c01"), "c01", "李明", mock_settings)
    bad = profiling.parse_resume("我是厨师,擅长川菜。", "x", "厨师", mock_settings)
    assert matching.match_requirements(role, good, mock_settings).passed_gate is True
    assert matching.match_requirements(role, bad, mock_settings).passed_gate is False


def test_voice_signal():
    vs = voice.analyze_voice(1, "嗯……那个,就是我不太清楚。")
    clear = voice.analyze_voice(2, "我先定位根因,再设计方案并做数据校验,最后复盘。")
    assert vs.fluency < clear.fluency  # 多语气词/停顿 → 流畅度更低


def test_planner_learn_apply_and_complex(mock_settings, jd_text):
    comp = get_competency("job_competency")
    role = profiling.parse_jd(jd_text, "r1", mock_settings)
    prof = profiling.parse_resume(resume("c01"), "c01", "李明", mock_settings)
    plan = planner.build_plan(comp, role, prof, mock_settings)
    kinds = {p.kind for p in plan.probes}
    assert "learn_apply" in kinds          # 学习能力场景题
    assert "complex_scenario" in kinds     # 一题覆盖多维
    assert 20 <= plan.total_minutes <= 60  # 题量/时长规划合理
    # 复杂场景题确实覆盖多个维度
    complex_p = next(p for p in plan.probes if p.kind == "complex_scenario")
    assert complex_p.also_covers
