"""数据分析:确定性参考 + execute_python 交叉核验(7.3)。"""

import os

import pandas as pd

from src.pipeline import analytics
from src.pipeline.data_analyst import DataAnalyst
from tests.conftest import DATA


def test_calibrate_reference():
    df = pd.read_csv(os.path.join(DATA, "cohort_history.csv"))
    ref = analytics.calibrate_hiring_reference(df)
    assert ref["pass_threshold"] == 70.2          # 统一历史源(gen_dataset 确定性生成,n=80)
    assert ref["validity_correlation"] > 0.6      # 面试分↔入职评分正效度
    assert ref["n"] == 80


def test_data_analyst_cross_verify(mock_settings):
    da = DataAnalyst(mock_settings)
    cal = da.calibrate_hiring(os.path.join(DATA, "cohort_history.csv"))
    assert cal.pass_threshold == 70.2
    assert cal.verified is True and cal.source == "tool"
    assert cal.tool_exec is not None and cal.tool_exec.ok


def test_cohort_fairness(mock_settings):
    da = DataAnalyst(mock_settings)
    co = da.analyze_cohort([{"candidate_id": "a", "total": 90, "group": "A"},
                            {"candidate_id": "b", "total": 60, "group": "B"}],
                           pass_threshold=70.0)
    assert co.verified is True
    assert co.ranking[0]["candidate_id"] == "a"
    assert "impact_ratio" in co.fairness
