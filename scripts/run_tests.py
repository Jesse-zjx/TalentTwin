"""跑 pytest(禁用环境里损坏的第三方插件,固定 mock 模式)。"""

import os
import sys

os.environ.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
os.environ.setdefault("AI_INTERVIEWER_MODE", "mock")

import pytest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.exit(pytest.main(["-q", os.path.join(ROOT, "tests")]))
