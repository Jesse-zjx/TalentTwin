"""沙盒 tools/code_exec 安全性与功能(execute_python — 7.3 工具核心)。"""

import os
import tempfile

from src.tools.code_exec import run_python, static_check


def test_normal_numpy():
    r = run_python("import numpy as np\nRESULT={'m': float(np.mean([1,2,3,4]))}")
    assert r.ok and r.result == {"m": 2.5}


def test_inject_and_csv():
    r = run_python("RESULT={'v': K*2}", inject={"K": 21})
    assert r.ok and r.result == {"v": 42}


def test_block_os_import():
    assert run_python("import os\nRESULT=1").ok is False


def test_block_eval_open_dunder():
    assert run_python("RESULT=eval('1+1')").ok is False
    assert run_python("RESULT=open('x','w')").ok is False
    assert run_python("RESULT=(1).__class__.__bases__").ok is False


def test_timeout():
    r = run_python("while True:\n    pass", timeout=3)
    assert r.ok is False and r.timed_out


def test_runtime_error():
    r = run_python("RESULT=1/0")
    assert r.ok is False and "ZeroDivisionError" in r.error


def test_static_check_clean():
    assert static_check("import pandas as pd\nRESULT=1") is None
