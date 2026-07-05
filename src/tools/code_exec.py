"""安全沙盒：执行(LLM 生成的)数据分析 Python 代码。

这是"数据分析贯穿全程"能力的载体(framework §B/跨候选人分析)：让 agent
**真写 Python 真跑**，结果再与确定性参考交叉核验。

威胁模型与防护(多层防御，Windows 无容器下的尽力而为)
------------------------------------------------------------------
1. **AST 静态越权检查**(`static_check`)：执行前拒绝危险代码 ——
   - 仅允许数据分析相关模块(pandas/numpy/scipy/math/...)；
   - 禁止 os/sys/subprocess/socket/shutil 等系统模块；
   - 禁止 eval/exec/compile/open/__import__/input 等动态执行/IO；
   - 禁止 dunder 属性访问(挡 `__globals__`/`__subclasses__` 逃逸)。
2. **子进程隔离**：在独立 Python 进程中运行，崩溃/死循环不影响主程序。
3. **受限 builtins**：exec 命名空间剥离 open/eval/exec，`__import__` 走白名单守卫，
   `getattr` 拦截 dunder —— 作为 AST 检查的运行时兜底。
4. **超时强杀**：超过 `timeout` 即终止子进程。
5. **隔离工作目录**：临时目录中运行，结束清理。

注：内存上限在 Windows 上非硬隔离(无 cgroups/job object)，此处不承诺；
   生产部署建议容器 + cgroup。该实现面向"可信但可能写错"的 LLM 分析代码。
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from typing import List, Optional

from ..schemas import CodeExecResult

# 数据分析白名单(模块根名)。移除 operator/functools:
# operator.attrgetter("__class__.__base__.__subclasses__")(()) 能在 C 层解析点号 dunder,
# 绕过 AST 检查与 getattr 守卫 → 触达 subprocess。本沙盒面向"可信但可能写错"的 LLM 分析代码,
# 对**不可信**代码必须叠加 OS 级隔离(容器 --network none / 只读 FS / 降权)。
ALLOWED_MODULES = {
    "pandas", "numpy", "scipy", "math", "statistics", "json", "re",
    "itertools", "collections", "decimal", "fractions",
    "datetime", "heapq", "bisect", "random", "typing",
}

# 直接调用即拒绝的内建名
_BANNED_CALLS = {
    "eval", "exec", "compile", "open", "input", "__import__", "breakpoint",
    "globals", "locals", "vars", "exit", "quit", "memoryview",
}
# 危险方法名(挡 os.system / x.popen / 文件删除 / 属性遍历逃逸等)
_BANNED_ATTRS = {
    "system", "popen", "spawn", "fork", "remove", "rmdir", "unlink",
    "rename", "chmod", "kill", "startfile",
    "attrgetter", "methodcaller", "itemgetter",  # operator 已移除,双保险
    "__subclasses__", "__bases__", "__mro__", "__globals__", "__builtins__",
}
# 直接引用即拒绝的名称
_BANNED_NAMES = {"__import__", "eval", "exec", "compile", "open"}


def static_check(code: str) -> Optional[str]:
    """AST 静态越权检查。返回 None 表示通过，否则返回拒绝原因。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"语法错误: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    return f"禁止导入模块: {alias.name}(不在分析白名单内)"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_MODULES:
                return f"禁止从模块导入: {node.module}"
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _BANNED_CALLS:
                return f"禁止调用内建: {func.id}"
            if isinstance(func, ast.Attribute) and func.attr in _BANNED_ATTRS:
                return f"禁止调用方法: .{func.attr}()"
        elif isinstance(node, ast.Attribute):
            if isinstance(node.attr, str) and node.attr.startswith("__") and node.attr.endswith("__"):
                return f"禁止访问 dunder 属性: .{node.attr}"
        elif isinstance(node, ast.Name):
            if node.id in _BANNED_NAMES:
                return f"禁止引用名称: {node.id}"
    return None


# 子进程内运行的 harness：受限 builtins + 守卫 __import__/getattr + RESULT 协议
_HARNESS = r'''
import json, sys, io, traceback, builtins as _b

_cfg = json.load(open("_cfg.json", encoding="utf-8"))
MARKER = _cfg["marker"]
ALLOW = set(_cfg["allow"])

with open("_user_code.py", encoding="utf-8") as _f:
    _code = _f.read()

_real_import = _b.__import__
def _guarded_import(name, *a, **k):
    root = (name or "").split(".")[0]
    if root not in ALLOW:
        raise ImportError("模块 %s 不在沙盒白名单内" % root)
    return _real_import(name, *a, **k)

_real_getattr = _b.getattr
def _guarded_getattr(o, name, *d):
    if isinstance(name, str) and name.startswith("__") and name.endswith("__"):
        raise AttributeError("禁止访问 dunder 属性: %s" % name)
    return _real_getattr(o, name, *d)

_SAFE = [
    "abs","min","max","sum","len","range","enumerate","zip","map","filter",
    "sorted","round","print","repr","str","int","float","bool","complex",
    "list","dict","set","tuple","frozenset","isinstance","issubclass","type",
    "hasattr","iter","next","reversed","any","all","divmod","pow","format",
    "chr","ord","bin","hex","oct","slice","object","property","staticmethod",
    "classmethod","super","Exception","BaseException","ValueError","KeyError",
    "IndexError","TypeError","ZeroDivisionError","ArithmeticError","RuntimeError",
    "StopIteration","AttributeError","NotImplementedError","OverflowError",
    "FloatingPointError","AssertionError","NameError","LookupError","abs",
]
_safe_builtins = {n: getattr(_b, n) for n in _SAFE if hasattr(_b, n)}
_safe_builtins["__import__"] = _guarded_import
_safe_builtins["getattr"] = _guarded_getattr
_safe_builtins["__build_class__"] = getattr(_b, "__build_class__")  # 允许定义函数/类

_g = {"__builtins__": _safe_builtins, "DATA_PATH": _cfg.get("data_path"), "__name__": "__sandbox__"}
for _k, _v in (_cfg.get("inject") or {}).items():
    _g[_k] = _v

_buf = io.StringIO()
_old = sys.stdout
sys.stdout = _buf
_err = None
try:
    exec(compile(_code, "<sandbox>", "exec"), _g)
except BaseException:
    _err = traceback.format_exc()
finally:
    sys.stdout = _old

_res = _g.get("RESULT", None)
try:
    _payload = json.dumps({"stdout": _buf.getvalue(), "error": _err, "result": _res}, default=str)
except Exception as _e:  # 结果不可序列化
    _payload = json.dumps({"stdout": _buf.getvalue(),
                           "error": (_err or "") + "\n结果无法 JSON 序列化: %s" % _e,
                           "result": None})
sys.stdout.write(MARKER)
sys.stdout.write(_payload)
sys.stdout.flush()
'''


def run_python(
    code: str,
    *,
    data_path: Optional[str] = None,
    timeout: float = 20.0,
    extra_modules: Optional[List[str]] = None,
    inject: Optional[dict] = None,
) -> CodeExecResult:
    """在沙盒中执行数据分析代码。

    约定：代码把最终(JSON 可序列化的)结果赋给变量 ``RESULT``；可用注入的
    ``DATA_PATH`` 读取数据(如 ``pd.read_csv(DATA_PATH)``)。

    参数
    ----
    code         : 待执行的 Python 源码。
    data_path    : 若给定，会被复制进沙盒并以 ``DATA_PATH`` 暴露给代码。
    timeout      : 墙钟超时(秒)，超时强杀。
    extra_modules: 额外允许导入的模块根名(默认在 ALLOWED_MODULES 基础上)。
    inject       : 额外注入到命名空间的简单(JSON 可序列化)变量，如阈值参数。
    """
    allow = set(ALLOWED_MODULES)
    if extra_modules:
        allow |= set(extra_modules)

    # 1) 静态越权检查
    reason = static_check(code)
    if reason is not None:
        return CodeExecResult(ok=False, error=f"[静态检查拒绝] {reason}", code=code)

    # 2) 准备隔离工作目录
    sandbox_dir = tempfile.mkdtemp(prefix="aiv_sandbox_")
    marker = f"<<<RESULT::{uuid.uuid4().hex}>>>"
    t0 = time.time()
    try:
        injected_data_path = None
        if data_path is not None:
            if not os.path.exists(data_path):
                return CodeExecResult(ok=False, error=f"数据文件不存在: {data_path}", code=code)
            dst = os.path.join(sandbox_dir, "data" + os.path.splitext(data_path)[1])
            shutil.copyfile(data_path, dst)
            injected_data_path = os.path.abspath(dst)

        with open(os.path.join(sandbox_dir, "_user_code.py"), "w", encoding="utf-8") as f:
            f.write(code)
        with open(os.path.join(sandbox_dir, "_harness.py"), "w", encoding="utf-8") as f:
            f.write(_HARNESS)
        with open(os.path.join(sandbox_dir, "_cfg.json"), "w", encoding="utf-8") as f:
            json.dump({"marker": marker, "allow": sorted(allow),
                       "data_path": injected_data_path, "inject": inject or {}}, f)

        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),  # Windows 上 numpy 需要
            "PYTHONHASHSEED": "0",
        }

        # 3) 子进程隔离执行 + 超时
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "_harness.py"],
                cwd=sandbox_dir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return CodeExecResult(
                ok=False, timed_out=True,
                error=f"执行超时(>{timeout}s)",
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                duration_sec=round(time.time() - t0, 3), code=code,
            )

        dur = round(time.time() - t0, 3)
        raw = proc.stdout or ""
        if marker not in raw:
            # 没拿到结果协议 —— 进程多半在导入/启动阶段就崩了
            return CodeExecResult(
                ok=False,
                error=(proc.stderr or "未产出 RESULT 标记").strip()[:2000],
                stdout=raw[:2000], duration_sec=dur, code=code,
            )
        pre, _, payload_str = raw.partition(marker)
        try:
            payload = json.loads(payload_str)
        except json.JSONDecodeError as exc:
            return CodeExecResult(ok=False, error=f"结果反序列化失败: {exc}",
                                  stdout=pre, stderr=proc.stderr or "", duration_sec=dur, code=code)

        user_err = payload.get("error")
        return CodeExecResult(
            ok=user_err is None,
            result=payload.get("result"),
            stdout=payload.get("stdout", ""),
            stderr=proc.stderr or "",
            error=(user_err or "").strip()[:2000],
            duration_sec=dur,
            code=code,
        )
    finally:
        shutil.rmtree(sandbox_dir, ignore_errors=True)
