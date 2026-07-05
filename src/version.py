"""版本 / 构建标识:版本号 + 启动时间戳 + 代码内容哈希(无 git 也能唯一标识一次部署)。

用于页面页脚与 `/api/health`:每次代码更新后版本标识随之变化,便于确认线上跑的是哪一版。
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime
from typing import Any, Dict, Optional

VERSION = "1.0"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_CACHE: Dict[str, Any] = {}


def _code_hash(root: str) -> str:
    """对 src/*.py 与 web 静态资源做内容哈希(代码一变,哈希就变)。"""
    h = hashlib.sha256()
    for sub in ("src",):
        for base, _dirs, files in os.walk(os.path.join(root, sub)):
            if "__pycache__" in base:
                continue
            for f in sorted(files):
                if f.endswith((".py", ".html", ".js", ".css")):
                    try:
                        with open(os.path.join(base, f), "rb") as fh:
                            h.update(fh.read())
                    except OSError:
                        pass
    return h.hexdigest()[:10]


def build_info(root: Optional[str] = None) -> Dict[str, Any]:
    """构建标识(进程内缓存:启动时间固定;代码哈希在进程生命周期内不变,reload 重启后刷新)。"""
    if not _CACHE:
        r = root or ROOT
        _CACHE.update({
            "version": VERSION,
            "code_hash": _code_hash(r),
            "built_at": datetime.now().isoformat(timespec="seconds"),
        })
    return dict(_CACHE)


def build_label() -> str:
    b = build_info()
    return f"v{b['version']} · build {b['code_hash']} · {b['built_at']}"
