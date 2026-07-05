"""轻量 JSON 持久化:让招聘工作流(需求/简历流转单/候选人材料)重启不丢。

低部署门槛(KDD 7.6):无需数据库,状态落 JSON 文件;mock/真实模式通用。
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Optional


class JsonStore:
    def __init__(self, path: Optional[str]):
        self.path = path

    def load(self) -> Dict[str, Any]:
        if not self.path or not os.path.exists(self.path):
            return {}
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:  # noqa: BLE001 —— 损坏:隔离保留,绝不静默覆盖
            quarantine = self.path + ".corrupt"
            try:
                os.replace(self.path, quarantine)
                print(f"[store] 状态文件损坏,已隔离到 {quarantine}:{exc}")
            except Exception:  # noqa: BLE001
                print(f"[store] 状态文件损坏且无法隔离:{exc}")
            return {}

    def save(self, data: Dict[str, Any]) -> None:
        if not self.path:
            return
        d = os.path.dirname(os.path.abspath(self.path)) or "."
        os.makedirs(d, exist_ok=True)
        # 唯一临时文件 + 原子替换:避免多写者共用 .tmp 造成撕裂写
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".store_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
