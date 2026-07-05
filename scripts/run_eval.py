"""评测:朴素 baseline 对照 + 消融矩阵 + 对抗失败案例(KDD 7.4)。"""

import os
import sys

# Windows GBK 控制台下 ✓/✗ 等字符会触发 UnicodeEncodeError → 强制 UTF-8 输出,避免非零退出
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.eval import harness  # noqa: E402

if __name__ == "__main__":
    harness.print_report(ROOT)
