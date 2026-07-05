"""文档数字一致性校验:从代码/数据算出关键数字,核对 README/REPORT 是否一致。

防"手写数字漂移"(评委复现时数字对不上 → 失信)。被 tests/test_docs.py 守护,亦可单独跑:
  python scripts/check_docs.py     # 退出码 0=一致,非 0=有漂移
"""

import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def computed_numbers() -> dict:
    """从代码/数据算出"事实数字"。"""
    import pandas as pd
    from src.pipeline import analytics
    n_tests = 0
    for f in glob.glob(os.path.join(ROOT, "tests", "*.py")):
        n_tests += len(re.findall(r"^\s*def test_", open(f, encoding="utf-8").read(), re.M))
    ref = analytics.calibrate_hiring_reference(pd.read_csv(os.path.join(ROOT, "data", "cohort_history.csv")))
    return {
        "n_tests": n_tests,
        "calib_n": ref["n"],
        "pass_threshold": round(ref["pass_threshold"], 1),
        "validity_r": round(ref["validity_correlation"], 3),
    }


def _read(name: str) -> str:
    return open(os.path.join(ROOT, name), encoding="utf-8").read()


def check() -> list:
    nums = computed_numbers()
    # README 必须在仓库根;其余补充文档可能被移到 docs/ 或不入库,存在才检索
    candidates = ("README.md", "REPORT.md", "guide.md",
                  "docs/REPORT.md", "docs/guide.md")
    docs = {name: _read(name) for name in candidates
            if os.path.exists(os.path.join(ROOT, name))}
    readme = docs.get("README.md", "")
    both = "\n".join(docs.values())
    thr = str(nums["pass_threshold"])
    issues = []
    # 测试数:README 必须出现
    if str(nums["n_tests"]) not in readme:
        issues.append(f"README 未出现实际测试数 {nums['n_tests']}")
    # 校准关键数字:三份文档至少其一出现
    for key, tok in (("calib_n", str(nums["calib_n"])),
                     ("pass_threshold", thr),
                     ("validity_r", str(nums["validity_r"]))):
        if tok not in both:
            issues.append(f"文档缺少 {key}={tok}(可能数字漂移)")
    # 反漂移:任何文档里写成「阈值/通过线 = 其它数字」都要报错(防 guide.md 那类局部漂移)
    for name, text in docs.items():
        for m in re.finditer(r"(?:阈值|通过线|通过阈值)\s*[:=]?\s*\**\s*(\d+\.\d+)", text):
            if m.group(1) != thr:
                issues.append(f"{name} 出现阈值 {m.group(1)},与事实值 {thr} 不一致")
    return issues


def main() -> int:
    nums = computed_numbers()
    print("事实数字:", nums)
    issues = check()
    if issues:
        print("✗ 文档不一致:")
        for i in issues:
            print("  -", i)
        return 1
    print("✓ 文档数字与代码/数据一致")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(main())
