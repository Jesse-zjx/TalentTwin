"""启动 Web 服务(看板 + 简历流转 + 候选人门户)。

  python scripts/run_server.py                       # http://127.0.0.1:8080
  RELOAD=1 python scripts/run_server.py               # 开发:改码即热加载
  PORT=80 python scripts/run_server.py                # 自定义端口
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("REPO_ROOT", ROOT)

import uvicorn  # noqa: E402


def _truthy(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8080"))
    reload = _truthy("RELOAD")   # 自动部署:监听 src/ 变更热加载(Claude Code 改码即生效)
    uvicorn.run("src.web.server:app", host=host, port=port, reload=reload,
                reload_dirs=[os.path.join(ROOT, "src")] if reload else None)
