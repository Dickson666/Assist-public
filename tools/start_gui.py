"""跨平台 GUI 启动器（Windows / macOS / Linux 通用）。

等价于 `tools/start_gui.sh`，但用 Python 写以便两个平台都不必改代码：
  - 后端：uvicorn 起 `webapp.backend.app.main:app`
  - 前端：`npm run dev`（webapp/frontend，需要已安装依赖）
端口可用环境变量覆盖：GUI_BACKEND_PORT（默认 8877）、GUI_FRONTEND_PORT（默认 5173）。
只想要内置的单页 GUI（无需 npm）时，直接用 `python -m web.server`。

设计要点：
- **只做进程管家**，不 import 后端代码。这样 npm 缺失、依赖没装、端口被占等
  问题都以子进程自身输出的形式呈现，本脚本不会因缺依赖而崩在 import 阶段；
- 前端通过 `VITE_API_URL` / `VITE_WS_URL` 两个环境变量获知后端地址（权限在后端，
  前端不硬编码端口），因此改后端端口只需改一个环境变量；
- 退出时统一 terminate 两个子进程：Ctrl-C 只送到本进程，子进程不会自己收到，
  不显式转发就会留下占用端口的孤儿进程。

注意：本脚本启动的是 `webapp/`（FastAPI + Vite），与 `web/server.py` 那条
标准库单页路径互不相干，两者端口也不一样（8877/5173 对 8765）。
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

# 以本文件位置反推仓库根：脚本可能从任意工作目录被调用，不能用相对路径。
ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "webapp" / "frontend"


def _npm_command() -> str | None:
    """npm 的可执行名：Windows 上是 npm.cmd。"""
    # Windows 上 npm 实际是 npm.cmd 批处理，`shutil.which("npm")` 在部分环境下
    # 找不到它，所以先试 npm.cmd；找不到就返回 None 让调用方降级成"只起后端"。
    for name in (("npm.cmd", "npm") if os.name == "nt" else ("npm",)):
        found = shutil.which(name)
        if found:
            return found
    return None


def main() -> int:
    """起后端（必需）与前端（可选），阻塞到子进程结束；返回进程退出码 0。"""
    backend_port = os.environ.get("GUI_BACKEND_PORT", "8877")
    frontend_port = os.environ.get("GUI_FRONTEND_PORT", "5173")

    # PYTHONPATH 显式指向仓库根：uvicorn 的 `webapp.backend.app.main:app` 是
    # 包路径导入，子进程若不继承到根的搜索路径就会 ModuleNotFoundError。
    backend_env = dict(os.environ)
    backend_env["PYTHONPATH"] = str(ROOT_DIR)
    print(f"启动后端：http://127.0.0.1:{backend_port}")
    backend = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "webapp.backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            backend_port,
        ],
        cwd=str(ROOT_DIR),
        env=backend_env,
    )

    frontend: subprocess.Popen | None = None
    npm = _npm_command()
    # 前端是"有则起"：缺 npm 或缺 frontend 目录都只提示、不失败——后端的
    # 静态接口仍可用，开发者也常只想调后端。
    if npm and FRONTEND_DIR.is_dir():
        frontend_env = dict(os.environ)
        # 前端从这两个变量拼 API / WebSocket 地址；ws 的路径前缀 /ws/chat 也
        # 在这里给出，前端只负责拼 conversation_id。
        frontend_env["VITE_API_URL"] = f"http://127.0.0.1:{backend_port}"
        frontend_env["VITE_WS_URL"] = f"ws://127.0.0.1:{backend_port}/ws/chat"
        print(f"启动前端：http://127.0.0.1:{frontend_port}")
        frontend = subprocess.Popen(
            [
                npm,
                "run",
                "dev",
                # `--` 之后的参数转交给底层的 vite；--strictPort 让端口被占时
                # 直接失败而不是静默换端口（否则前端会连到一个没人知道的地址）。
                "--",
                "--host",
                "127.0.0.1",
                "--port",
                frontend_port,
                "--strictPort",
            ],
            cwd=str(FRONTEND_DIR),
            env=frontend_env,
        )
    else:
        print("未找到 npm 或前端目录，仅启动后端（内置 GUI 可用 `python -m web.server`）。")

    processes = [p for p in (backend, frontend) if p is not None]

    def shutdown(*_args: object) -> None:
        """信号处理器：terminate 仍在跑的子进程（已经退出的跳过，避免误伤同 pid）。"""
        for process in processes:
            if process.poll() is None:
                process.terminate()

    # 注册 SIGINT/SIGTERM：两个平台的行为差异（Windows 无 SIGTERM 语义、
    # 非主线程注册会抛 ValueError）在这里忽略即可——注册不上也只是少了优雅退出。
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, shutdown)
        except (ValueError, OSError):  # pragma: no cover - 平台差异
            pass

    try:
        # 逐个 wait：等的是第一个退出的子进程（任一端挂掉就认为开发会话结束），
        # 之后由 shutdown/KeyboardInterrupt 收起另一个，不留下孤儿进程。
        for process in processes:
            process.wait()
    except KeyboardInterrupt:  # pragma: no cover - 交互式中断
        shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
