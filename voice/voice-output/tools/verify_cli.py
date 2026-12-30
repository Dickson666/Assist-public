"""CLI 交互模式验证：用子进程喂 stdin，检查常驻会话行为。

覆盖：
- 模型只加载一次（多次输入不重复加载）
- `:` 命令（:devices / :speaker / :status / :jobs / :log / :config）
- 裸文本合成并打印 wav 路径
- 非法输入不崩进程
- :q 正常退出

    .venv\\Scripts\\python.exe tools\\verify_cli.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  <- ' + detail) if detail and not ok else ''}")


def run_cli(lines: list[str], timeout: int = 900) -> tuple[int, str]:
    env = dict(os.environ)
    env.update(
        {
            "TMP": str(ROOT / "cache" / "tmp"),
            "TEMP": str(ROOT / "cache" / "tmp"),
            "HF_HOME": str(ROOT / "cache" / "hf"),
            "HF_HUB_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    proc = subprocess.run(
        [str(VENV_PY), "-m", "tts_service.cli", "interactive"],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
        env=env,
        timeout=timeout,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def main() -> int:
    print("=" * 72)
    print("CLI 交互模式验证（真实模型，常驻会话）")
    print("=" * 72)

    lines = [
        ":devices",
        ":speaker serena",
        "这是交互模式的第一句验证语音。",
        ":status",
        ":jobs 5",
        ":log 5",
        ":badcommand",
        "",  # 空行应被忽略
        ":speaker nosuchvoice",  # 非法音色不应崩
        ":lang Chinese",
        ":tokens 512",
        "第二句，验证模型不会重复加载。",
        ":q",
    ]
    code, out = run_cli(lines, timeout=900)
    print(out[-3500:] if len(out) > 3500 else out)

    print("-" * 72)
    check("正常退出码 0", code == 0, f"exit={code}")
    check("打印了就绪信息", "服务已就绪" in out)
    check(":devices 列出 9 个音色", "音色 (9)" in out)
    check("切换音色生效", "音色 → serena" in out)
    check("打印了 wav 路径", out.count("→ ") + out.count("-> ") >= 2, f"count={out.count('→ ')}")
    check(":status 输出了队列信息", '"queue_depth"' in out)
    check(":jobs 列出作业", re.search(r"[0-9a-f]{12}\s+done", out) is not None)
    check(":log 输出了日志", "job.queued" in out or "job.done" in out)
    check("未知命令给出提示而非崩溃", "未知命令" in out)
    check("非法音色给出提示而非崩溃", "未知音色" in out)
    check(":tokens 生效", "max_new_tokens → 512" in out)
    # 只数本次会话的实时日志行（前缀 [tts:）；:log 命令回显的 event 名不计入
    live_loading = len(re.findall(r"^\[tts:INFO\] model\.loading", out, re.M))
    check(
        "模型只加载一次（常驻会话不重复加载）",
        live_loading == 1,
        f"实时 model.loading 行数={live_loading}",
    )
    check("退出时释放模型", "service.stopped" in out or "已退出" in out)

    # 一次性模式
    print("\n--- 一次性模式 ---")
    env = dict(os.environ)
    env.update(
        {
            "TMP": str(ROOT / "cache" / "tmp"),
            "TEMP": str(ROOT / "cache" / "tmp"),
            "HF_HOME": str(ROOT / "cache" / "hf"),
            "HF_HUB_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    out_file = ROOT / "outputs" / "service" / "cli-oneshot.wav"
    proc = subprocess.run(
        [
            str(VENV_PY),
            "-m",
            "tts_service.cli",
            "say",
            "一次性模式验证语音。",
            "-o",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
        env=env,
        timeout=900,
    )
    stdout = proc.stdout or ""
    print(stdout.strip()[-500:])
    check("一次性模式退出码 0", proc.returncode == 0, f"exit={proc.returncode}")
    check("打印了输出路径", str(out_file) in stdout)
    check("文件已生成", out_file.is_file() and out_file.stat().st_size > 10000,
          f"exists={out_file.is_file()}")

    print("\n" + "=" * 72)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    for name in FAIL:
        print(f"  失败: {name}")
    print("=" * 72)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
