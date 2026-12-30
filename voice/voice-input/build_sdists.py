# -*- coding: utf-8 -*-
"""build_sdists.py —— 一次性工具：本地构建 4 个 sdist 为 wheel（用完即删）。

流程：解压 tar.gz -> 在解压目录里以**主进程子调用**（PYTHONPATH 继承，shim 生效）
运行 `python setup.py bdist_wheel` -> 把产出的 wheel 汇总到 voice/wheels/。
setuptools 的 bdist_wheel 会在包目录下建 build/dist（工作区内、普通目录），
不再触碰 0o700 临时目录，因此构建与清理都能正常完成。
"""

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SDISTS = ROOT / "sdists"
BUILD = ROOT / "build"
WHEELS = ROOT / "wheels"


def build_one(gz: Path) -> None:
    out = BUILD / gz.name[: -len(".tar.gz")]
    out.mkdir(parents=True, exist_ok=True)
    print(f"=== 解压 {gz.name} ===")
    with tarfile.open(gz) as tf:
        tf.extractall(out, filter="data")
    inner = next(p for p in out.iterdir() if p.is_dir())  # sdist 只有一个顶层目录
    print(f"=== 构建 {inner.name} ===")
    # 老包 setup.py 直接 import distutils（Py3.12 已移除）。先 import setuptools
    # 触发其 distutils 兼容钩子，再用 runpy 执行 setup.py，等价于
    # `python setup.py bdist_wheel`，但兼容钩子已生效。
    runner = (
        "import setuptools, sys, runpy; "
        "sys.argv = ['setup.py'] + sys.argv[1:]; "
        "runpy.run_path('setup.py', run_name='__main__')"
    )
    # 不捕获输出（stdio: inherit），构建日志直接透传，便于失败时定位
    result = subprocess.run([sys.executable, "-c", runner, "bdist_wheel"], cwd=inner)
    if result.returncode != 0:
        raise RuntimeError(f"{gz.name} 构建失败 (exit {result.returncode})")
    for whl in (inner / "dist").glob("*.whl"):
        shutil.copy2(whl, WHEELS / whl.name)
        print(f"  wheel -> {WHEELS / whl.name}")


def main() -> None:
    WHEELS.mkdir(exist_ok=True)
    for gz in sorted(SDISTS.glob("*.tar.gz")):
        build_one(gz)
    print("\n=== wheel 汇总 ===")
    for whl in sorted(WHEELS.glob("*.whl")):
        print(f"  {whl.name}")


if __name__ == "__main__":
    main()
