# -*- coding: utf-8 -*-
"""fetch_sdists.py —— 从清华镜像直接下载 4 个只有 sdist 的包（生成 wheels/ 用）。

为什么不用 pip download：pip 对 sdist 提取元数据要在隔离构建子进程里跑 PEP 517
后端，而那个子进程的 PYTHONPATH 会被 pyproject_hooks 覆盖，本目录的 sitecustomize
补丁不生效，`--target` 安装下会写不进去。直接按文件 URL 下载可绕开这一步。
"""

import html
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent / "sdists"
BASE = "https://pypi.tuna.tsinghua.edu.cn/simple/{}/"

# 包名 -> 期望的 sdist 文件名模式（antlr4 需要钉在 hydra-core 要求的 4.9.*）
WANT = {
    "jieba": r"/jieba-[\d.]+\.tar\.gz$",
    "oss2": r"/oss2-[\d.]+\.tar\.gz$",
    "crcmod": r"/crcmod-[\d.]+\.tar\.gz$",
    "antlr4-python3-runtime": r"/antlr4-python3-runtime-4\.9\.3\.tar\.gz$",
}


def fetch(name: str, pattern: str) -> Path:
    req = urllib.request.Request(BASE.format(name), headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    hrefs = [html.unescape(h).split("#", 1)[0] for h in re.findall(r'href="([^"]+)"', page)]
    matches = [h for h in hrefs if re.search(pattern, h)]
    if not matches:
        raise RuntimeError(f"{name}: 镜像页面上没找到匹配 {pattern} 的文件")

    def ver_key(href: str):
        # 文件名形如 "jieba-0.42.1.tar.gz"，取版本号转成整数元组做降序排序
        fname = href.rsplit("/", 1)[-1][:-len(".tar.gz")]
        ver = fname[len(name) + 1:]
        return tuple(int(x) for x in ver.split("."))

    url = urllib.parse.urljoin(BASE.format(name), max(matches, key=ver_key))
    fname = url.rsplit("/", 1)[-1]
    dest = DEST / fname
    print(f"[{name}] {url}")
    urllib.request.urlretrieve(url, dest)  # 直接落盘到工作区，不经过任何临时目录
    print(f"  -> {dest.name}  {dest.stat().st_size:,} B")
    return dest


def main() -> None:
    DEST.mkdir(exist_ok=True)
    for name, pattern in WANT.items():
        fetch(name, pattern)
    print("全部 sdist 下载完成")


if __name__ == "__main__":
    sys.exit(main())
