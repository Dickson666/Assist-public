"""子进程环境变量的凭证清洗：给"模型驱动的子进程"一份**不带宿主机凭证**的环境。

职责：`agent_tools/command_tools.py`（`command` / `python_run`）与
`agent/task_verify.py`（验收命令）在起子进程前调用 `child_env()` 取环境变量字典。

为什么必须有这一层（2026-11 公开整理时补上）：
`config.py` 的 `load_env()` 把 `.env` 的键灌进 `os.environ`（里面就有
`*_API_KEY` / `GITHUB_TOKEN`），而执行函数此前一律
`env={**os.environ, "PYTHONIOENCODING": "utf-8"}` 原样透传——于是模型写的一行
命令、或它自己写的一段 python，用 `os.environ[...]` 就能读走宿主机上的全部凭证。

口径：**按变量名黑名单剔除**，不是严格白名单。理由：
- 白名单无法穷举（Windows 的 PATH / PATHEXT / COMSPEC / SYSTEMROOT / TEMP，
  POSIX 的 HOME / LANG，外加各构建工具自己的无凭证变量），漏一个就把正常命令
  跑挂，而"跑挂"的代价是模型误判环境；
- 凭证类变量的名字高度收敛（KEY / TOKEN / SECRET / PASSWORD / CREDENTIAL），
  按名字剔除的误杀面小、行为可预测、可单测；
- 名字里带上述敏感词但**确实不敏感**的变量，显式写进 `ALLOW_EXACT` 放行。

`PYTHONIOENCODING=utf-8` 由本模块统一钉死：读取端（工具侧 `encoding="utf-8"`）
与子进程 stdio 必须双侧对齐，否则中文 Windows 上子进程默认按 GBK 写 stdout、
中文观测变乱码、混合编码还会炸 reader 线程（2026-10 编排冒烟实测）。调用方因此
**不再**自己拼 `PYTHONIOENCODING`。

诚实边界（**这不是沙箱**）：本模块只堵"环境变量继承"这一条渠道。子进程照样
能读磁盘上的 `.env` / 凭证文件（路径守卫只约束工具参数与起始 cwd，不约束子进程
内部行为）、照样能出网、照样能写工作区外的路径。真正的隔离需要操作系统级后端，
见 README「安全边界与已知限制」。
"""

from __future__ import annotations

import os

# 变量名里出现任一子串（大小写无关）就整条丢弃。刻意只收"高度指向凭证"的词：
# 像 AUTH 会把 GIT_AUTHOR_NAME / XAUTHORITY 一并误杀，PASS 会误杀 BYPASS 之类，
# 都不收。新增词要同时想清楚"会不会连带砍掉正常命令要用的变量"。
SECRET_NAME_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")

# 名字命中敏感词但**必须放行**的例外（目前为空：列出来是为了让后续新增敏感词时
# 有明确的落点，而不是靠改黑名单里那条判断条件）。写进来的每一条都要有注释说明
# 为什么它不敏感。
ALLOW_EXACT: frozenset[str] = frozenset()


def _is_secret_name(name: str) -> bool:
    """变量名是否指向凭证（命中敏感词且不在显式放行名单里）。"""
    if name in ALLOW_EXACT:
        return False
    upper = name.upper()
    return any(hint in upper for hint in SECRET_NAME_HINTS)


def child_env() -> dict[str, str]:
    """返回给子进程用的环境变量字典：剔除疑似凭证 + 钉死 UTF-8 stdio。

    每次调用都重新读 `os.environ`（而不是模块级缓存）：测试与运行时都可能在中途
    改环境变量，缓存会让"注入一个 FOO_API_KEY 再断言它不外泄"这种验证失真。
    """
    env = {name: value for name, value in os.environ.items() if not _is_secret_name(name)}
    env["PYTHONIOENCODING"] = "utf-8"
    return env
