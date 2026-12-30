"""扫描受跟踪文本文件里的**机器绝对路径与个人标识**（公开整理的防回归检查）。

为什么需要它
------------
本仓硬约束是「不提交机器绝对路径」（见 `AGENTS.md` §三、`config.py` 头部说明），但
公开整理前的自查实测发现：受跟踪文件里仍会留着作者的个人仓库名（工具文案里会进每个
用户的模型可见 schema）与真实用户名/机器目录（`voice/voice-input/*.md` 十余处）。
靠人眼看不住这类泄漏——它们散落在中文文档的表格、PowerShell 片段与 docstring 示例里。

三条规则（`scan_text` 的单一实现，`--paths` 只缩小范围、不改变判定）
--------------------------------------------------------------------
1. **个人标识**：`Dickson` / `Dicks` 这类作者标识，出现在受跟踪文本里就算命中
   （大小写不敏感）。
2. **真实用户目录**：`X:\\Users\\<真实用户名>` 一律命中——占位写法（`<user>`、`<你>`、
   `...`）不算。规则对 `tests/` 同样生效：测试夹具里也不该出现真实用户名。
3. **机器绝对路径**：`X:\\...` 形式的盘符路径，除下列三种写法外一律命中——
   ① 带占位符（`<`、`>`、`...`、`$`、`%`、`*`、`{`、`}`），即文档里的"按本机填写"示例；
   ② 平台标准路径或历史引述（`_ALLOWED_PREFIXES` / `_ALLOWED_EXACT`，逐条写了理由）；
   ③ `tests/` 下的**合成**夹具路径（`C:\\Py312\\python.exe` 之类）——规则 1、2 在测试里
   仍生效，所以真实用户名不能靠"放进测试"绕过。

排除范围（只有这两类文件级排除 + 一处逐行豁免，其余一律扫）
----------------------------------------------------------
- 历史存档目录（`docs/reports/` 这类，本仓当前没有）：按 `AGENTS.md` §七不改写，
  一并排除在扫描之外；
- 本文件自身：它必须逐字写出被禁的标识与允许清单（否则规则无法表达）——**这是唯一的
  自豁免**，不构成给某文件开后门的先例；
- **`LICENSE` 的版权行**（`_LICENSE_FILES` + `_COPYRIGHT_LINE`）：许可文件必须指名版权人
  才有效，而版权人就是作者本人的 GitHub ID，天然命中规则 1。因此只放行**根许可文件的
  `Copyright` 那一行**——同一文件的其他行、以及任何别的文件，照旧命中（许可文件必须
  指名版权人，这不算把许可声明当泄漏）。

用法与退出码
------------
    python tools/check_no_abs_paths.py                  # 扫全部受跟踪文件
    python tools/check_no_abs_paths.py --paths voice    # 只扫某几个目录/文件
    python tools/check_no_abs_paths.py --list           # 列出实际被扫描的文件

干净返回 0；有命中返回 1（逐条打印 `file:line: 规则: 片段`）；枚举不到文件返回 2。
`tests/test_public_hygiene.py` 直接 import 本模块的 `scan_repo`，所以这条检查在
`python -m unittest discover -s tests` 里也会跑。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# 本文件自己必须写出被禁的标识与允许清单 → 唯一自豁免（理由见模块 docstring）。
_SELF_EXEMPT = "tools/check_no_abs_paths.py"

# 历史存档目录：按 AGENTS.md §七不改写，其中的路径保持原样。
_EXEMPT_PREFIXES = ("docs/reports/",)

# 规则 1：作者个人标识（大小写不敏感的子串）。
_PERSONAL_TOKENS = ("dickson", "dicks")

# 规则 1 的**唯一逐行豁免**：根许可文件的版权行必须指名版权人，而版权人就是作者的
# GitHub ID。只放行 `Copyright ...` 这一行——许可文件里别处出现作者标识、或别的文件里
# 出现，照旧命中（理由见模块 docstring）。
_LICENSE_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md")
_COPYRIGHT_LINE = re.compile(r"^\s*copyright\b", re.IGNORECASE)

# 规则 2/3：盘符路径。取到空白 / 竖线 / 反引号 / 引号为止，这样 markdown 表格与
# PowerShell 片段里的路径都能被完整取出（占位符 `<...>` 因此留在 token 内）。
# 冒号后至少要有 3 个字符（`\` + 2 个以上）：否则源码里的字符串转义（`"Db:\n"`）
# 会被误判成 `b:\n` 这种盘符路径。
_DRIVE_PATH = re.compile(r"""[A-Za-z]:\\[^\s|`"']{2,}""")

# 规则 2：`X:\Users\<真实用户名>` —— 占位用户名写法不算。
_REAL_USER_DIR = re.compile(r"""[A-Za-z]:\\Users\\([^\\\s|`"']+)""")

# 规则 3 的允许清单：**平台标准路径**，与任何一台具体机器无关。
_ALLOWED_PREFIXES = (
    "C:\\Program Files\\",        # Git for Windows 等标准安装位置（run_level3_regression 探测 bash）
    "C:\\Program Files (x86)\\",  # 同上，32 位安装
    "C:\\ProgramData\\",          # Windows 公共数据目录
)
# 历史事故引述：模型当时执行的 `mklink /J C:\agent E:\agent`（AGENTS.md / completed.md /
# config-reference.md 三处记同一个事件）。只有盘符根目录，不含用户名与项目名。
_ALLOWED_EXACT = (r"C:\agent", r"E:\agent")

# 占位符标记：文档里"按本机填写"的写法。
_ALLOWED_MARKS = ("<", ">", "...", "…", "$", "%", "*", "{", "}")

# 精确匹配之后必须紧跟的分隔符（避免把 `C:\agents` 误当成 `C:\agent`）。
_TOKEN_END = ("", " ", "\t", "`", "'", '"', "|", ")", "）", "，", "。")

# 测试夹具里的盘符路径是**合成**的（`C:\Py312\python.exe`、`E:\out\job-1.wav`）：规则 3
# 对 `tests/` 放宽，但规则 1（个人标识）与规则 2（真实用户目录）在测试里同样生效。
_TEST_PREFIX = "tests/"

# 不算文本文件的后缀（二进制；解码失败也会跳过，这里只是省一次读盘）。
_SKIP_SUFFIXES = (
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".wav", ".flac", ".mp3", ".ogg",
    ".pt", ".onnx", ".bin", ".whl", ".zip", ".gz", ".tar", ".exe", ".dll", ".pdf",
)


class Finding:
    """一条命中：位置 + 哪条规则 + 片段。"""

    __slots__ = ("path", "line", "rule", "text")

    def __init__(self, path: str, line: int, rule: str, text: str) -> None:
        self.path = path
        self.line = line
        self.rule = rule
        self.text = text

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.text}"


def _git_ls_files() -> list[str] | None:
    """受跟踪文件清单（POSIX 相对路径）；git 不可用时返回 None（调用方走磁盘回退）。"""
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO), "ls-files", "-z"],
            capture_output=True,
        )
    except OSError:
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    names = [name for name in result.stdout.decode("utf-8", "replace").split("\0") if name]
    return sorted(names)


# 磁盘回退时跳过的目录（与 .gitignore 对齐；只用于没有 git 的场景）。
_SKIP_DIRS = {
    ".git", ".venv", ".uv-cache", "node_modules", "__pycache__", ".pytest_cache",
    ".mypy_cache", "data", "logs", "artifacts", "tmpdir", "other", "dist", "build",
    ".agent-test-runs", ".harness_probe",
}


def _walk_files() -> list[str]:
    """磁盘回退枚举（无 git 时用）：跳掉依赖/产物目录与二进制后缀。"""
    found: list[str] = []
    for path in sorted(REPO.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO).as_posix()
        parts = set(rel.split("/"))
        if parts & _SKIP_DIRS:
            continue
        if rel.startswith("tmp") and "/" not in rel:
            continue
        if path.suffix.lower() in _SKIP_SUFFIXES:
            continue
        found.append(rel)
    return found


def _iter_files(paths: list[str] | None = None) -> list[str]:
    """待扫描文件清单：优先受跟踪文件，git 不可用时退回磁盘枚举。"""
    names = _git_ls_files()
    if names is None:
        names = _walk_files()
    out: list[str] = []
    for name in names:
        if name == _SELF_EXEMPT or name.startswith(_EXEMPT_PREFIXES):
            continue
        if paths and not any(name == p or name.startswith(p.rstrip("/") + "/") for p in paths):
            continue
        out.append(name)
    return out


def _is_text(rel: str) -> bool:
    """字节层面判定是否文本（含 NUL 或解码失败即跳过）。"""
    if Path(rel).suffix.lower() in _SKIP_SUFFIXES:
        return False
    try:
        raw = (REPO / rel).read_bytes()
    except OSError:
        return False
    if b"\x00" in raw[:8192]:
        return False
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _has_placeholder(segment: str) -> bool:
    """该片段是否含占位符（`<user>` / `...` / `$ROOT` 之类）。"""
    return any(mark in segment for mark in _ALLOWED_MARKS)


def _is_allowed_path(token: str, line: str, start: int) -> bool:
    """盘符路径是否属于"允许出现"的三类（占位符 / 平台标准路径 / 历史引述）。

    `token` 只到空白为止，所以带空格的平台路径（`C:\\Program Files\\...`）与
    `mklink /J C:\\agent E:\\agent` 这种引述都靠 `line[start:]` 判定。
    """
    if _has_placeholder(token):
        return True
    tail = line[start:]
    for prefix in _ALLOWED_PREFIXES:
        if tail.startswith(prefix):
            return True
        # 文档里提"平台标准路径"时常常不带结尾分隔符（`…见 C:\ProgramData`），
        # 因此裸前缀 + 分隔符同样放行；`C:\ProgramDataX` 这种会落到下面继续判。
        bare = prefix.rstrip("\\")
        if tail.startswith(bare) and tail[len(bare):len(bare) + 1] in _TOKEN_END:
            return True
    for exact in _ALLOWED_EXACT:
        if tail.startswith(exact) and tail[len(exact):len(exact) + 1] in _TOKEN_END:
            return True
    return False


def _is_license_copyright_line(rel: str, line: str) -> bool:
    """该行是否是许可文件的版权行（规则 1 的唯一逐行豁免，见模块 docstring）。"""
    return rel in _LICENSE_FILES and bool(_COPYRIGHT_LINE.match(line))


def scan_text(rel: str, text: str) -> list[Finding]:
    """扫描一段文本，返回命中列表（纯函数，可单测）。"""
    is_test = rel.startswith(_TEST_PREFIX)
    findings: list[Finding] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        lowered = line.lower()
        matched = [token for token in _PERSONAL_TOKENS if token in lowered]
        if matched and not _is_license_copyright_line(rel, line):
            # 一行只报一条：`Dickson` 里同时含 `dicks`，逐 token 报会重复计数。
            labels = " / ".join(f"「{token}」" for token in matched)
            findings.append(Finding(rel, lineno, f"个人标识 {labels}", line.strip()))
        for match in _REAL_USER_DIR.finditer(line):
            if not _has_placeholder(match.group(1)):
                findings.append(Finding(rel, lineno, "真实用户目录", match.group(0)))
        if is_test:
            continue
        for match in _DRIVE_PATH.finditer(line):
            if _is_allowed_path(match.group(0), line, match.start()):
                continue
            findings.append(Finding(rel, lineno, "机器绝对路径", match.group(0)))
    return findings


def scan_repo(paths: list[str] | None = None) -> list[Finding]:
    """扫描全仓（或 `paths` 指定的子集）；返回全部命中，干净时返回空列表。"""
    findings: list[Finding] = []
    for rel in _iter_files(paths):
        if not _is_text(rel):
            continue
        try:
            text = (REPO / rel).read_text(encoding="utf-8")
        except OSError:
            continue
        findings.extend(scan_text(rel, text))
    return findings


def main(argv: list[str] | None = None) -> int:
    # 命中里含中文路径与中文规则名：Windows 控制台默认 cp936，强制 UTF-8 才能读。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="扫描受跟踪文本文件里的绝对路径与个人标识")
    parser.add_argument("--paths", nargs="*", default=None, help="只扫这些目录/文件（相对仓库根）")
    parser.add_argument("--list", action="store_true", help="只列出被扫描的文件，不判定")
    args = parser.parse_args(argv)

    files = _iter_files(args.paths)
    if not files:
        print("枚举不到任何待扫描文件（仓库结构异常？）", file=sys.stderr)
        return 2
    if args.list:
        for rel in files:
            print(rel)
        return 0

    findings = scan_repo(args.paths)
    if not findings:
        print(f"OK：{len(files)} 个受跟踪文本文件，无个人标识 / 机器绝对路径。")
        return 0
    for item in findings:
        print(item)
    print(f"命中 {len(findings)} 处——请改成占位符（如 `<仓库根>`、`<你的 Python>`）。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
