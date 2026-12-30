"""校验一次改动是否**只动了注释与 docstring**（代码语义零变化）。

用途
----
大规模补注释时，"我只加了注释"不能靠自觉 —— 必须机械判定。本工具对每个改动的
`.py` 文件，取 `--rev` 指定的历史版本与当前工作区版本，各自解析为 AST 并
**剥离 docstring 节点**，再比对 AST 摘要：

- 摘要相同 → 该文件的代码语义**完全未变**，改动只可能是注释 / docstring / 空白；
- 摘要不同 → 存在真实代码改动，需要人工复核。

剥离 docstring 是关键：注释本来就不进 AST，但 docstring 会以字符串常量节点出现，
不剥离会把"给函数补 docstring"误报成代码改动。

用法
----
    python tools/check_comments_only.py                  # 默认对比 HEAD，全部 .py
    python tools/check_comments_only.py --rev main~3     # 对比指定修订版
    python tools/check_comments_only.py --paths harness agent_tools

退出码：全部文件语义未变返回 0，存在代码改动返回 1。
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

_DOC_HOLDERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def git(*args: str) -> str:
    """调用 git 并返回 stdout；失败时抛出 RuntimeError（含 stderr 便于定位）。"""
    result = subprocess.run(
        ["git", "-C", str(REPO), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} 失败：{result.stderr.strip()}")
    return result.stdout


def changed_python_files(rev: str, paths: list[str]) -> list[str]:
    """返回相对该修订版有改动（含新增）的 .py 文件清单。"""
    args = ["diff", "--name-only", rev]
    if paths:
        args += ["--", *paths]
    names = [line.strip() for line in git(*args).splitlines() if line.strip()]
    return sorted(name for name in names if name.endswith(".py"))


def strip_docstrings(tree: ast.AST) -> ast.AST:
    """就地剥离 Module/Class/Func 的首条字符串语句；剥离后为空则补 Pass。"""
    for node in ast.walk(tree):
        if not isinstance(node, _DOC_HOLDERS):
            continue
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return tree


def code_digest(source: str) -> str:
    """剥离 docstring 后 AST 的 SHA-256；语法错误时抛出 SyntaxError。"""
    tree = strip_docstrings(ast.parse(source))
    dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def comment_lines(source: str) -> int:
    return sum(1 for line in source.splitlines() if line.strip().startswith("#"))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="校验改动是否只涉及注释与 docstring")
    parser.add_argument("--rev", default="HEAD", help="对比的 git 修订版（默认 HEAD）")
    parser.add_argument("--paths", nargs="*", default=[], help="限定路径（默认全仓库 .py）")
    args = parser.parse_args(argv[1:])

    try:
        files = changed_python_files(args.rev, args.paths)
    except RuntimeError as exc:
        print(exc)
        return 2

    if not files:
        print(f"相对 {args.rev} 没有改动的 .py 文件")
        return 0

    drifted: list[str] = []
    added_comments = 0
    broken: list[str] = []

    for rel in files:
        path = REPO / rel
        if not path.is_file():
            broken.append(f"{rel}: 工作区中已不存在（删除或改名，请人工确认）")
            continue
        try:
            old_source = git("show", f"{args.rev}:{rel}")
        except RuntimeError:
            broken.append(f"{rel}: 在 {args.rev} 中不存在（新增文件，无法比对）")
            continue
        new_source = path.read_text(encoding="utf-8")
        try:
            old_digest = code_digest(old_source)
            new_digest = code_digest(new_source)
        except SyntaxError as exc:
            broken.append(f"{rel}: 语法错误 {exc}")
            continue
        if old_digest != new_digest:
            drifted.append(rel)
        added_comments += comment_lines(new_source) - comment_lines(old_source)

    print(f"rev            : {args.rev}")
    print(f"changed .py    : {len(files)}")
    print(f"comment lines  : {added_comments:+d}")
    if broken:
        print(f"\n无法比对 ({len(broken)}):")
        for item in broken:
            print("  ", item)
    if drifted:
        print(f"\n*** 代码语义已变 ({len(drifted)}) —— 必须人工复核 ***")
        for item in drifted:
            print("  ", item)
        return 1
    print("\nOK: 所有已比对文件的代码语义未变，改动仅限注释 / docstring / 空白")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
