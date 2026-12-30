"""文件工具：工作区路径守卫 + 列目录 / 读 / 搜 / 预览 diff / 精确编辑 / 写文件。

职责：
- `WorkspacePathGuard`：所有文件类工具（文件、命令、git、trace、vision）共享的
  路径裁判，把"能不能碰这个路径"收敛到一个地方；
- `FileListTool` / `FileReadTool` / `FileSearchTool` / `FileDiffTool` /
  `FileEditTool` / `FileWriteTool`：模型可见的文件操作面。

关键设计不变量：
1. **先解析、再判定**：`resolve()` 一律对候选路径做 `Path.resolve()`（消解 `..`
   与符号链接）后再做归属判断。这是防止 `..` 越界与 symlink 越权的关键 ——
   如果在解析前做纯字符串前缀比较，`link-to-outside/secret` 这类路径就能绕过。
2. **判定顺序固定**为：工作区根 → 按访问模式选的允许根 → 受保护路径。
   顺序影响错误文案的确定性：越界路径报"超出工作区"，比报"不在允许的根目录内"
   更贴近真实原因。
3. 读写分离：`allowed_read_roots` / `allowed_write_roots` 与
   `protected_read_paths` / `protected_write_paths` 都按 `access` 分别生效，
   同一路径可以"允许读但禁止写"。
4. **面向模型的输出一律 POSIX 分隔符**（见 `display()`）：两个平台共用一份
   prompt 与经验，反斜杠会让同一份 diff 头、文件列表在两平台长得不一样。
5. 受保护路径的默认值来自配置：`protected_read_paths` 默认 `[".env"]`；
   `protected_write_paths` 默认回退到旧的 `protected_paths`（`.env` +
   `config.json`），且与显式配置**取并集**而不是覆盖（见 `__init__`）。
   详见 docs/config-reference.md 的 `workspace` 一节。

相关文档：docs/config-reference.md（`workspace`）、docs/development-progress.md（工作区安全）。
"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolPermission,
    ToolResult,
    require_int_range,
    truncate_for_output,
)
from agent_tools.registry import ToolRegistry


class WorkspacePathGuard:
    """工作区路径守卫：把工具传入的路径解析成绝对路径，或直接拒绝。"""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        allowed_read_roots: list[str | Path] | None = None,
        allowed_write_roots: list[str | Path] | None = None,
        protected_paths: list[str | Path] | None = None,
        protected_read_paths: list[str | Path] | None = None,
        protected_write_paths: list[str | Path] | None = None,
    ) -> None:
        # root 缺省取启动目录（`.`)：CLI 里就是当前工作目录，让 `chat.py` 在不配
        # `workspace.root` 时也能用；生产路径由 config 显式给出。
        self.root = Path(root or Path.cwd()).resolve()
        # 允许根与受保护路径都支持相对路径，且相对 `self.root` 解析（不是相对启动
        # 目录）—— 配置因此可以跨机器复用，不写绝对路径。
        self.allowed_read_roots = self._resolve_roots(allowed_read_roots or ["."])
        self.allowed_write_roots = self._resolve_roots(allowed_write_roots or ["."])
        # 兼容字段合并规则：`protected_paths` 是旧字段（语义上=写保护），它只参与
        # 写保护，且与新的 `protected_write_paths` **取并集**。这样"只配了旧字段"
        # 或"新旧都配"都不会丢掉原有保护（见 docs/config-reference.md）。
        legacy_protected = list(protected_paths or [])
        # 读保护没有兼容字段：默认只保护 `.env`（`.env` 里有 API Key），
        # `config.json` 允许读不允许写（模型需要看配置但不能改坏）。
        self.protected_read_paths = self._resolve_roots(protected_read_paths or [])
        self.protected_write_paths = self._resolve_roots(
            [*legacy_protected, *(protected_write_paths or [])]
        )

    def resolve(self, path: str | None = None, *, access: str = "read") -> Path:
        """解析并校验路径；返回绝对路径，拒绝时抛 `ToolError`。

        `path` 为 None / 空串表示"工作区根目录本身"（列目录、跑命令的 cwd 都
        需要这个语义）。`access` 只认 `"read"` / `"write"`，其余值按读处理
        （`allowed_roots` 用条件表达式选择，不会因为拼错就放宽为写）。

        四道检查（缺一不可）：
        1. 解析后的路径必须落在 `root` 之内；
        2. 必须落在该访问模式对应的允许根之内；
        3. 读操作不得命中读保护路径；
        4. 写操作不得命中写保护路径。

        注意保护路径比较的是**解析后**的路径（`_is_protected_*`），因此
        `./config.json`、符号链接指向 `config.json` 等写法都会被正确拦截。
        """
        raw_path = Path(path or ".")
        candidate = raw_path if raw_path.is_absolute() else self.root / raw_path
        # resolve() 同时消解 `..`、符号链接与相对成分，是"越界防护"的核心一步。
        resolved = candidate.resolve()
        if not self._is_inside_root(resolved):
            raise ToolError(f"路径超出工作区：{path}")
        allowed_roots = (
            self.allowed_write_roots if access == "write" else self.allowed_read_roots
        )
        if not any(self._is_inside(resolved, root) for root in allowed_roots):
            raise ToolError(f"路径不在允许的{access}根目录内：{path}")
        if access == "read" and self._is_protected_read(resolved):
            raise ToolError(f"路径受保护，不能读取：{path}")
        if access == "write" and self._is_protected_write(resolved):
            raise ToolError(f"路径受保护，不能写入：{path}")
        return resolved

    def display(self, path: Path) -> str:
        """面向模型的工作区相对路径：统一 POSIX 分隔符（'/')。

        跨平台一致性：Windows 的 ``str(Path)`` 给反斜杠，会让 diff 头、文件列表在两
        个平台上长得不一样（模型也会学到两套写法）；POSIX 风格在 Windows 上照样能
        被 pathlib 解析回来。
        """
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            # 不在工作区内（例如某些内部调用传入的外部路径）：退化为绝对 POSIX
            # 路径，而不是抛异常 —— 展示函数不应该让工具整体失败。
            return path.as_posix()

    def _is_inside_root(self, path: Path) -> bool:
        """路径是否落在工作区根目录内（含根目录自身）。"""
        return self._is_inside(path, self.root)

    def _is_inside(self, path: Path, root: Path) -> bool:
        """纯词法归属判断（两侧都应已 resolve 过）。

        用 `relative_to` 而不是字符串 `startswith`：`/w/root2` 以 `/w/root`
        为字符串前缀，但它并不在 `/w/root` 之内。
        """
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def _resolve_roots(self, paths: list[str | Path]) -> list[Path]:
        """把一组根/保护路径解析成绝对路径（相对项按工作区根解析）。"""
        roots = []
        for path in paths:
            raw_path = Path(path)
            roots.append((raw_path if raw_path.is_absolute() else self.root / raw_path).resolve())
        return roots

    def _is_protected_read(self, path: Path) -> bool:
        """命中读保护：路径就是保护项本身，或位于保护目录之下。"""
        return any(path == protected or self._is_inside(path, protected) for protected in self.protected_read_paths)

    def _is_protected_write(self, path: Path) -> bool:
        """命中写保护：路径就是保护项本身，或位于保护目录之下。

        后缀判断（"是否位于保护目录下"）是为了让保护项可以写成目录：
        配置里写 `secrets/` 就能保护整棵子树。
        """
        return any(path == protected or self._is_inside(path, protected) for protected in self.protected_write_paths)


class FileListTool(BaseTool):
    """列出目录内容（文件名 / 类型 / 大小），输出同样统一 POSIX 分隔符。"""

    name = "file_list"
    description = "列出工作区内目录内容，返回文件名、类型和大小。"
    category = "filesystem"
    keywords = ("文件", "目录", "列出", "查看目录", "workspace", "file", "list", "ls")
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "目录路径，默认工作区根目录。"},
            "recursive": {"type": "boolean", "description": "是否递归列出，默认 false。"},
            "max_entries": {"type": "integer", "description": "最大返回条目数，默认 100。"},
            "include_hidden": {"type": "boolean", "description": "是否包含隐藏文件，默认 false。"},
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        # 允许不传 guard：单元测试与独立使用时会构造一个"以当前目录为工作区"的
        # 默认守卫；生产路径始终由 register_file_tools 注入共享实例。
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        directory = self.path_guard.resolve(arguments.get("path"))
        # 存在性与类型检查放在守卫之后：先确认"允许访问"，再确认"确实是目录"，
        # 避免用错误文案泄露工作区外的信息（越界一律只说"超出工作区"）。
        if not directory.exists():
            raise ToolError(f"目录不存在：{arguments.get('path') or '.'}")
        if not directory.is_dir():
            raise ToolError(f"路径不是目录：{arguments.get('path') or '.'}")

        recursive = arguments.get("recursive", False)
        # 快速失败（2026-11）：0 曾静默表现为"空列表"、负数表现为"全量"，改为报错。
        max_entries = require_int_range(
            "max_entries", int(arguments.get("max_entries", 100)), minimum=1
        )
        include_hidden = arguments.get("include_hidden", False)
        # rglob 走递归、iterdir 只列一层；两者都在后面统一按显示路径排序，
        # 保证同一目录两次调用的输出顺序一致。
        iterator = directory.rglob("*") if recursive else directory.iterdir()
        entries: list[dict[str, Any]] = []
        # 物化成列表：截断判定需要"总条目数 vs 已收集数"（见循环后的标记逻辑）。
        all_items = sorted(iterator, key=lambda path: self.path_guard.display(path))

        for item in all_items:
            relative = self.path_guard.display(item)
            # 隐藏判定按**相对路径的每一段**做：只按 basename 判断会漏掉
            # `.git/objects/xx` 这类"父目录隐藏"的条目。
            if not include_hidden and any(part.startswith(".") for part in Path(relative).parts):
                continue
            # 大小只对普通文件给值：目录的 st_size 在各文件系统上语义不一致，
            # 给出来只会误导模型。
            entry_type = "dir" if item.is_dir() else "file"
            size = item.stat().st_size if item.is_file() else None
            entries.append({"path": relative, "type": entry_type, "size": size})
            if len(entries) >= max_entries:
                break

        # 文本形态给模型看（type + path 两列），结构化数据给下游用。
        lines = [f"{entry['type']}\t{entry['path']}" for entry in entries]
        # 截断必须在内容里显式说明（2026-11）：metadata 的布尔不够醒目，
        # 模型曾把"看到的就是全部"当真。恰好等于 max_entries 不算截断。
        entry_truncated = len(all_items) > len(entries)
        if entry_truncated:
            lines.append(
                f"...[已截断：仅显示前 {len(entries)} 条，其余 {len(all_items) - len(entries)} 条未显示]"
            )
        return ToolResult.ok(
            "\n".join(lines) if lines else "目录为空。",
            data={"path": self.path_guard.display(directory), "entries": entries},
            metadata={"truncated": entry_truncated},
        )


class FileReadTool(BaseTool):
    """读取工作区内文本文件，按行号窗口返回并带字符数上限。"""

    name = "file_read"
    description = "读取工作区内文本文件，支持起始行、行数和最大字符数限制。"
    category = "filesystem"
    keywords = ("读取文件", "查看文件", "文件内容", "read", "cat", "file")
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "需要读取的文件路径。"},
            "start_line": {"type": "integer", "description": "起始行号，从 1 开始，默认 1。"},
            "line_count": {"type": "integer", "description": "读取行数，默认读取到文件尾。"},
            "max_chars": {"type": "integer", "description": "最大返回字符数，默认 8000。"},
        },
        "required": ["path"],
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 空 path 显式报错（2026-11 探针发现）：旧实现落到"路径不是文件："时
        # 报错内容近空，调用方无从排障。
        raw_path = str(arguments.get("path") or "").strip()
        if not raw_path:
            raise ToolError("path 不能为空：请给出工作区内文件的相对路径。")
        path = self.path_guard.resolve(arguments["path"])
        if not path.exists():
            raise ToolError(f"文件不存在：{arguments['path']}")
        if not path.is_file():
            raise ToolError(f"路径不是文件：{arguments['path']}")

        # start_line 下限钳到 1：模型传 0 或负数时按第一行处理，比报类型/范围错误
        # 更省一轮往返（行号是"提示性"参数，错一点点不影响语义）。
        start_line = max(int(arguments.get("start_line", 1)), 1)
        line_count = arguments.get("line_count")
        max_chars = require_int_range(
            "max_chars", int(arguments.get("max_chars", 8000)), minimum=1
        )
        # 整体读入后按行切片：文本文件工具假定文件规模可控，换取"任意行窗口都能
        # 直接定位"的简单实现；errors="replace" 保证非 UTF-8 字节不会让读取失败。
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        selected = lines[start_line - 1 :]
        if line_count is not None:
            # line_count 为 None 表示"读到文件尾"；显式给 0 则一行都不取。
            selected = selected[: max(int(line_count), 0)]
        if not selected and lines and start_line > len(lines):
            # 起始行越界（2026-11 探针发现）：静默返回空串与"空文件"不可区分。
            # 空文件（lines 为空）或 line_count=0 仍按原语义返回空内容。
            raise ToolError(
                f"起始行超出文件范围：文件共 {len(lines)} 行，"
                f"收到 start_line={start_line}。"
            )

        # 行号前缀从 start_line 起算（而不是从 1），使模型看到的行号与真实文件
        # 行号一致 —— 后续 file_diff / 精确编辑都依赖这个对应关系。
        numbered = [
            f"{line_number}: {line}"
            for line_number, line in enumerate(selected, start=start_line)
        ]
        content, content_truncated = truncate_for_output(
            "\n".join(numbered), max_chars
        )
        return ToolResult.ok(
            content,
            data={
                "path": self.path_guard.display(path),
                "start_line": start_line,
                "line_count": len(selected),
                "total_lines": len(lines),
                "content": content,
            },
            metadata={"truncated": content_truncated},
        )


class FileSearchTool(BaseTool):
    """按文件名或文本内容在工作区内搜索（纯标准库实现，替代 grep/rg）。"""

    name = "file_search"
    description = "在工作区内按文件名或文本内容搜索，返回结构化匹配结果。匹配为子串且不分大小写；max_results 计的是匹配条目数。"
    category = "filesystem"
    keywords = ("搜索文件", "查找文件", "查找文本", "grep", "rg", "search", "find")
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词。"},
            "path": {"type": "string", "description": "搜索目录，默认工作区根目录。"},
            "mode": {
                "type": "string",
                "enum": ["content", "filename"],
                "description": "搜索模式，默认 content。",
            },
            "max_results": {"type": "integer", "description": "最大结果数，默认 50。"},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        query = arguments["query"]
        # 空 query 会让"子串匹配"退化成"匹配所有行"，等于把整个工作区倒给模型，
        # 因此显式拒绝（schema 只保证是字符串，不保证非空）。
        if not query:
            raise ToolError("搜索关键词不能为空。")

        root = self.path_guard.resolve(arguments.get("path"))
        if not root.exists():
            raise ToolError(f"搜索路径不存在：{arguments.get('path') or '.'}")

        mode = arguments.get("mode", "content")
        # 快速失败（2026-11）：0 / 负数不再静默表现为"没有结果"。
        max_results = require_int_range(
            "max_results", int(arguments.get("max_results", 50)), minimum=1
        )
        # 允许 path 直接指向单个文件：命中搜索目标时不必先 file_list 找父目录。
        files = [root] if root.is_file() else root.rglob("*")
        results: list[dict[str, Any]] = []

        for path in files:
            # 隐藏文件（含 `.git`、`.venv` 等整棵子树）一律跳过：既防止把
            # 虚拟环境里的海量文件灌进结果，也避免泄露 `.env` 之类的内容
            # （读保护只在 resolve 时对**显式路径**生效，遍历不会逐个走 resolve）。
            if not path.is_file() or _is_hidden_relative(self.path_guard.display(path)):
                continue
            if mode == "filename":
                if query.lower() in path.name.lower():
                    results.append({"path": self.path_guard.display(path)})
            else:
                results.extend(self._content_matches(path, query, max_results - len(results)))
            if len(results) >= max_results:
                break

        # "没找到"是成功而非失败：模型据此换关键词重试，不该被当成工具故障。
        if not results:
            return ToolResult.ok("未找到匹配结果。", data={"query": query, "results": []})

        # filename 模式的结果没有 line 字段，两种形态在这里合并成同一份文本输出。
        lines = []
        for item in results:
            if "line" in item:
                lines.append(f"{item['path']}:{item['line']}: {item['text']}")
            else:
                lines.append(item["path"])
        return ToolResult.ok(
            "\n".join(lines),
            data={"query": query, "mode": mode, "results": results},
            metadata={"truncated": len(results) >= max_results},
        )

    def _content_matches(
        self,
        path: Path,
        query: str,
        remaining: int,
    ) -> list[dict[str, Any]]:
        """在单个文件里做不区分大小写的子串匹配，最多返回 `remaining` 条。

        `remaining` 由调用方算好（`max_results - 已收集数`）：把全局预算传进
        单文件搜索，避免某个文件把配额吃光后还要在外层截断（那样会白读大文件）。
        """
        if remaining <= 0:
            return []
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            # 权限不足 / 文件被删除 / 设备文件等：跳过该文件而不是让整次搜索失败。
            return []
        # 含 NUL 字节视为二进制（与 git_tools._looks_binary 同一判据）：
        # 二进制文件既搜不出有意义的结果，也会把乱码灌进上下文。
        if "\x00" in text:
            return []

        matches = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if query.lower() in line.lower():
                stripped = line.strip()
                matches.append(
                    {
                        "path": self.path_guard.display(path),
                        "line": line_number,
                        # 单行片段：行内硬切即可（行边界逻辑只对多行文本有意义）。
                        "text": stripped[:300] + "…[截断]"
                        if len(stripped) > 300
                        else stripped,
                    }
                )
            if len(matches) >= remaining:
                break
        return matches


class FileWriteTool(BaseTool):
    """写入工作区内文本文件（create / overwrite / append）。"""

    name = "file_write"
    description = "写入工作区内文本文件，支持 create、overwrite 和 append 模式。 \
    用于新建文件或整份重写；**已有文件的小改动请用 file_edit**（只发改动片段，不必重发整份内容）。 \
    create 只在文件不存在时创建，遇到已存在文件会报错——覆盖必须显式用 overwrite。 \
    编写代码时，可以使用其他工具测量的数据请不要仅凭直觉写入，避免数据错误。"
    category = "filesystem"
    keywords = ("写文件", "保存文件", "创建文件", "修改文件", "write", "append", "save")
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "需要写入的文件路径。"},
            "content": {"type": "string", "description": "写入内容。"},
            "mode": {
                "type": "string",
                "enum": ["create", "overwrite", "append"],
                "description": "写入模式，默认 create。",
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    }
    # 唯一一个 LOCAL_WRITE 级文件工具：默认权限策略下 read_only 可自动执行，
    # 写操作是否放行取决于 tool_policy（dev 配置放开了全部级别，生产建议收紧）。
    permission = ToolPermission.LOCAL_WRITE

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # access="write" 才会走写允许根 + 写保护路径检查（`config.json`、`.env`
        # 默认在此被拦下）。
        path = self.path_guard.resolve(arguments["path"], access="write")
        mode = arguments.get("mode", "create")
        content = arguments["content"]
        existed = path.exists()
        # create 语义是"只在不存在时创建"：覆盖已有文件必须显式说 overwrite，
        # 否则模型一次误调用就会静默毁掉用户文件。
        if mode == "create" and path.exists():
            raise ToolError(f"文件已存在，不能用 create 覆盖：{arguments['path']}")

        # 读旧内容是**为了 diff 摘要**（回答"这次改了什么、风险多大"），
        # 不是写入所必需；因此读取失败不应中断写入 —— 这里只在确实是普通文件时读。
        old_content = ""
        if existed and path.is_file():
            old_content = path.read_text(encoding="utf-8", errors="replace")
        # append 的新内容 = 旧内容 + 追加内容，这样 diff 摘要与实际落盘效果一致；
        # 但真正写盘仍走 "a" 模式（不是重写整个文件），避免把大文件整体过一遍内存。
        new_content = old_content + content if mode == "append" else content
        diff_summary = _build_diff_summary(
            self.path_guard.display(path),
            old_content,
            new_content,
            mode=mode,
            existed=existed,
        )

        # 自动建父目录：模型常见动作是"在 docs/ 下新建文件"，缺目录就报错会浪费一轮。
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode == "append":
            with path.open("a", encoding="utf-8") as file:
                file.write(content)
        else:
            path.write_text(content, encoding="utf-8")

        # data 里的 diff_summary 给 GUI / trace 展示；
        # metadata.risk_level 便于上层按风险做提示（当前只有 low / medium）。
        return ToolResult.ok(
            f"已写入文件：{self.path_guard.display(path)}"
            f"（{mode}，{len(content.encode('utf-8'))} 字节）",
            data={
                "path": self.path_guard.display(path),
                "mode": mode,
                "bytes": len(content.encode("utf-8")),
                "diff_summary": diff_summary,
            },
            metadata={
                "diff_summary": diff_summary,
                "risk_level": diff_summary["risk_level"],
            },
        )


class FileDiffTool(BaseTool):
    """拟议写入的 diff 预览：与 `file_write` 同一套摘要逻辑，但绝不落盘。"""

    name = "file_diff"
    description = "预览对工作区内单个文本文件的拟议写入 diff，不修改文件。"
    category = "filesystem"
    keywords = ("diff", "文件差异", "预览修改", "patch", "compare", "file diff")
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "需要对比的文件路径。"},
            "new_content": {"type": "string", "description": "拟写入的新内容。"},
            "mode": {
                "type": "string",
                "enum": ["create", "overwrite", "append"],
                "description": "拟写入模式，默认 overwrite。",
            },
            "max_preview_chars": {
                "type": "integer",
                "description": "最大 diff 预览字符数，默认 4000。",
            },
        },
        "required": ["path", "new_content"],
        "additionalProperties": False,
    }
    # 只读权限是刻意的：本工具存在的意义就是"让模型在真正写之前有机会看一眼"，
    # 如果它需要写权限，在默认策略下就永远自动执行不了。
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 用读权限解析：预览阶段不需要写权限，也就不会因为写保护路径而失败 ——
        # 预览受保护路径的 diff 是无害的，真正的写才会被拦。
        path = self.path_guard.resolve(arguments["path"], access="read")
        mode = arguments.get("mode", "overwrite")
        existed = path.exists()
        # 下面三条是"模式与文件现状必须自洽"的检查，与 FileWriteTool 的 create
        # 检查同一套语义，提前把必然失败的写入挡在预览阶段。
        if mode != "create" and not existed:
            raise ToolError(f"文件不存在，不能用 {mode} 对比：{arguments['path']}")
        if existed and not path.is_file():
            raise ToolError(f"路径不是文件：{arguments['path']}")
        if mode == "create" and existed:
            raise ToolError(f"文件已存在，不能用 create 对比：{arguments['path']}")

        old_content = ""
        if existed:
            old_content = path.read_text(encoding="utf-8", errors="replace")
        proposed_content = arguments["new_content"]
        # 与 FileWriteTool 相同的 append 语义（新内容 = 旧内容 + 追加内容），
        # 保证"预览看到的 diff"就是"真写下去会发生的事"。
        new_content = (
            old_content + proposed_content
            if mode == "append"
            else proposed_content
        )
        diff_summary = _build_diff_summary(
            self.path_guard.display(path),
            old_content,
            new_content,
            mode=mode,
            existed=existed,
            max_preview_chars=int(arguments.get("max_preview_chars", 4000)),
        )
        # 无差异时给一句人话，而不是空字符串（空 content 会让失败/静默难以区分）。
        return ToolResult.ok(
            diff_summary["preview"] or "无差异。",
            data={
                "path": self.path_guard.display(path),
                "mode": mode,
                "diff_summary": diff_summary,
            },
            metadata={
                "diff_summary": diff_summary,
                "risk_level": diff_summary["risk_level"],
            },
        )


class FileEditTool(BaseTool):
    """精确编辑已有文件：`old_string` → `new_string` 的字面替换，不做模糊匹配。

    为什么需要它（2026-10 成本归因）：5 轮全链真跑里 `file_write` 的参数占未命中
    缓存 token 的 61%，其中**同一路径整份重写 74 次、90.3% 的字符与上一版逐行
    相同**——模型为了改几行，把整份文件又发了一遍。定点编辑让这类改动只花"改动
    片段"的 token。

    纪律（对齐主流 agent 的编辑工具，见 docs/development-progress.md 的"文件工具"节）：
    - **字面匹配、无正则、无模糊**：差一个空白字符就算未命中；
    - **必须恰好命中一处**：0 处报"未找到"并要求先读文件；≥2 处报命中数量并要求
      补足上下文或显式 `replace_all=true`——**绝不静默替换第一处**（那是最容易
      改错位置的做法）；
    - **不做整份重写**：新建文件与大重构仍走 `file_write`；
    - **字节保真**：按原样保留换行风格（CRLF / LF）与结尾换行，避免"只想改一行"
      却把整个文件的每一行都变成"已改动"；文件不是合法 UTF-8 时**拒绝改写**
      （读-改-写路径上容错解码会把文件其它部分的字节改坏）。
    """

    name = "file_edit"
    description = (
        "精确编辑工作区内已有文件：把 old_string 替换为 new_string。"
        "old_string 必须与文件正文逐字符一致（不含 file_read 输出里的行号前缀），"
        "且必须恰好命中一处（命中多处时报错，需补足上下文或置 replace_all=true）。"
        "改已有文件的小改动请用本工具；新建文件或大范围重写请用 file_write。"
    )
    category = "filesystem"
    keywords = ("编辑文件", "修改文件", "替换", "改代码", "edit", "replace", "patch")
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "需要编辑的文件路径。"},
            "old_string": {
                "type": "string",
                "description": "要被替换的原文，必须与文件正文逐字符一致（不含行号前缀）。",
            },
            "new_string": {"type": "string", "description": "替换后的新文本，可为空串（表示删除）。"},
            "replace_all": {
                "type": "boolean",
                "description": "old_string 命中多处时是否全部替换，默认 false（此时多处直接报错）。",
            },
        },
        "required": ["path", "old_string", "new_string"],
        "additionalProperties": False,
    }
    permission = ToolPermission.LOCAL_WRITE

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 与 file_write 同一口径：access="write" 才会走写允许根 + 写保护路径检查。
        path = self.path_guard.resolve(arguments["path"], access="write")
        display = self.path_guard.display(path)
        old_string = arguments["old_string"]
        new_string = arguments["new_string"]
        replace_all = bool(arguments.get("replace_all", False))

        if not old_string:
            # 空串在 str.replace 下会"在每个字符之间插入"，必须显式拒绝。
            raise ToolError("old_string 不能为空；删除内容请给出要删掉的原文。")
        if not path.exists():
            raise ToolError(
                f"文件不存在：{arguments['path']}；新建文件请用 file_write。"
            )
        if not path.is_file():
            raise ToolError(f"路径不是文件：{arguments['path']}")

        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            # 读-改-写路径上不能容错解码：errors="replace" 会把非 UTF-8 字节变成
            # U+FFFD 再写回，等于静默损坏文件其它部分。
            raise ToolError(
                f"文件不是合法 UTF-8 文本（{error.reason}），file_edit 拒绝改写："
                f"{arguments['path']}"
            ) from error

        # 匹配一律在 LF 归一化后的文本上做：file_read 用 splitlines() 呈现内容，
        # 模型看到的 old_string 必然是 LF 版本；文件本身可能是 CRLF。
        crlf = "\r\n" in text
        normalized = text.replace("\r\n", "\n")
        occurrences = normalized.count(old_string)
        if occurrences == 0:
            raise ToolError(
                "未找到 old_string 的逐字符匹配；请先用 file_read 确认当前内容"
                "（注意去掉行号前缀，并保持缩进与空白一致）。"
            )
        if occurrences > 1 and not replace_all:
            raise ToolError(
                f"old_string 命中 {occurrences} 处，无法确定改哪一处：请补足上下文使其"
                "唯一，或显式传 replace_all=true 全部替换。"
            )

        updated = normalized.replace(old_string, new_string)
        if updated == normalized:
            # 命中但结果没变：等价于空操作，明确告诉模型而不是让它以为改过了。
            return ToolResult.ok(
                f"未发生改动（新旧文本相同）：{display}",
                data={
                    "path": display,
                    "occurrences": occurrences,
                    "changed": False,
                    "diff_summary": {},
                },
                metadata={"changed": False, "risk_level": "low"},
            )

        # 按原样写回字节：保留文件原本的换行风格，不做任何平台换行翻译。
        payload = updated.replace("\n", "\r\n") if crlf else updated
        path.write_bytes(payload.encode("utf-8"))

        diff_summary = _build_diff_summary(
            display,
            text,
            payload,
            mode="overwrite",
            existed=True,
        )
        replaced = occurrences if replace_all else 1
        return ToolResult.ok(
            f"已编辑文件：{display}（替换 {replaced} 处）",
            data={
                "path": display,
                "occurrences": occurrences,
                "replaced": replaced,
                "changed": True,
                "total_lines": len(updated.splitlines()),
                "diff_summary": diff_summary,
            },
            metadata={
                "diff_summary": diff_summary,
                "risk_level": diff_summary["risk_level"],
            },
        )


def register_file_tools(
    registry: ToolRegistry,
    *,
    root: str | Path | None = None,
    allowed_read_roots: list[str | Path] | None = None,
    allowed_write_roots: list[str | Path] | None = None,
    protected_paths: list[str | Path] | None = None,
    protected_read_paths: list[str | Path] | None = None,
    protected_write_paths: list[str | Path] | None = None,
    path_guard: WorkspacePathGuard | None = None,
) -> None:
    """注册 6 个文件工具，并让它们**共享同一个路径守卫实例**。

    `path_guard` 优先：调用方（`register_system_tools`）已经构造了统一守卫并
    注入，此时传进来的 root / allowed_* / protected_* 参数一律被忽略 ——
    这是为了杜绝"文件工具一套边界、命令工具另一套边界"的分裂。只有在独立使用
    （不传 guard）时，才用这些参数就地构造一个新守卫。
    """
    guard = path_guard or WorkspacePathGuard(
        root,
        allowed_read_roots=allowed_read_roots,
        allowed_write_roots=allowed_write_roots,
        protected_paths=protected_paths,
        protected_read_paths=protected_read_paths,
        protected_write_paths=protected_write_paths,
    )
    # 注册顺序不影响对外可见顺序（registry.list() 按名字排序），但保持"读 → 预览
    # → 精确改 → 整份写"的阅读顺序，便于对照权限级别。
    registry.register(FileListTool(guard))
    registry.register(FileReadTool(guard))
    registry.register(FileSearchTool(guard))
    registry.register(FileDiffTool(guard))
    registry.register(FileEditTool(guard))
    registry.register(FileWriteTool(guard))


def _is_hidden_relative(path: str) -> bool:
    """相对路径中任一段以 '.' 开头即视为隐藏（与 file_list 的判定保持一致）。"""
    return any(part.startswith(".") for part in Path(path).parts)


def _build_diff_summary(
    display_path: str,
    old_content: str,
    new_content: str,
    *,
    mode: str,
    existed: bool,
    max_preview_chars: int = 4000,
) -> dict[str, Any]:
    """生成统一格式的 diff 摘要（预览文本 + 行数统计 + 风险级别）。

    `file_write` 与 `file_diff` 共用同一个函数，保证"预览"与"实写"给出的
    `diff_summary` 完全同构 —— 否则模型无法用预览的结果预判写入的影响。

    细节：
    - `keepends=True` 保留行尾，让 diff 能区分"最后一行有无换行"；
    - `a/`、`b/` 前缀沿用 git 风格的相对路径（`display_path` 已保证 POSIX 分隔符）；
    - 统计增减行时排除 `+++` / `---` 两个文件头，否则每次都会多算 2 行；
    - `operation` 用 `existed`（而非直接抄 `mode`）推断：create 落到已存在文件
      会在调用方被拒，因此这里"不存在 + 非 append"必然是真创建。
    """
    old_lines = old_content.splitlines(keepends=True)
    new_lines = new_content.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{display_path}",
            tofile=f"b/{display_path}",
            lineterm="",
        )
    )
    added_lines = sum(
        1
        for line in diff_lines
        if line.startswith("+") and not line.startswith("+++")
    )
    removed_lines = sum(
        1
        for line in diff_lines
        if line.startswith("-") and not line.startswith("---")
    )
    # lineterm="" 让 diff 各行不带换行符（便于行首判断），这里再补回来只为可读性。
    preview = "".join(_ensure_line_ending(line) for line in diff_lines)
    truncated_preview, preview_truncated = truncate_for_output(
        preview, max_preview_chars
    )
    operation = "append" if mode == "append" else "overwrite" if existed else "create"

    return {
        "operation": operation,
        "existed": existed,
        "old_bytes": len(old_content.encode("utf-8")),
        "new_bytes": len(new_content.encode("utf-8")),
        "added_lines": added_lines,
        "removed_lines": removed_lines,
        "changed": old_content != new_content,
        # 注意：内容相同（changed=False）时若 operation 是 overwrite，仍可能
        # 被判成 medium —— 判据只看"覆盖且删了行"，不看内容是否真变了。
        "risk_level": _diff_risk_level(operation, added_lines, removed_lines),
        "preview": truncated_preview,
        "preview_truncated": preview_truncated,
    }


def _diff_risk_level(
    operation: str,
    added_lines: int,
    removed_lines: int,
) -> str:
    """粗粒度风险分级：medium / low（刻意不产出 high）。

    判据有两条，都与"会不会误删用户已有内容"相关：
    - 覆盖写且有删除行 → medium（可能毁掉原有内容）；
    - 增删行合计 > 200 → medium（改动规模大，人审不过来）。
    其余为 low。当前没有任何路径返回 high：真正高危的动作（删除、git reset）
    不通过文件工具，而在 `command` 的 DESTRUCTIVE 档由权限策略要求确认（该档由
    分级器按命令内容判出，2026-11 起不再有独立的 `command_danger` 工具）。
    """
    if operation == "overwrite" and removed_lines:
        return "medium"
    if added_lines + removed_lines > 200:
        return "medium"
    return "low"


def _ensure_line_ending(line: str) -> str:
    """给 diff 行补行尾（跳过 difflib 的 `\\ No newline` 之类的无尾行）。"""
    return line if line.endswith("\n") else line + "\n"
