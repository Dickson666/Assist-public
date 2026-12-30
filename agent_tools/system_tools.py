"""系统工具装配：一次性注册命令 / git / 文件 / trace / web / vision 六类工具。

职责：
- 作为"工具集装配点"，把散落在各 `register_*_tools` 里的工具收拢成一个调用；
- 只做装配，不含任何工具逻辑（真正的边界判定在 `WorkspacePathGuard` 与
  `BaseTool` 里）。

关键设计不变量：
1. **一个守卫实例喂给所有需要路径的工具**：`WorkspacePathGuard` 在这里构造一次，
   然后传给 command / git / file / trace / vision。这样"工作区根、允许读/写根、
   受保护路径"只有一份真源 —— 若各类工具各造一个 guard，很容易出现"文件工具
   拦住了、命令工具却放行"的分裂边界。
2. **web 工具不接守卫**：`web_fetch` / `web_search` 只访问网络、不碰工作区路径，
   因此 `register_web_tools(registry)` 不需要 guard（它自带 URL 校验：
   仅 http/https、挡 localhost 与私有/回环/链路本地地址）。
3. **vision 是可选的**：`vision_client` 为 None 时 `register_vision_tools` 直接
   返回，`image_view` 不会出现在注册表里 —— 无视觉模型时不给模型一个必然失败的
   工具（见 docs/config-reference.md 的 `vision` 段）。
4. **记忆工具不在这里**：`important_memory_*` 需要 store 实例，由
   `register_memory_tools()` 单独注册（见 `agent_tools/builtin.py`）。

相关文档：docs/development-progress.md（工具集清单）、docs/config-reference.md
（`workspace` / `vision`）。
"""

from __future__ import annotations

from pathlib import Path

from agent_tools.command_tools import CommandTool, register_command_tools
from agent_tools.file_tools import WorkspacePathGuard, register_file_tools
from agent_tools.git_tools import register_git_tools
from agent_tools.registry import ToolRegistry
from agent_tools.trace_tools import register_trace_tools
from agent_tools.vision_tools import register_vision_tools
from agent_tools.web_tools import register_web_tools
from llm import BaseLLM


def register_system_tools(
    registry: ToolRegistry,
    *,
    workspace_root: str | Path | None = None,
    allowed_read_roots: list[str | Path] | None = None,
    allowed_write_roots: list[str | Path] | None = None,
    protected_paths: list[str | Path] | None = None,
    protected_read_paths: list[str | Path] | None = None,
    protected_write_paths: list[str | Path] | None = None,
    trace_log_path: str | Path | None = None,
    vision_client: BaseLLM | None = None,
    vision_max_image_bytes: int = 32 * 1024 * 1024,
    vision_allowed_formats: tuple[str, ...] = (
        "jpg",
        "jpeg",
        "png",
        "gif",
        "webp",
    ),
    use_files_api: bool = False,
    search_config: object | None = None,
) -> None:
    """注册全部系统工具；参数全部透传给对应的 `register_*_tools`。

    `CommandTool` 在本模块被 import，但实际注册发生在
    `register_command_tools` 内部（此处 import 只用于保持"系统工具集"这一层的
    import 清单完整）。

    各参数的分工：
    - `workspace_root` / `allowed_*_roots` / `protected_*_paths` → 只进
      `WorkspacePathGuard`（一次构造，多类工具共享）；
    - `trace_log_path` → 只影响 `TraceListTool` / `TraceShowTool` 读取的
      JSONL 路径（缺省 `logs/agent_traces.jsonl`）；
    - `vision_*` / `use_files_api` → 只影响 `image_view`；
    - `search_config` → 只影响 `web_search` 的搜索链构成（`config.search` 段；
      `None` = 内置默认链，见 `create_search_engine`）。
    """
    # 全模块唯一的守卫实例：后续所有需要路径判定的工具都复用它（不变量 1）。
    path_guard = WorkspacePathGuard(
        workspace_root,
        allowed_read_roots=allowed_read_roots,
        allowed_write_roots=allowed_write_roots,
        protected_paths=protected_paths,
        protected_read_paths=protected_read_paths,
        protected_write_paths=protected_write_paths,
    )
    register_command_tools(registry, path_guard=path_guard)
    register_git_tools(registry, path_guard=path_guard)
    register_file_tools(
        registry,
        path_guard=path_guard,
    )
    register_trace_tools(
        registry,
        trace_log_path=trace_log_path,
        path_guard=path_guard,
    )
    # web 工具不接触工作区路径，因此不传 guard（不变量 2）。
    register_web_tools(registry, search_config=search_config)
    register_vision_tools(
        registry,
        vision_client=vision_client,
        path_guard=path_guard,
        max_image_bytes=vision_max_image_bytes,
        allowed_formats=vision_allowed_formats,
        use_files_api=use_files_api,
    )
