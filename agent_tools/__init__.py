"""agent_tools 包入口：把工具框架的全部公开类型聚合成一个 import 面。

职责：
- 对外只暴露这一层：`chat.py`、`web/server.py`、`webapp/backend/app/service.py`
  都从 `agent_tools` 直接 import，不需要知道某个类具体住在哪个子模块；
- `__all__` 是"包公开 API"的声明，同时被 `from agent_tools import *` 与文档/
  静态检查工具使用。

组织约定（新增工具时按此归位）：
- 契约与基类 → `agent_tools.base`；
- 注册表与选择器 → `registry` / `selector`；
- 具体工具按领域分文件：`file_tools` / `command_tools` / `git_tools` /
  `memory_tools` / `note_tools` / `calc_tools` / `trace_tools` / `web_tools` /
  `vision_tools` / `task_tools`（`web_tools` 只剩 `web_fetch` / `web_search`
  两个工具壳；搜索实现 2026-11 已拆到 `agent_tools/web_search/` 包：
  `foundation` / `providers` / `routing` / `ranking`）；
- 装配入口 → `builtin.build_default_registry`（+ `system_tools` 的系统工具集）。

注意几点容易误解的地方：
1. `ToolPlan` 相关方法（`ToolSelector.select_for_plan`、`ToolRegistry.*_for_plan`）
   属于**已下线的旧规划子系统**，2026-11 已整体搬出本包、迁入
   `旧版实现`；本包不再导出它们，工具规划本身不可用
   （见 AGENTS.md 与 docs/development-progress.md）。
2. `WorkspacePathGuard` 也是公开导出：测试与独立装配需要自己构造守卫。
3. `__all__` 的顺序**不代表**任何语义或优先级（也不是严格字典序），
   不要依据它推断工具优先级；工具在 prompt 里的顺序由
   `ToolRegistry.list()` 的按名排序决定（前缀缓存要求字节稳定）。
4. 记忆工具（`register_memory_tools`）需要 `ImportantMemoryStore` 实例，
   因此不在 `build_default_registry()` 里注册，由调用方单独装配。
5. **`task_tools` 刻意不在本模块 re-export**（它连 store 依赖都没有，属于另一类
   原因）：`task_tools` 依赖 `agent.task_service` → `agent.task_orchestrator` →
   `harness.adapters`，而 `harness.adapters` 又 `from agent_tools.registry import
   ToolRegistry`。一旦本模块在 import 期把它拉起来，就构成
   `agent_tools → agent → harness.adapters → agent_tools` 的循环：任何"先经过
   harness"的入口（`import harness.adapters`、`import agent.task_session`）都会撞上
   `partially initialized module 'harness.adapters'`（2026-10 实测复现）。需要
   `task` 工具的调用方请直接 `from agent_tools.task_tools import register_task_tools`
   —— 与 `harness/adapters.py` 里把 `ToolPlan` 收进 `TYPE_CHECKING` 是同一处置口径。

相关文档：docs/development-progress.md（工具集）、docs/config-reference.md（`workspace` /
`tool_policy` / `vision`）。
"""

from agent_tools.base import (
    BaseTool,
    ToolError,
    ToolParameterError,
    ToolPermission,
    ToolResult,
)
from agent_tools.builtin import EchoTool, build_default_registry
from agent_tools.calc_tools import CalcTool, register_calc_tools
from agent_tools.command_tools import (
    CommandTool,
    PythonRunTool,
    describe_shell_environment,
    register_command_tools,
)
from agent_tools.github_tools import GitHubTool, register_github_tools
from agent_tools.file_tools import (
    FileDiffTool,
    FileEditTool,
    FileListTool,
    FileReadTool,
    FileSearchTool,
    FileWriteTool,
    WorkspacePathGuard,
    register_file_tools,
)
from agent_tools.git_tools import (
    GitBranchTool,
    GitDiffTool,
    GitLogTool,
    GitShowTool,
    GitStatusTool,
    register_git_tools,
)
from agent_tools.memory_tools import (
    ImportantMemoryAddTool,
    ImportantMemoryDeleteTool,
    ImportantMemoryListTool,
    ImportantMemoryTypesTool,
    register_memory_tools,
)
from agent_tools.note_tools import (
    NoteAddTool,
    NoteListTool,
    register_note_tools,
)
from agent_tools.registry import ToolRegistry
from agent_tools.selector import ToolSelection, ToolSelector
from agent_tools.system_tools import register_system_tools
from agent_tools.trace_tools import (
    LogFormatTool,
    TraceListTool,
    TraceShowTool,
    register_trace_tools,
)
from agent_tools.web_search.providers import (
    BaiduQianfanSearchEngine,
    BochaSearchEngine,
    BraveSearchEngine,
    DoubaoSearchEngine,
    ExaSearchEngine,
    SerperSearchEngine,
    TavilySearchEngine,
)
from agent_tools.web_search.routing import RoutingSearchEngine, create_search_engine
from agent_tools.web_search.foundation import SearchEngine, SearchResult
from agent_tools.web_tools import (
    WebFetchTool,
    WebSearchTool,
    register_web_tools,
)


# 公开 API 清单（顺序无语义，见模块 docstring 第 3 点）。
# 需要重排时请注意：任何"为了整齐"的顺序调整都属于代码改动，会影响
# `from agent_tools import *` 的导入顺序与 AST 摘要校验。
__all__ = [
    "BaseTool",
    "BaiduQianfanSearchEngine",
    "BochaSearchEngine",
    "BraveSearchEngine",
    "CalcTool",
    "CommandTool",
    "describe_shell_environment",
    "EchoTool",
    "FileListTool",
    "FileDiffTool",
    "FileEditTool",
    "FileReadTool",
    "FileSearchTool",
    "FileWriteTool",
    "GitBranchTool",
    "GitDiffTool",
    "GitLogTool",
    "GitShowTool",
    "GitStatusTool",
    "GitHubTool",
    "LogFormatTool",
    "ImportantMemoryAddTool",
    "ImportantMemoryDeleteTool",
    "ImportantMemoryListTool",
    "ImportantMemoryTypesTool",
    "NoteAddTool",
    "NoteListTool",
    "PythonRunTool",
    "RoutingSearchEngine",
    "DoubaoSearchEngine",
    "ExaSearchEngine",
    "TraceListTool",
    "TraceShowTool",
    "ToolError",
    "ToolParameterError",
    "ToolPermission",
    "ToolRegistry",
    "ToolResult",
    "ToolSelection",
    "ToolSelector",
    "WebFetchTool",
    "WebSearchTool",
    "WorkspacePathGuard",
    "SearchEngine",
    "SearchResult",
    "SerperSearchEngine",
    "TavilySearchEngine",
    "build_default_registry",
    "register_calc_tools",
    "register_command_tools",
    "register_github_tools",
    "register_file_tools",
    "register_git_tools",
    "register_memory_tools",
    "register_note_tools",
    "register_system_tools",
    "register_trace_tools",
    "register_web_tools",
    "create_search_engine",
]
