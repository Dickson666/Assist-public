"""默认工具注册表的组装入口。

职责：
- `EchoTool`：最小可用的调试工具（原样回显文本），用于验证"模型 → 工具调用 →
  观测回灌"整条链路是否打通，不产生任何副作用；
- `build_default_registry()`：把 CLI（`chat.py`）与 GUI（`web/server.py`、
  `webapp/backend/app/service.py`）共用的工具集装进一个 `ToolRegistry`。

边界：
- 本函数**只**注册 EchoTool、`calc` 与 `register_system_tools()` 里的系统工具
  （命令 / git / 文件 / trace / web / vision）。**记忆工具不在其中**：
  `important_memory_*` 需要 `ImportantMemoryStore` 实例与落盘路径（测试模式下
  还要换成隔离库），必须由调用方在拿到本函数的 registry 之后另行
  `register_memory_tools(registry, store)`（见 `chat.py` 的启动装配）。
- vision 工具是**条件注册**：`vision_client` 为 None（未配置 `vision` 段）时
  `register_vision_tools` 直接返回，因此 `image_view` 在无视觉模型时根本不会
  出现在 registry 里 —— 这是有意的，避免模型调用一个必然失败的工具。
- workspace 安全参数一路透传给 `WorkspacePathGuard`（文件 / 命令 / git / trace /
  vision 工具共享同一个 guard 实例），保证"越界路径"在一个地方被统一拦截。

相关文档：docs/config-reference.md（`workspace` / `vision` / `tool_policy`）、
docs/development-progress.md（工具集清单）。
"""

from __future__ import annotations

from pathlib import Path

from agent_tools.base import BaseTool, ToolArguments, ToolResult
from agent_tools.calc_tools import register_calc_tools
from agent_tools.github_tools import register_github_tools
from agent_tools.registry import ToolRegistry
from agent_tools.system_tools import register_system_tools
from llm import BaseLLM


class EchoTool(BaseTool):
    """回显工具：把 `text` 原样返回，用于探测工具调用链路是否可用。

    刻意保持"无副作用 + 必然成功"：只有这样才能把"模型没发出工具调用"与
    "工具执行失败"区分开。`category = "debug"` 还有一个副作用 —— `ToolSelector`
    的 fallback 分支会在没有任何关键词命中时优先挑 general / debug 类工具，
    因此它也承担"无关请求时的安全兜底选项"。
    """

    name = "echo"
    description = "返回传入的文本，用于验证工具调用链路。"
    category = "debug"
    keywords = ("echo", "debug", "测试", "调试", "验证")
    # additionalProperties=False：多传字段直接报错，而不是静默忽略 ——
    # 模型把别的工具参数带过来时，报错比吞掉更容易让它自我纠正。
    parameters_schema = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "需要原样返回的文本。",
            }
        },
        "required": ["text"],
        "additionalProperties": False,
    }

    def run(self, arguments: ToolArguments) -> ToolResult:
        # text 是必填项且已通过 schema 校验，因此可以直接下标取值。
        text = arguments["text"]
        # content 与 data 都给同一份文本：content 给模型看，data 给下游结构化消费。
        return ToolResult.ok(text, data={"text": text})


def build_default_registry(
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
    github_token: str = "",
    search_config: object | None = None,
) -> ToolRegistry:
    """组装默认工具注册表（不含记忆工具，见模块 docstring 的边界说明）。

    参数全部是关键字参数且都有默认值，方便测试里 `build_default_registry()`
    一句构造出"以当前工作目录为工作区"的注册表；生产路径由 `chat.py` /
    `web/server.py` 从 `config.json` 传入真实配置。

    `protected_paths` 是旧兼容字段（写保护），`protected_read_paths` /
    `protected_write_paths` 是新字段；三者的合并规则在 `WorkspacePathGuard`
    里，本函数只做透传，不做任何路径解析或默认值填充。

    `search_config` 是 `config.json` 的 `search` 段（`config.SearchConfig`），
    透传给 `web_search` 的搜索链构造；不传 = 内置默认链（`bing_rss` 不在其中）。
    """
    registry = ToolRegistry()
    # EchoTool 独立注册：它不属于任何一类系统工具，是链路自检用的。
    registry.register(EchoTool())
    # calc 同层注册：无状态、无配置依赖的只读工具，不需要 store，因此放进
    # 默认注册表即可让三个入口（chat / web / webapp）在 build_mode_runtimes
    # 之前拿到它（模式前缀快照要固化 schema）；voice 模式经 tool_names 显式可见。
    register_calc_tools(registry)
    register_system_tools(
        registry,
        workspace_root=workspace_root,
        allowed_read_roots=allowed_read_roots,
        allowed_write_roots=allowed_write_roots,
        protected_paths=protected_paths,
        protected_read_paths=protected_read_paths,
        protected_write_paths=protected_write_paths,
        trace_log_path=trace_log_path,
        vision_client=vision_client,
        vision_max_image_bytes=vision_max_image_bytes,
        vision_allowed_formats=vision_allowed_formats,
        use_files_api=use_files_api,
        search_config=search_config,
    )
    # github_api：平台面（issues/PR）单工具；token 的 config 源经入口注入，
    # env 源（GITHUB_TOKEN）在调用时读取——两者都空时调用前报错。
    register_github_tools(registry, config_token=github_token)
    return registry
