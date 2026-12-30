"""工具注册表：注册、启停、schema 投影与统一调用入口。

职责：
- 保存 `name → BaseTool` 映射，作为"当前进程有哪些工具"的唯一真源；
- 提供两种对外投影：`specs()`（进 LLM 的 native tools 参数）、
  `list()/list_all()`（工具对象本身）；旧的精简描述投影（`summaries()` 与
  `*_for_plan` / `*_for_query` 系列）已随旧逐轮工具选择路径一起下线，
  参考实现搬到了 `旧版实现`；
- 作为调用边界把工具异常统一转成 `ToolResult.fail`，让 harness 侧永远不必
  处理异常（见 `invoke()` 的说明）。

关键设计不变量：
1. **顺序必须确定**：`list()` / `specs()` 一律按工具名排序输出。这不是风格问题
   而是正确性问题 —— 工具 schema 是会话前缀的一部分，顺序抖动会击穿 DeepSeek
   的前缀缓存（命中价约为未命中的 3%，见 docs/development-progress.md 的"会话级前缀快照"）。
   注意 `specs_for_names()` 是按**传入名字顺序**输出的，它服务于"已选定工具"
   场景，排序由调用方负责。
2. **禁用 ≠ 注销**：`disable()` 只把名字放进 `_disabled` 集合（工具对象仍在
   `_tools` 里，GUI 管理后台靠 `list_all()` + `is_disabled()` 展示与回滚），
   因此禁用会立刻从 `specs()` 中消失、但可 `enable()` 恢复；`unregister()`
   才是真正移除。已冻结的会话前缀不会因中途禁用而改变。
3. `invoke()` 吞掉 `KeyError` / `ToolError` 并返回失败结果，而不是上抛：这是
   "有请求必有观测"链路的第一道保证（下一道是 `harness.broker.ToolBroker`）。
   工具内部的意外异常不在本层兜底，仍会向上冒泡由 broker 兜底转成失败观测。

相关文档：docs/development-progress.md（前缀 profile 与工具集）、
README.md（本模块在整体结构中的位置）。
"""

from __future__ import annotations

from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolParameterError,
    ToolResult,
)
from agent_tools.selector import ToolSelector


class ToolRegistry:
    """工具注册与分发层：本进程的工具集合 + 统一的调用/投影入口。

    实例通常在启动时构造一次（`build_default_registry()`），随后被
    `RegistryToolExecutor` / `RegistrySpecProvider` / 权限策略共享；因此这里
    不持有任何请求级状态，方法都是幂等的（除注册/启停这类显式变更操作外）。
    """

    def __init__(self) -> None:
        # _tools：已注册工具对象；_disabled：仅"停用"的名字集合（见模块 docstring
        # 的不变量 2：两者是不同的生命周期）。
        self._tools: dict[str, BaseTool] = {}
        self._disabled: set[str] = set()

    def register(self, tool: BaseTool) -> None:
        """注册一个工具；重名直接报错而不是覆盖。

        重名静默覆盖会让"某个工具莫名消失/换实现"难以定位（工具集来自多个
        `register_*_tools` 函数），因此宁可在启动期硬失败。
        """
        if tool.name in self._tools:
            raise ValueError(f"工具已注册：{tool.name}")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        """彻底移除工具；返回是否真的移除了。

        同时清理 `_disabled`，避免"移除后残留禁用标记、重新注册时工具直接不可见"
        这种幽灵状态。名字不存在时返回 False（不抛异常，便于批量清理）。
        """
        self._disabled.discard(name)
        return self._tools.pop(name, None) is not None

    def disable(self, name: str) -> bool:
        """停用工具（保留注册）；名字不存在时返回 False。

        停用后：`get()` 会抛 KeyError、`list()` / `specs()` 不再包含它 ——
        也就是说模型在下一次构造 prefix 时看不到这个工具。
        """
        if name not in self._tools:
            return False
        self._disabled.add(name)
        return True

    def enable(self, name: str) -> bool:
        """恢复被停用的工具；返回 False 表示它本来就没被停用。

        注意返回值语义是"状态是否发生变化"，而不是"工具是否存在"：对一个从未
        停用过的名字调用会返回 False。
        """
        if name not in self._disabled:
            return False
        self._disabled.discard(name)
        return True

    def is_disabled(self, name: str) -> bool:
        """查询停用状态（GUI 管理后台用它区分"未注册"与"已停用"）。"""
        return name in self._disabled

    def get(self, name: str) -> BaseTool:
        """按名字取工具；停用与不存在都抛 KeyError，但错误文案不同。

        文案要能区分两种情况：停用是"配置/管理动作"，不存在通常是"模型瞎编了
        工具名"，排障时看的是同一句话，所以这里把原因写清楚。
        """
        if name in self._disabled:
            raise KeyError(f"工具已被禁用：{name}")
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"找不到工具：{name}") from exc

    def list(self) -> list[BaseTool]:
        """按名字排序返回**可用**工具（不含被停用的）。

        排序是为了让 schema 前缀字节稳定，见模块 docstring 的不变量 1。
        """
        return [
            self._tools[name]
            for name in sorted(self._tools)
            if name not in self._disabled
        ]

    def list_all(self) -> list[BaseTool]:
        """按名字排序返回**全部**已注册工具（含被停用的），供管理界面使用。"""
        return [self._tools[name] for name in sorted(self._tools)]

    def specs(self) -> list[dict]:
        """可用工具的完整 spec 列表（进 LLM 的 native tools 参数）。"""
        return [tool.tool_spec() for tool in self.list()]

    def specs_for_names(self, names: list[str]) -> list[dict]:
        """按给定名字取 spec，**保持传入顺序**并按首次出现去重。

        与 `specs()` 的区别：这里不做排序，因为调用方（`RegistrySpecProvider`）
        已经冻结了自己的工具名单顺序，排序反而会打乱它的稳定性。未注册/已停用
        的名字被静默跳过 —— 名单可能来自落盘的会话状态，重启后工具集变化不应
        让整个前缀构造失败。
        """
        specs: list[dict] = []
        seen: set[str] = set()
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            try:
                specs.append(self.get(name).tool_spec())
            except KeyError:
                continue
        return specs

    def select_tools(
        self,
        query: str,
        *,
        max_tools: int = 6,
    ) -> list[BaseTool]:
        """按查询关键词挑选工具子集（每次新建一个选择器，无状态）。

        当前主路径（LoopEngine）**不做逐轮工具选择** —— 全量 schema 静态进前缀。
        本方法服务于 CLI 的 `/tools for <query>` 展示与旧选择器路径/测试。
        """
        return ToolSelector(max_tools=max_tools).select(self.list(), query).tools

    def invoke(
        self,
        name: str,
        arguments: ToolArguments | None = None,
    ) -> ToolResult:
        """调用工具的**唯一**外部入口：异常在此收敛为失败结果。

        契约：本方法不向外抛异常。两类失败被转成 `ToolResult.fail`：
        - `KeyError`：工具不存在或已停用（`get()` 抛出）；
        - `ToolError`：参数校验失败或工具自身报告的失败（`BaseTool.invoke` 抛出）。

        两者都把工具名写进 `metadata["tool"]` —— 失败观测要能看出是哪个工具挂了。
        工具内部的意外异常（非 ToolError）不在这里吞：留给
        `harness.adapters.RegistryToolExecutor` / `ToolBroker` 兜底，以便带上
        异常类型名（`TypeError: ...`）便于定位真的代码缺陷。
        """
        try:
            return self.get(name).invoke(arguments)
        except KeyError as exc:
            return ToolResult.fail(
                str(exc),
                data={"error_code": "unknown_tool"},
                metadata={"tool": name},
            )
        except ToolParameterError as exc:
            # 参数错误与执行错误分开编码（2026-11 跨工具共性修复）：前者模型
            # 改参数即可重试，后者通常需要换做法——机器可读，不必解析中文文案。
            return ToolResult.fail(
                str(exc),
                data={"error_code": "invalid_arguments"},
                metadata={"tool": name},
            )
        except ToolError as exc:
            # 工具自带的结构化负载（ToolError(data=...)）优先于通用兜底码。
            return ToolResult.fail(
                str(exc),
                data=exc.data or {"error_code": "tool_error"},
                metadata={"tool": name},
            )
