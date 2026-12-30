"""重要记忆工具：让模型查看/新增/软删除 SQLite 里的长期记忆。

职责：
- `important_memory_types`：列出可用分类（让模型知道该往哪个桶里写）；
- `important_memory_list`：按分类列出记忆（可含已软删除的）；
- `important_memory_add`：新增一条记忆（LOCAL_WRITE）；
- `important_memory_delete`：软删除一条记忆（LOCAL_WRITE）。

关键设计不变量：
1. **分类与敏感级别的枚举在 import 时求值**（`sorted(MEMORY_TYPES)` 直接写进
   `parameters_schema`）。好处是模型看到的 enum 与存储层定义永远一致，不会出现
   "schema 里允许、store 拒绝"的漂移；代价是运行期修改 `MEMORY_TYPES` 不会
   反映到已构造的工具实例上。
2. **删除是软删除**：`store.delete()` 只把 `status` 从 active 改成 deleted，
   已删除的记忆默认不再注入上下文，但可用 `include_deleted=True` 找回。
   因此"找不到"的判据是"没有 active 状态的该 id"，而不是"id 不存在"。
3. **写入类工具是 LOCAL_WRITE 而非 READ_ONLY**：默认策略下它们不会被自动执行，
   需要配置 `tool_policy.require_confirmation_tools` 或 `auto_allow_permissions`
   里有 `local_write` 才放行 —— 长期记忆会持续影响后续会话，因此不该静默写入。
4. **注册需要 store 实例**：本模块的工具全部依赖 `ImportantMemoryStore`，
   所以 `register_memory_tools(registry, store)` 必须由调用方显式传入
   （`build_default_registry()` 不含记忆工具，见 `agent_tools/builtin.py`）。
   测试模式下 `chat.py` 会把 store 指向隔离库路径，避免污染真实记忆。
5. 内容一致性：`data` 里回传 `asdict(memory)` 供 GUI / 上层结构化消费，
   `content` 里给人话摘要 —— 两者不应混用（模型看 content，程序看 data）。

相关文档：docs/development-progress.md（Memory / Persona / Skill 一节，含"测试模式隔离
重要记忆库"的说明）。
"""

from __future__ import annotations

from dataclasses import asdict

from agent_tools.base import BaseTool, ToolArguments, ToolPermission, ToolResult
from agent_tools.registry import ToolRegistry
from memory.important import MEMORY_TYPES, SENSITIVITY_LEVELS, ImportantMemoryStore


class ImportantMemoryTypesTool(BaseTool):
    """列出可用记忆分类（无参数、只读）。"""

    name = "important_memory_types"
    description = "列出可用的重要记忆分类。"
    category = "memory"
    keywords = ("重要记忆", "记忆类型", "memory", "types", "分类")
    # additionalProperties=False 且 required 缺省：本工具不接受任何参数，
    # 模型多传参数会被基类直接拒绝（比静默忽略更容易纠正）。
    parameters_schema = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 排序后再输出：同一份集合每次得到同样的文本，便于测试与模型记忆。
        memory_types = sorted(MEMORY_TYPES)
        return ToolResult.ok(
            "\n".join(memory_types),
            data={"types": memory_types},
        )


class ImportantMemoryListTool(BaseTool):
    """按分类列出记忆（只读，可含已软删除项）。"""

    name = "important_memory_list"
    description = "列出 SQLite 中保存的重要记忆。"
    category = "memory"
    keywords = ("重要记忆", "查看记忆", "列出记忆", "memory", "list", "记住")
    parameters_schema = {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": sorted(MEMORY_TYPES),
                "description": "可选的重要记忆分类过滤条件。",
            },
            "include_deleted": {
                "type": "boolean",
                "description": "是否包含已软删除的重要记忆。",
            },
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, store: ImportantMemoryStore) -> None:
        # store 必填（无默认值）：记忆工具必须绑定到调用方提供的库，
        # 否则会莫名连到默认路径上，测试隔离也就失效了。
        self.store = store
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        memory_type = arguments.get("type")
        # 默认不列已删除项：软删除的语义就是"对正常使用不可见"，
        # 需要时显式索取（用于"我之前让你记住的 X 呢"这类追问）。
        include_deleted = arguments.get("include_deleted", False)
        memories = self.store.list(
            memory_type=memory_type,
            include_deleted=include_deleted,
        )
        # 结构化输出走 asdict，字段名与存储层保持一致，便于 GUI / 导出复用。
        payload = [asdict(memory) for memory in memories]

        if not memories:
            # 空结果不是错误：模型据此决定"要不要新增一条"。
            return ToolResult.ok("暂无重要记忆。", data={"memories": payload})

        lines = []
        for memory in memories:
            # 第一行给元数据（id 用于后续 delete，priority 影响注入顺序），
            # 第二行缩进给内容：多行内容不会与元数据行混淆。
            lines.append(
                f"{memory.id} [{memory.type}] status={memory.status} "
                f"sensitivity={memory.sensitivity} priority={memory.priority}"
            )
            lines.append(f"  {memory.content}")

        return ToolResult.ok("\n".join(lines), data={"memories": payload})


class ImportantMemoryAddTool(BaseTool):
    """新增一条重要记忆（LOCAL_WRITE）。"""

    name = "important_memory_add"
    description = "新增一条重要记忆。"
    category = "memory"
    keywords = ("重要记忆", "新增记忆", "保存记忆", "记住", "偏好", "不要", "memory", "add")
    parameters_schema = {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": sorted(MEMORY_TYPES),
                "description": "重要记忆分类。",
            },
            "content": {
                "type": "string",
                "description": "需要保存的重要记忆内容。",
            },
            "source": {
                "type": "string",
                "description": "记忆来源，默认 user_explicit。",
            },
            "sensitivity": {
                "type": "string",
                "enum": sorted(SENSITIVITY_LEVELS),
                "description": "敏感级别，默认 low。",
            },
            "confidence": {
                "type": "number",
                "description": "置信度，默认 1.0。",
            },
            "priority": {
                "type": "integer",
                "description": "注入优先级，默认 0。",
            },
        },
        "required": ["type", "content"],
        "additionalProperties": False,
    }
    permission = ToolPermission.LOCAL_WRITE

    def __init__(self, store: ImportantMemoryStore) -> None:
        self.store = store
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 默认值的取舍：
        # - source=user_explicit：只有"用户显式说的"才默认标成显式来源，
        #   模型自行推断出的记忆应显式传别的 source，便于日后甄别误记；
        # - sensitivity=low：默认不标敏感，避免把普通内容过度保护成不可注入；
        # - confidence=1.0：用户显式陈述默认可信度为满值。
        memory = self.store.add(
            memory_type=arguments["type"],
            content=arguments["content"],
            source=arguments.get("source", "user_explicit"),
            sensitivity=arguments.get("sensitivity", "low"),
            confidence=arguments.get("confidence", 1.0),
            priority=arguments.get("priority", 0),
        )
        # 回显 id 与内容：id 是后续软删除的唯一凭据，必须让模型看到。
        return ToolResult.ok(
            f"已保存重要记忆：{memory.id} [{memory.type}] {memory.content}",
            data={"memory": asdict(memory)},
        )


class ImportantMemoryDeleteTool(BaseTool):
    """软删除一条重要记忆（LOCAL_WRITE）。"""

    name = "important_memory_delete"
    description = "软删除一条重要记忆。"
    category = "memory"
    keywords = ("重要记忆", "删除记忆", "忘记", "memory", "delete", "forget")
    parameters_schema = {
        "type": "object",
        "properties": {
            "id": {
                "type": "string",
                "description": "需要删除的重要记忆 ID。",
            }
        },
        "required": ["id"],
        "additionalProperties": False,
    }
    # LOCAL_WRITE（而不是 DESTRUCTIVE）：软删除可恢复，且"让 agent 忘记某件事"
    # 恰恰是用户明确要求的常见操作；但仍需用户显式配置才自动执行。
    permission = ToolPermission.LOCAL_WRITE

    def __init__(self, store: ImportantMemoryStore) -> None:
        self.store = store
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        memory_id = arguments["id"]
        deleted = self.store.delete(memory_id)
        # 返回 False 的两种可能：id 不存在，或它已经是 deleted 状态。
        # 文案按"找不到 active 状态"表述，才能同时覆盖两种情况的真实语义。
        if not deleted:
            return ToolResult.fail(f"找不到 active 状态的重要记忆：{memory_id}")

        return ToolResult.ok(
            f"已删除重要记忆：{memory_id}",
            data={"id": memory_id, "deleted": True},
        )


def register_memory_tools(
    registry: ToolRegistry,
    store: ImportantMemoryStore,
) -> None:
    """注册 4 个记忆工具；`store` 必填（见模块 docstring 的不变量 4）。

    独立于 `register_system_tools()` 的函数：记忆工具需要 store 实例，
    而 store 的路径取决于运行模式（测试模式走隔离库），因此装配职责留给
    调用方（`chat.py` 在 `build_default_registry()` 之后调用本函数）。
    """
    registry.register(ImportantMemoryTypesTool())
    registry.register(ImportantMemoryListTool(store))
    registry.register(ImportantMemoryAddTool(store))
    registry.register(ImportantMemoryDeleteTool(store))
