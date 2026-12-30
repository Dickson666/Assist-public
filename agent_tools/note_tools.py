"""备忘 / 清单工具：让模型把"记一下"落进独立存储，并能再查回来。

职责：
- `note_add`：新增一条备忘（LOCAL_WRITE）；
- `note_list`：列出备忘，支持按清单名 / 关键词过滤（READ_ONLY）。

关键设计不变量：
1. **工具面没有路径**：两个工具的 schema 里都不含任何路径/文件参数，输出里也
   不出现存储位置。存储位置只来自 `notes.path` 配置，由入口装配阶段注入
   `NoteStore`（测试模式切隔离库）——"不暴露真实文件指令和路径，只在独立存储
   范围内读写"由这条结构保证，而不是靠提示词约束模型。
2. **注册需要 store 实例**：`register_note_tools(registry, store)` 必须由调用方
   显式传入（与 `register_memory_tools` 同一取向；`build_default_registry()`
   不含本组工具）。三个入口（chat.py / web/server.py / webapp service.py）
   都在 `build_default_registry()` 之后、`build_mode_runtimes()` 之前注册——
   后者会把工具 schema 冻结进各模式的前缀快照。
3. **写入是 LOCAL_WRITE**：备忘会落盘并跨会话可见，默认策略下不自动执行；
   READ_ONLY 的 `note_list` 则可以放心自动放行。
4. **内容一致性**：`data` 里回传结构化记录（asdict）供 GUI / 上层消费，
   `content` 里给人话摘要——模型看 content，程序看 data。
5. **失败语义**：store 的 `ValueError`（空内容 / 超长）在本层转成 `ToolError`，
   让失败观测直接说人话（"备忘内容不能为空"），而不是套一层
   "工具执行失败：…"的前缀。

相关文档：docs/config-reference.md 的 `notes` 段、docs/development-progress.md 的工具集。
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime

from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolPermission,
    ToolResult,
    require_int_range,
)
from agent_tools.registry import ToolRegistry
from memory.notes import (
    DEFAULT_LIST_LIMIT,
    DEFAULT_LIST_NAME,
    Note,
    NoteStore,
)


def format_local_date(created_at: str) -> str:
    """把存储层的 UTC ISO8601 时间转成**本地日期**用于展示。

    存储保持 UTC（跨时区可比较、字典序即时间序），但列表是给人/模型看的：
    直接截 `[:10]` 会把 UTC+8 深夜记的备忘显示成"昨天"（实测踩过）。转换失败
    （历史脏数据等）回退到原始日期部分，绝不让一条展示把整轮列表搞挂。
    """
    try:
        return datetime.fromisoformat(created_at).astimezone().strftime("%Y-%m-%d")
    except (ValueError, TypeError, OSError):
        return str(created_at or "")[:10]


class NoteAddTool(BaseTool):
    """新增一条备忘（LOCAL_WRITE）。"""

    name = "note_add"
    description = (
        "把一条备忘或待办存进内置备忘录（独立存储，无需也不接受任何文件路径）。"
        "内容有长度上限（超长会被拒绝并提示）；相同内容重复添加会各生成新条目，"
        "本工具不去重。"
    )
    category = "notes"
    keywords = ("备忘", "清单", "待办", "记一下", "记下来", "帮我记", "note", "todo", "add")
    parameters_schema = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "备忘内容，一句话即可；首尾空白会被去掉。",
            },
            "list_name": {
                "type": "string",
                "description": (
                    "可选的清单名（如 购物 / 待办 / 灵感）；不填进 default 清单。"
                ),
            },
        },
        "required": ["text"],
        "additionalProperties": False,
    }
    permission = ToolPermission.LOCAL_WRITE

    def __init__(self, store: NoteStore) -> None:
        # store 必填（无默认值）：与记忆工具同一理由——不绑定调用方提供的库，
        # 测试隔离与配置化路径就都失效了。
        self.store = store
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        try:
            note = self.store.add(
                text=arguments["text"],
                # None / 空串都交给 store 归一成 default 清单。
                list_name=arguments.get("list_name") or DEFAULT_LIST_NAME,
            )
        except ValueError as exc:
            # store 的校验失败是"参数业务上不合法"（模型可改正后重试），
            # 转成 ToolError 让失败观测不带"工具执行失败"前缀。
            raise ToolError(str(exc)) from exc

        # 回显 id 与内容：id 是将来按条操作（完成/删除）的引用凭据。
        return ToolResult.ok(
            f"已保存备忘 #{note.id} [{note.list_name}] {note.text}",
            data={"note": asdict(note)},
        )


class NoteListTool(BaseTool):
    """列出备忘（READ_ONLY，可按清单名 / 关键词过滤）。"""

    name = "note_list"
    description = "列出内置备忘录里的备忘 / 待办；可按清单名或关键词过滤（新的在前）。"
    category = "notes"
    keywords = ("备忘", "清单", "待办", "看看备忘", "我的清单", "note", "todo", "list")
    parameters_schema = {
        "type": "object",
        "properties": {
            "list_name": {
                "type": "string",
                "description": "可选：只列这个清单（如 购物 / 待办）；不填列全部清单。",
            },
            "query": {
                "type": "string",
                "description": "可选关键词：只返回内容包含它的备忘（不分大小写）。",
            },
            "limit": {
                "type": "integer",
                "description": f"最多返回条数，默认 {DEFAULT_LIST_LIMIT}，上限 100。",
            },
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, store: NoteStore) -> None:
        self.store = store
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 快速失败（2026-11）：limit 越界报错注明 1..100，不再依赖 store 的静默钳制。
        limit = require_int_range(
            "limit",
            int(arguments.get("limit", DEFAULT_LIST_LIMIT)),
            minimum=1,
            maximum=100,
        )
        notes = self.store.list(
            list_name=arguments.get("list_name"),
            query=arguments.get("query"),
            limit=limit,
        )
        payload = [asdict(note) for note in notes]

        if not notes:
            # 空结果不是错误：模型据此决定要不要新建/换过滤条件。
            return ToolResult.ok("暂无符合条件的备忘。", data={"notes": payload})

        # 一行一条：id 是后续按条操作的凭据，清单名 + 本地日期给上下文，内容在后。
        lines = [
            f"#{note.id} [{note.list_name}] {format_local_date(note.created_at)} {note.text}"
            for note in notes
        ]
        return ToolResult.ok("\n".join(lines), data={"notes": payload})


def register_note_tools(
    registry: ToolRegistry,
    store: NoteStore,
) -> None:
    """注册 2 个备忘工具；`store` 必填（见模块 docstring 的不变量 2）。"""
    registry.register(NoteAddTool(store))
    registry.register(NoteListTool(store))


__all__ = ["Note", "NoteAddTool", "NoteListTool", "NoteStore", "register_note_tools"]
