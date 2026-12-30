"""会话级前缀快照（阶段 7：前缀工程 / profile 快照）。

背景：DeepSeek 上下文缓存按请求前缀命中（命中价约为未命中的 3%）。前缀
一致性只在单一会话内、常规条件下保持：跨会话允许有意的变化（例如在新会话
中调整工具优先级/顺序）。本模块在**会话开始时**把静态前缀输入固化成不可变
快照，会话中所有请求复用，不受磁盘文件更新 / 注册表变化影响——防止"文件
更新损坏前缀"。

覆盖范围（tool_call 段序 system → safety → 全量 tool schema → 动态区 →
user 中真正静态的三段）：system_prompt、safety_boundary、全量工具 schema
（冻结序列化）。技能/记忆/约束等动态内容不在快照内——其中 skill 目前每次
用户消息都从磁盘重读（skills/filesystem.py glob+read_text），会导致会话中
前缀变化，属已知问题，留待后续重构（见 内部重构记录
阶段 7 遗留）。
"""

from __future__ import annotations

import copy
import json
from typing import Any, Iterable


def _sort_value(value: Any) -> Any:
    """递归稳定化：dict 键按字母排序，列表逐项稳定化（列表顺序保持不变）。"""
    if isinstance(value, dict):
        return {key: _sort_value(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sort_value(item) for item in value]
    return value


def freeze_tool_specs(specs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """冻结工具 schema：按 name 排序 + 递归键排序 + 深拷贝。

    同一逻辑内容无论内部构造顺序如何，产生完全相同的字节表示；返回值为
    独立深拷贝，调用方后续修改不会影响快照。
    """
    frozen: list[dict[str, Any]] = []
    for spec in sorted(specs, key=lambda item: str(item.get("name") or "")):
        frozen.append(_sort_value(copy.deepcopy(dict(spec))))
    return frozen


class PrefixProfile:
    """会话级前缀快照：system / safety / 全量工具 schema 在会话开始时固化。

    会话中 PromptContextBuilder 构建 tool_call 前缀时复用本快照：
    - system_prompt / safety_boundary / tool_specs 不再随外部变化；
    - tool_specs 已排序冻结，字节确定（支撑缓存前缀命中）。
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        safety_boundary: str,
        tool_use_prompt: str,
        tool_specs: Iterable[dict[str, Any]],
    ) -> None:
        self.system_prompt = system_prompt
        self.safety_boundary = safety_boundary
        self.tool_use_prompt = tool_use_prompt
        # 深拷贝 + 冻结：会话内注册表/文件变化不影响本快照。
        self._tool_specs = freeze_tool_specs(tool_specs)

    @property
    def tool_specs(self) -> list[dict[str, Any]]:
        """冻结后的工具 schema（深拷贝视图，调用方修改不影响快照）。

        每次访问都深拷贝：schema 列表会被传进 builder 参与序列化，任何就地修改（例如插入
        排序、补字段）都会静默改写会话前缀。拷贝成本相对一次 LLM 调用可以忽略。
        """
        return copy.deepcopy(self._tool_specs)

    def prefix_bytes(self) -> bytes:
        """静态前缀三段的规范字节（供缓存命中诊断 / 测试）。

        与 PromptContextBuilder._build_tool_call_sections 的段序对齐：
        system → safety → tool schema。

        注意这**不是**真正上网的字节：这里用紧凑分隔符 `(",", ":")` 序列化，而实际进 prompt
        的 schema 是 `indent=2, sort_keys=True`（见 prompt/builder.py）。因此本方法只保证
        "同一逻辑前缀 → 同一摘要字节"，用途是比对与诊断，不要拿它当 wire 格式的金标准。
        """
        payload = {
            "system_prompt": self.system_prompt,
            "safety_boundary": self.safety_boundary,
            "tool_schema": self._tool_specs,
        }
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
