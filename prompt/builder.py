"""prompt 装配器：把各类内容装配成本轮要发给模型的 messages。

职责：**唯一**的 prompt 装配实现——三个入口（chat.py / web/server.py / webapp 后端）都经过
它，负责段序、段内容包装与预算裁剪。

两种模式（`PromptBuildInput.mode`）：

- `"tool_call"`（当前主路径，harness 的 `PromptParts` 固定传它）：段序为
  system → safety → **人格（full_persona）** → **全量工具 schema（静态）** → 硬性边界
  记忆 → 约束 → 当前用户消息。**不注入对话摘要与最近消息**：工具决策阶段只需要
  "能做什么 + 不许做什么"，历史散文塞进去既浪费预算又干扰工具选择。人格段是 2026-09
  的需求方决策（此前以"干扰工具选择"为由不注入）：排在工具 schema 之前；人格更新
  已同步移至会话结束（post_turn.update_persona_at_session_end），人格段在会话内
  严格稳定、前缀缓存不受影响（evolving 无长度上限，见 persona/profile.py）。
  该模式的例外（也是历史注入的唯一通路）：会话历史由 harness 从记录层注入——
  `harness/context.py::insert_history_before_current_turn` 把翻译后的历史插到"最后一条 user
  消息之前"。记录层 append-only，于是第 N 轮的提示词字节是第 N+1 轮的前缀，前缀缓存能一路
  命中；本 builder 因此不再自己渲染最近消息。
- `"voice"`（voice 模式的分派键，2026-09 落地）：与 tool_call **逐字节同序**，本分支
  只是把"模式 → 段序"的分派通路留着（`agent_modes` 的 `builder_mode` 白名单 + 配置
  白名单），将来 voice 需要专属段序时在 `_build_voice_sections` 内演进。
  【2026-09 变更】它此前的唯一差异是"不注入技能段"，而技能段本身已随技能选择一起
  下线（见下条），于是两个模式现在完全同序。
- `"full"`（旧组装顺序，保留给预览工具 / 测试 / 非 harness 调用方）：system → safety →
  persona → 重要记忆 → 对话摘要 → 约束 → 最近消息 → 当前消息 → 工具 schema。

【2026-09 下线】**技能段（`selected_skills`）已删除**：技能不再参与自动选择，模块
`skills.planner` / `skills.selector` 与 `prompt/skill_plan.prompt` 一并移除，仓库里只
保留技能文本（`skills/<name>/SKILL.md`）供人查看。原因见 `skills/__init__.py`：
逐轮选择会让前缀区的技能集合每轮变化，直接击穿前缀缓存。

关键设计不变量：

1. **静态前缀在前、易变内容在后**：工具 schema 是全量且序列化冻结的（`sort_keys=True`），
   必须排在任何随会话变化的内容之前；段序一旦调整就会改变前缀字节、击穿缓存。
2. **预算裁剪只丢"可再生"的段**：裁剪顺序为历史消息 → 对话摘要 → 重要记忆；system /
   safety / 工具 schema / 当前用户消息**永不裁剪**——宁可超预算，也不能发出一个没有安全边界
   或没有工具定义的请求。
3. **重要记忆与约束去重**：`active_constraints` 是从摘要里拆出来的，注入前会滤掉已出现在
   重要记忆文本中的条目（见 `build_active_constraints_section`）。
4. **段名是契约**：`recent_message_{i}` 前缀，以及
   `important_memory` / `conversation_summary` 等名字都被裁剪逻辑按字面
   引用，改名必须同步改 `_apply_budget`。

相关文档：README.md（Prompt 一节）、内部重构记录（阶段 7 前缀
工程）、docs/development-progress.md（"前缀 profile"一段）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from cost.estimator import estimate_messages_tokens
from llm import Message
from persona import PersonaProfile
from prompt.sections import PromptSection


@dataclass(frozen=True)
class PromptBudget:
    """装配预算；两个字段**都为 None 表示不设限**。

    - `max_characters`：按 `PromptSection.characters`（Python 字符数，非字节）计；
    - `max_estimated_tokens`：按 `cost.estimator` 的粗估计计。

    两者是"或"关系：任一维超限就触发裁剪。注意 0 与 None **不等价**——0 会让任何非空 prompt
    都判为超预算，调用方要用 None 表示"不限制"（见 prompt/assembler.py 的真值判断）。
    """

    max_characters: int | None = None
    max_estimated_tokens: int | None = None


@dataclass(frozen=True)
class PromptBuildInput:
    """一次装配的全部输入（各入口把自己的配置摊平到这里）。

    字段按用途分组：
    - 静态前缀来源：`persona_profile`（仅 full 模式用）、`system_prompt`、`tool_use_prompt`、
      `selected_tool_specs`；
    - 动态内容：`important_memory_context`、`conversation_summary`、`active_constraints`、
      `recent_messages`；
    - 本轮输入：`user_message`；
    - 装配控制：`mode`（`full` / `tool_call`）、`budget`。
    """

    persona_profile: PersonaProfile
    system_prompt: str
    user_message: str
    mode: str = "full"
    important_memory_context: str = ""
    conversation_summary: str = ""
    active_constraints: list[str] = field(default_factory=list)
    recent_messages: list[Message] = field(default_factory=list)
    tool_use_prompt: str = ""
    selected_tool_specs: list[dict] = field(default_factory=list)
    budget: PromptBudget | None = None


@dataclass(frozen=True)
class PromptBuildResult:
    """装配结果：messages 与逐段明细。

    `sections` 与 `messages` 一一对应（同序同长），因此"模型看到几条消息"与"明细里有几段"
    永远一致——这是 `tools/preview_prompt.py` 的展示可信的前提。
    """

    messages: list[Message]
    sections: list[PromptSection]

    @property
    def characters(self) -> int:
        """各段字符数之和（与 `PromptSection.characters` 同口径）。"""
        return sum(section.characters for section in self.sections)

    @property
    def estimated_tokens(self) -> int:
        """按 messages **整体重新估算**的 token 数。

        它与 `sum(section.estimated_tokens)` 不是同一算法（逐段估 vs 整体估），数值可能略有
        出入；这里刻意选整体估，因为它更接近真实请求的计费口径。
        """
        return estimate_messages_tokens(self.messages)

    def section_summaries(self) -> list[dict]:
        """逐段导出行，供 `tools/preview_prompt.py` 打印来源与体积。

        只导出元信息（段名 / role / 来源 / 字符数 / 估算 token），不含正文——正文由调用方从
        messages 里看，避免同一份内容在输出里出现两遍。
        """
        return [
            {
                "name": section.name,
                "role": section.role,
                "source": section.source,
                "characters": section.characters,
                "estimated_tokens": section.estimated_tokens,
            }
            for section in self.sections
        ]


class PromptContextBuilder:
    """把 `PromptBuildInput` 装配成一轮对话的完整 messages。

    无状态：所有方法只依赖入参，实例可安全复用（`TemplatePromptAssembler` 与各入口都复用同一
    实例）。除 `build()` 之外，`build_*_section()` 这些"单段构造函数"是公开的，供需要自行
    组合段序的调用方使用。
    """

    def build(self, build_input: PromptBuildInput) -> PromptBuildResult:
        """装配 messages：先把全部段构造出来，再统一做预算裁剪。

        先建全段再裁剪是有必要的：预算判断需要知道"全量段长什么样"，否则无从决定丢谁。
        """
        sections = self._build_sections(build_input)
        sections = self._apply_budget(sections, build_input.budget)

        return PromptBuildResult(
            messages=[section.to_message() for section in sections],
            sections=sections,
        )

    def build_tool_schema_section(
        self,
        *,
        tool_use_prompt: str,
        selected_tool_specs: list[dict],
    ) -> PromptSection | None:
        """构造"工具使用说明 + 全量工具 JSON schema"段；没有任何工具时返回 None。

        两个要点：
        - 返回 None（而不是空段）让调用方直接跳过该段，于是"无工具的请求"与"非工具模式"的
          prompt 字节完全一致；
        - `sort_keys=True` 是刻意的：schema 的序列化字节必须确定，否则 schema 内部的键序变化
          就会改变前缀、击穿缓存（与 prompt/profile.py 的冻结序列化保持同一取向）。
        """
        if not selected_tool_specs:
            return None

        # role 固定 system：工具 schema 属于"能力说明"，不该混进对话轮次（也避免被当成
        # 用户输入的一部分影响工具决策）。
        return PromptSection(
            name="tool_schema",
            role="system",
            content="\n".join(
                [
                    tool_use_prompt,
                    "",
                    "当前可用工具 JSON schema：",
                    json.dumps(
                        selected_tool_specs,
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                    ),
                ]
            ),
            source="agent_tools",
        )

    def build_active_constraints_section(
        self,
        *,
        active_constraints: list[str],
        important_memory_context: str = "",
    ) -> PromptSection | None:
        """构造"当前仍需遵守的约束"段；全部约束都与重要记忆重复时返回 None。

        为什么要去重：`active_constraints` 是从对话摘要里**拆出来**的（见
        memory/consolidation.py），而同一批约束往往也以重要记忆的形式存在。不去重就会让同一
        句话在 prompt 里出现两遍，既浪费预算，也让模型误以为它是两条独立要求。
        """
        context = str(important_memory_context or "")
        # 判断用"子串包含"而不是相等：重要记忆的每行带 `- (id) ` 前缀，不会与约束文本完全相等。
        filtered_constraints = [
            constraint
            for constraint in active_constraints
            if constraint and constraint not in context
        ]
        if not filtered_constraints:
            return None

        lines = ["当前对话仍需遵守的约束："]
        lines.extend(f"- {constraint}" for constraint in filtered_constraints)
        return PromptSection(
            name="active_constraints",
            role="system",
            content="\n".join(lines),
            source="memory/conversation.py",
        )

    def _build_sections(self, build_input: PromptBuildInput) -> list[PromptSection]:
        """按 `mode` 分派到各套段序；差异见模块 docstring。"""
        # tool_call 是当前主路径（harness 的 PromptParts 固定传它）；full 保留给预览工具 /
        # 测试 / 非 harness 调用方，各段序都以函数体顺序为准。
        if build_input.mode == "tool_call":
            return self._build_tool_call_sections(build_input)
        if build_input.mode == "voice":
            return self._build_voice_sections(build_input)

        sections: list[PromptSection] = [
            PromptSection(
                name="system_prompt",
                role="system",
                content=build_input.system_prompt,
                source="prompt/system.prompt",
            ),
            PromptSection(
                name="safety_boundary",
                role="system",
                content=f"硬性安全边界：\n{build_input.persona_profile.safety_boundary}",
                source="prompt/safety_boundary.prompt",
            ),
            PromptSection(
                name="persona",
                role="system",
                content=build_input.persona_profile.full_persona,
                source="persona",
            ),
        ]

        # 以下四段都是"有则加"：内容为空就不产生段，避免出现空标题段浪费预算，也避免
        # 空段随会话出现 / 消失而让前缀字节抖动。
        if build_input.important_memory_context:
            sections.append(
                PromptSection(
                    name="important_memory",
                    role="system",
                    content=build_input.important_memory_context,
                    source="memory/important.py",
                )
            )

        if build_input.conversation_summary:
            sections.append(
                PromptSection(
                    name="conversation_summary",
                    role="system",
                    content=f"以下是此前对话摘要：\n{build_input.conversation_summary}",
                    source="memory/conversation.py",
                )
            )

        active_constraints_section = self.build_active_constraints_section(
            active_constraints=build_input.active_constraints,
            important_memory_context=build_input.important_memory_context,
        )
        if active_constraints_section:
            sections.append(active_constraints_section)

        for index, message in enumerate(build_input.recent_messages):
            # 段名必须用 `recent_message_` 前缀：预算裁剪靠这个前缀识别"最可再生的历史"。
            sections.append(
                PromptSection(
                    name=f"recent_message_{index}",
                    role=message["role"],
                    content=message["content"],
                    source="memory.recent_messages",
                )
            )

        sections.append(
            PromptSection(
                name="current_user_message",
                role="user",
                content=build_input.user_message,
                source="current_input",
            )
        )

        tool_section = self.build_tool_schema_section(
            tool_use_prompt=build_input.tool_use_prompt,
            selected_tool_specs=build_input.selected_tool_specs,
        )
        if tool_section:
            # full 模式把工具 schema 放在最后：它面向的是"人看 / 预览"的组装顺序，不是前缀
            # 缓存优化的目标路径（tool_call 模式才要求 schema 进静态前缀）。
            sections.append(tool_section)

        return sections

    def _build_tool_call_sections(
        self,
        build_input: PromptBuildInput,
    ) -> list[PromptSection]:
        """tool_call 模式的段序（当前主路径）：只注入"能做什么 + 不许做什么"。

        与 full 模式的差异（2026-09 起人格已按需求方决策注入）：
        1. **人格段照注**（safety 之后、工具 schema 之前）：与 full 段序同源同序，
           "边界先于人格"的安全语义保持；
        2. **不注入对话摘要与最近消息**：会话历史由 harness 从记录层注入（见模块 docstring），
           在这里再渲染一次就会重复，还会让"随会话变化的散文"落在静态区附近；
        3. **重要记忆只取 `[hard_boundary]` 子块**：普通记忆（偏好、用户事实）不进工具决策，
           但硬性边界必须留下。
        """
        sections: list[PromptSection] = [
            PromptSection(
                name="system_prompt",
                role="system",
                content=build_input.system_prompt,
                source="prompt/system.prompt",
            ),
            PromptSection(
                name="safety_boundary",
                role="system",
                content=f"硬性安全边界：\n{build_input.persona_profile.safety_boundary}",
                source="prompt/safety_boundary.prompt",
            ),
        ]

        # 人格段（2026-09 需求方决策）：完整人格（基础 + 演化）进静态区、排在工具
        # schema 之前——与 full 段序同源同序，"边界先于人格"的安全语义保持（人格
        # 描述不得把安全约束挤到注意力边缘）。空人格不产生段（空段规则）。
        # 人格更新已移至会话结束（post_turn.update_persona_at_session_end）：
        # 本段在会话内字节严格稳定，前缀缓存不受影响；evolving 无长度上限
        # （persona/profile.py::update），增长落在会话结束的一次更新。
        if build_input.persona_profile.full_persona:
            sections.append(
                PromptSection(
                    name="persona",
                    role="system",
                    content=build_input.persona_profile.full_persona,
                    source="persona",
                )
            )

        # 全量工具 schema 放在静态区（人格之后、任何易变内容之前）：
        # 保证跨轮/跨请求前缀稳定，不再因逐轮工具选择改变 schema 字节。
        tool_section = self.build_tool_schema_section(
            tool_use_prompt=build_input.tool_use_prompt,
            selected_tool_specs=build_input.selected_tool_specs,
        )
        if tool_section:
            sections.append(tool_section)

        hard_memory_context = _hard_boundary_memory_context(
            build_input.important_memory_context
        )
        if hard_memory_context:
            # 硬性边界单独成段（而不是整份重要记忆）：它要用"只约束工具调用"的措辞注入，
            # 不能被偏好类记忆稀释——见 _hard_boundary_memory_context 的说明。
            sections.append(
                PromptSection(
                    name="hard_boundary_memory",
                    role="system",
                    content=hard_memory_context,
                    source="memory/important.py",
                )
            )

        active_constraints_section = self.build_active_constraints_section(
            active_constraints=build_input.active_constraints,
            important_memory_context=build_input.important_memory_context,
        )
        if active_constraints_section:
            sections.append(active_constraints_section)

        # 当前用户消息必须是最后一条 user 消息：harness 的会话历史正是插在"最后一条 user
        # 之前"（harness/context.py::insert_history_before_current_turn），插入点由这里决定。
        sections.append(
            PromptSection(
                name="current_user_message",
                role="user",
                content=build_input.user_message,
                source="current_input",
            )
        )

        return sections

    def _build_voice_sections(
        self,
        build_input: PromptBuildInput,
    ) -> list[PromptSection]:
        """voice 模式的段序：**当前与 tool_call 逐字节同序**。

        本方法存在的意义是留住"模式 → 段序"的分派点（config 白名单 →
        `ModeDefinition.builder_mode` → `HarnessSession.prompt_mode` → 这里），
        voice 将来需要专属段序（例如更短的输出约束、不同的记忆注入策略）时在本方法
        内演进，不必再动分派通路与白名单。

        【2026-09 变更】它此前的唯一差异是"不注入技能段"；技能段已随技能选择整体
        下线，因此两个模式现在完全同序（复用 `_build_tool_call_sections`，保证共享
        骨架不随演进漂移）。
        """
        return self._build_tool_call_sections(build_input)

    def _apply_budget(
        self,
        sections: list[PromptSection],
        budget: PromptBudget | None,
    ) -> list[PromptSection]:
        """超预算时按固定顺序逐段丢弃，直到不超预算或已无可丢的段。

        裁剪顺序（可再生性从高到低）：最近消息 → 对话摘要 → 重要记忆。

        终止条件是"没有可丢的段就停"，因此结果**可能仍然超预算**——这是刻意的：system /
        safety / 工具 schema / 当前用户消息永不参与裁剪，宁可超预算，也不能发出一个没有安全
        边界或没有工具定义的请求。
        """
        if budget is None:
            # 不设预算时原样返回：保持与"改动前行为"逐字节一致。
            return sections

        # 拷贝一份再裁剪：入参 sections 属于调用方（可能正是 PromptBuildInput 侧持有的列表）。
        result = list(sections)
        removable_names = {
            "important_memory",
            "conversation_summary",
        }

        while self._over_budget(result, budget):
            remove_index = self._next_removable_section_index(result, removable_names)
            if remove_index is None:
                break
            result.pop(remove_index)

        return result

    def _next_removable_section_index(
        self,
        sections: list[PromptSection],
        removable_names: set[str],
    ) -> int | None:
        """返回"下一个该丢的段"下标；已无可丢的段时返回 None。

        两轮查找：
        1. 先丢历史消息（`recent_message_` 前缀，取**第一个**即最旧的一条）——历史最可再生，
           会话记录层里还留着原文（见 harness/conversation.py）；
        2. 再按固定优先级丢摘要 / 重要记忆，且每轮只丢一段，所以一次超预算会按上述
           顺序逐段削减，而不是一口气砍光。

        注意 `recent_message_*` 并不在 `removable_names` 集合里，却照样会被丢：那个集合只服务
        第二轮的字面名字匹配，历史消息靠前缀识别。这处不一致是历史演进的结果——改动前请先读
        tests/test_prompt_builder.py 里的预算用例。
        """
        for index, section in enumerate(sections):
            if section.name.startswith("recent_message_"):
                return index

        for name in ("conversation_summary", "important_memory"):
            for index, section in enumerate(sections):
                if section.name == name and section.name in removable_names:
                    return index

        return None

    def _over_budget(
        self,
        sections: list[PromptSection],
        budget: PromptBudget,
    ) -> bool:
        """是否超出任一预算维度（字符数或估算 token）；两维之间是"或"关系。"""
        # 未设置的维度不参与判断：None 表示"这一维不限制"。
        if (
            budget.max_characters is not None
            and sum(section.characters for section in sections) > budget.max_characters
        ):
            return True

        if (
            budget.max_estimated_tokens is not None
            and estimate_messages_tokens([section.to_message() for section in sections])
            > budget.max_estimated_tokens
        ):
            return True

        return False


def _hard_boundary_memory_context(important_memory_context: str) -> str:
    """从完整的重要记忆文本里只抽出 `[hard_boundary]` 那一段；没有则返回空串。

    输入格式由 `memory/important.py::build_prompt_context()` 决定：`[type]` 单独成行作为分组
    标题，其后是 `- (id) 内容` 的行。因此**这里的解析与那里的渲染格式是耦合的**——改动记忆
    渲染格式必须同步改本函数（tests/test_prompt_builder.py 有对应用例）。

    归属判定用精确相等（`stripped == "[hard_boundary]"`）而非"包含"：任何一个其他 `[type]`
    标题都会把状态切回 False，于是不同分组的行不会串到一起。

    为什么只取这一段：tool_call 模式不注入人格、摘要与普通记忆，但硬性边界必须在场——它是
    模型决定"要不要调用某个工具"时唯一的用户红线来源。
    """
    lines = str(important_memory_context or "").splitlines()
    selected: list[str] = []
    # 极简状态机：遇到 [xxx] 标题行就切换"是否处在硬边界分组内"，其余非空行按当前状态收集。
    in_hard_boundary = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_hard_boundary = stripped == "[hard_boundary]"
            if in_hard_boundary:
                # 标题行本身也保留：注入后模型能看出这是硬性边界分组，而不是一段无题自由文本。
                selected.append(stripped)
            continue
        if in_hard_boundary and stripped:
            selected.append(line)

    if not selected:
        # 没有硬边界时返回空串，调用方据此完全跳过该段（不产生空段）。
        return ""

    return "\n".join(
        [
            # 头部两行是注入语：明确这些条目只用于约束工具调用，不得被当成偏好或人格材料。
            "以下是用户明确保存或确认过的硬性边界，只用于约束工具调用；",
            "不得加入偏好、人格或无关记忆。",
            "",
            *selected,
        ]
    )
