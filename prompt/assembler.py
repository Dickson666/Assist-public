"""把 prompt/ 的模板装配暴露成 harness 的 PromptAssembler 端口。

为什么存在：三个入口（chat.py / web/server.py / webapp backend）原先各自构造
`PromptBuildInput(...)`，字段稍有出入就会导致前缀字节漂移。本模块把这份装配
收敛成唯一实现，入口只传结构化的 `PromptParts`。

边界：本模块位于产品侧，import `harness.session` 是允许方向（产品 → harness）；
`harness/session.py` 不得反向 import 本模块。
"""

from __future__ import annotations

from harness.session import PromptParts
from prompt import PromptBudget, PromptBuildInput, PromptContextBuilder


class _FallbackPersona:
    """PromptParts.persona 缺省时的最小占位（两段都为空）。

    PromptParts.persona 是可选的，而 PromptBuildInput 需要 persona_profile；
    入口有责任注入真实人格与安全边界（三个入口都注入了）。这里只保证
    "没注入"不会变成 AttributeError，而不是悄悄替换成别的内容。
    """

    full_persona = ""
    safety_boundary = ""


class TemplatePromptAssembler:
    """用 PromptContextBuilder 把 PromptParts 装配成 messages。"""

    def __init__(self, *, builder: PromptContextBuilder | None = None) -> None:
        # builder 可注入是为了测试替换；默认实现本身无状态，复用同一实例是安全的。
        self._builder = builder or PromptContextBuilder()

    def assemble(self, parts: PromptParts) -> list[dict]:
        """把入口给的 `PromptParts` 摊平成 `PromptBuildInput` 并装配成 messages。

        三处刻意处理：
        - `parts.persona or _FallbackPersona()`：persona 本身可缺省，但 builder 要求该属性
          存在，故用最小占位兜底（见 `_FallbackPersona`）；
        - 列表字段一律 `list(...)` 拷贝：避免 builder 侧的预算裁剪就地改动入口持有的序列；
        - `budget` 只在 `max_prompt_characters` **为真**时构造：0 与 None 都表示"不设预算"，
          而不是"预算为 0"——后者会把 prompt 裁到只剩不可裁剪的静态前缀。
        """
        return self._builder.build(
            PromptBuildInput(
                persona_profile=parts.persona or _FallbackPersona(),
                system_prompt=parts.system_prompt,
                user_message=parts.user_message,
                mode=parts.mode,
                important_memory_context=parts.important_memory_context,
                conversation_summary=parts.conversation_summary,
                active_constraints=list(parts.active_constraints),
                recent_messages=list(parts.recent_messages),
                tool_use_prompt=parts.tool_use_prompt,
                selected_tool_specs=list(parts.tool_specs),
                budget=(
                    PromptBudget(max_characters=parts.max_prompt_characters)
                    if parts.max_prompt_characters
                    else None
                ),
            )
        ).messages
