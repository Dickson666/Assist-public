"""prompt（提示词）包的公开出口：装配器、段落模型与 prompt 文件加载器。

导出三块：

- `PromptContextBuilder` / `PromptBuildInput` / `PromptBuildResult` / `PromptBudget`：
  本轮 messages 的唯一装配实现（段序与预算策略见 prompt/builder.py）；
- `PromptSection`：装配的最小单位（名字 + role + 内容 + 来源）；
- `load_*_prompt`：按角色读取 `prompt/*.prompt` 文件。

两个刻意**不在**这里导出的东西：

- `prompt.assembler.TemplatePromptAssembler`：它反向依赖 `harness.session.PromptParts`，
  而 `prompt/__init__` 属于被 harness 依赖的一侧，导出它会形成"包初始化即引用 harness"的
  环；因此它留在子模块里由入口显式 import；
- `prompt.profile.PrefixProfile`：会话级前缀快照由 `harness/session.py` 构造与持有，入口
  在会话开始时用一次即可，不需要经本包中转。

相关文档：README.md（Prompt 一节）、README.md。
"""

from prompt.builder import (
    PromptBudget,
    PromptBuildInput,
    PromptBuildResult,
    PromptContextBuilder,
)
from prompt.sections import PromptSection
from prompt.loader import (
    load_base_persona_prompt,
    load_memory_consolidation_prompt,
    load_persona_update_prompt,
    load_safety_boundary_prompt,
    load_system_prompt,
    load_tool_use_prompt,
)


__all__ = [
    "PromptBudget",
    "PromptBuildInput",
    "PromptBuildResult",
    "PromptContextBuilder",
    "PromptSection",
    "load_base_persona_prompt",
    "load_memory_consolidation_prompt",
    "load_persona_update_prompt",
    "load_safety_boundary_prompt",
    "load_system_prompt",
    "load_tool_use_prompt",
]
