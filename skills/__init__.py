"""技能包的公开出口（package facade）。

职责：把"技能文本"这一层收敛后再导出，入口与测试只 import `skills`，不依赖子模块的
文件布局：

- `skills.base`：`Skill` / `SkillProvider` / `SkillLoadError`，协议与数据结构；
- `skills.filesystem`：`FileSystemSkillProvider` / `MultiRootSkillProvider` 来源实现。

**技能不再参与自动选择（2026-09 下线）**：原先的 `skills.planner`（LLM / 规则规划）与
`skills.selector`（打分挑选）已删除，`prompt/skill_plan.prompt` 与
`PromptContextBuilder` 的 `selected_skills` 段一并移除，harness 侧对应的
`TurnRequest.selected_skill_*` 字段也不再存在。现在只剩两个用途：

- 技能**文本**（`skills/<name>/SKILL.md`）留在仓库里作为工作方法说明；
- 技能**清单 / 读取**供人查看（CLI 的 `/skills`）与后台展示（webapp 管理后台）。

为什么下线：技能正文原本进的是 prompt 前缀区，逐轮选择让"选中集合"每轮变化，直接
击穿 DeepSeek 前缀缓存（见 `内部复盘记录`），每轮还要多付一次规划
调用（cost 阶段 `skill_planning`）。工具侧早已统一为"全量 schema 静态进前缀、不做逐轮
选择"，技能这次与它对齐。

相关文档：README.md（Skills 一节）、README.md。
"""

from skills.base import Skill, SkillLoadError, SkillProvider
from skills.filesystem import FileSystemSkillProvider, MultiRootSkillProvider


__all__ = [
    "FileSystemSkillProvider",
    "MultiRootSkillProvider",
    "Skill",
    "SkillLoadError",
    "SkillProvider",
]
