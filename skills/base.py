"""Skill 协议与数据结构：仓库里的"工作方法说明"文本及其发现方式。

Skill 与 Tool 的边界（见 README.md 的「Skills」一节）：

- Tool 是**可调用动作**：有参数 schema、权限级别、执行结果；
- Skill 是**任务方法说明**：告诉 agent "这类任务该怎么做"，自己不执行任何动作。

职责：

- `Skill`：一个已加载的技能（元数据 + 正文 + 所在目录）；
- `SkillProvider`：技能来源协议（本地目录、多目录，将来的远端实现都满足它）。

**当前无运行时注入通路（2026-09 下线）**：技能曾经由"规划 → 打分选择 → 注入
`selected_skills` 段"三步进入 prompt，该链路（`skills.planner` / `skills.selector` /
`PromptContextBuilder.build_selected_skills_section`）已整体删除。本模块因此退化为
**文本层**：技能正文由人查看（CLI `/skills`、webapp 管理后台）或由 agent 用普通文件
工具按需读取；`Skill.prompt_context()` 保留为"把文本渲染成一段上下文"的规范入口，
当前没有运行时消费者。相关背景见 `内部复盘记录`（技能全文进前缀会让
逐轮选择击穿前缀缓存）。

关键设计不变量：

1. **头两行由本模块统一拼**：`prompt_context()` 生成"已启用技能：X / 技能说明：Y"头部，
   将来任何重新引入的注入通路都应直接复用它，而不是各自拼 system message。
2. `Skill` 是冻结 dataclass，但 `metadata` 是普通 dict：冻结只阻止重新绑定字段，不阻止
   修改字典内容。provider 返回的 metadata 视为只读，调用方不应就地改。

相关文档：README.md（Skills）、README.md。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class SkillLoadError(Exception):
    """技能无法加载或解析时抛出（目录不存在、SKILL.md 缺失、frontmatter 不合法等）。

    由 provider 抛出而不是由 `Skill` 自己抛：`Skill` 只是数据载体，加载失败属于"来源"的
    问题。多根 provider 正是靠捕获本异常来依次尝试下一个根目录。
    """


@dataclass(frozen=True)
class Skill:
    """一个已加载的技能。

    字段语义：
    - `name` / `description`：技能的摘要信息（CLI `/skills` 与后台展示用）；
    - `path`：技能自己的目录（`<root>/<name>`），参考文件与正文都在其下；
    - `content`：SKILL.md 正文（已去掉 frontmatter 与首尾空白）；
    - `metadata`：frontmatter 的键值对（如 `keywords` / `category`），值一律是字符串。
    """

    name: str
    description: str
    path: Path
    content: str
    metadata: dict[str, str] = field(default_factory=dict)

    def prompt_context(self) -> str:
        """把技能文本渲染成一段可注入的上下文：两行头部元信息 + 技能正文全文。

        头部两行不是装饰：直接贴正文时模型容易把它当背景资料，明确写出"已启用技能：X"
        才会让它把这套方法当成当前任务的操作要求。

        当前没有运行时消费者（技能不再参与自动注入，见模块 docstring）；保留它是为了
        让"技能文本 → 一段文本"这条渲染规则只有一处实现。
        """
        return "\n".join(
            [
                f"已启用技能：{self.name}",
                f"技能说明：{self.description}",
                "",
                self.content,
            ]
        )


class SkillProvider(Protocol):
    """可替换的技能来源协议（本地单目录 / 多目录 / 将来的远端实现都满足它）。

    只有两个方法，职责划分是刻意的：`list_skills()` 必须能容忍"一个都没有"（返回空列表
    而不是抛异常），`load_skill(name)` 用于按名取单个技能（取不到时抛 `SkillLoadError`，
    让多根实现可以继续尝试下一个来源）。
    """

    def list_skills(self) -> list[Skill]:
        """返回全部可发现的技能；顺序必须稳定（展示与后台列表都依赖它）。

        注意这里只有 docstring 而没有 `...`：docstring 本身是合法语句体，Protocol 的方法
        不需要额外占位符。
        """

    def load_skill(self, name: str) -> Skill:
        """按名字加载一个技能；找不到时抛 `SkillLoadError`（同样只有 docstring 作函数体）。"""
