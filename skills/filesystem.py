"""从文件系统发现技能：一个含 `SKILL.md` 的目录就是一个技能。

职责：实现 `skills.base.SkillProvider`，把磁盘上的技能目录读成 `Skill` 对象。

关键设计不变量：

1. **一个技能 = 一个含 SKILL.md 的目录**：目录名是天然的命名空间，技能自带的参考文件
   与正文都放在同一目录里。
2. **发现顺序必须稳定**：`list_skills()` 用 `sorted()` 固定顺序。技能已不再进 prompt
   （2026-09 下线，见 `skills/__init__.py`），但顺序仍要确定：CLI `/skills` 与后台列表
   的展示、以及将来任何按序消费它的功能都依赖这条。
3. **"不存在"与"不合法"区分对待**：根目录不存在时 `list_skills()` 返回空列表（容忍未
   配置 / 可选目录），而 `load_skill()` 找不到时抛 `SkillLoadError`（显式失败）。
4. **frontmatter 只做最小解析**，不引 YAML 库：主路径只用标准库（见 AGENTS.md），而技能
   frontmatter 实际只用到"顶层 `键: 字符串值`"这一个子集。

相关文档：README.md（Skills 一节）、docs/config-reference.md（`skills` 段）。
"""

from __future__ import annotations

from pathlib import Path

from skills.base import Skill, SkillLoadError


class FileSystemSkillProvider:
    """从单个根目录加载技能：每个 `<root>/<name>/SKILL.md` 是一个技能。

    `root` 缺省是相对路径 `skills`（相对进程当前目录）；生产入口传的是配置里
    `skills.roots` 的各项，因此这里不把路径解析成绝对路径。
    """

    def __init__(self, root: str | Path = "skills") -> None:
        self.root = Path(root)

    def list_skills(self) -> list[Skill]:
        """列出根目录下的全部技能；根目录不存在时返回空列表。

        `sorted()` 是刻意的：`glob` 的返回顺序依赖文件系统实现，而技能的展示顺序应当
        每次一致（同一份目录在任何机器上列出同样的次序）。
        """
        if not self.root.exists():
            return []

        skills: list[Skill] = []
        # 只认一级子目录下的 SKILL.md：更深的目录是技能内部资料，不是独立技能；同时
        # 这也天然排除了 __pycache__ 之类的无关目录（它们没有 SKILL.md）。
        for skill_file in sorted(self.root.glob("*/SKILL.md")):
            skills.append(self._load_from_file(skill_file))
        return skills

    def load_skill(self, name: str) -> Skill:
        """按目录名加载单个技能；目录或 SKILL.md 缺失时抛 `SkillLoadError`。

        容忍度刻意与 `list_skills()` 不同：按名加载是调用方的显式意图，取不到必须报错，
        否则多根 provider 无法区分"该换下一个根试试"与"名字本身就写错了"。
        """
        skill_file = self.root / name / "SKILL.md"
        if not skill_file.exists():
            raise SkillLoadError(f"找不到技能：{name}")
        return self._load_from_file(skill_file)

    def _load_from_file(self, skill_file: Path) -> Skill:
        """读一个 SKILL.md 并组装成 `Skill`。

        三条约束都在加载时**立刻**报错，而不是让技能"存在但不可用"：
        - `name` 缺失时回退成目录名，但去空白后不能为空；
        - `description` 必填——它是进模型摘要与关键词打分的唯一依据，空描述的技能等于
          噪声；
        - 正文取 `body.strip()`，frontmatter 之后的首尾空行不进 prompt。

        `read_text` 走 Python 的通用换行模式（默认行为）：CRLF 的 SKILL.md 会被规范成 LF，
        因此 frontmatter 切分与进 prompt 的正文都不受仓库行尾风格影响。
        """
        raw_content = skill_file.read_text(encoding="utf-8")
        metadata, body = _split_frontmatter(raw_content)
        # name 缺省回退目录名：允许 SKILL.md 不重复声明 name（多数内置技能就不写）。
        name = metadata.get("name", skill_file.parent.name).strip()
        description = metadata.get("description", "").strip()
        if not name:
            raise SkillLoadError(f"技能 name 不能为空：{skill_file}")
        if not description:
            raise SkillLoadError(f"技能 description 不能为空：{skill_file}")

        return Skill(
            name=name,
            description=description,
            # path 记的是技能**目录**而不是 SKILL.md 本身：参考文件要按相对路径从目录取。
            path=skill_file.parent,
            content=body.strip(),
            metadata=metadata,
        )


class MultiRootSkillProvider:
    """从多个根目录加载技能（对应配置里 `skills.roots` 的每一项）。

    合并规则（两条都为了"结果可预测"）：
    - **先到先得**：同名技能以靠前的根为准，于是用户自有目录可以覆盖内置目录；
    - 输出按 name 排序，与单根实现保持同一套稳定顺序契约。
    """

    def __init__(self, roots: list[str | Path]) -> None:
        # 构造时就固化 provider 列表：roots 之后被改动也不影响已建好的实例。
        self.providers = [FileSystemSkillProvider(root) for root in roots]

    def list_skills(self) -> list[Skill]:
        """合并各根的技能：同名取第一个命中的根，最后按 name 排序返回。"""
        skills_by_name: dict[str, Skill] = {}
        for provider in self.providers:
            for skill in provider.list_skills():
                # setdefault 实现"先到先得"：靠前根的同名技能不会被后面的覆盖。
                skills_by_name.setdefault(skill.name, skill)
        # 按字典键排序而不是沿用各根的拼接顺序：跨根合并后的顺序也必须确定。
        return [skills_by_name[name] for name in sorted(skills_by_name)]

    def load_skill(self, name: str) -> Skill:
        """依次在各根里查找；全都找不到才抛 `SkillLoadError`。

        捕获后就 `continue`（而不是把首个异常直接抛出）：单根实现抛 `SkillLoadError` 的语义
        就是"我这里没有这个名字"，继续尝试下一个根正是多根存在的意义。
        """
        for provider in self.providers:
            try:
                return provider.load_skill(name)
            except SkillLoadError:
                continue
        raise SkillLoadError(f"找不到技能：{name}")


def _split_frontmatter(content: str) -> tuple[dict[str, str], str]:
    """把 `---` 包裹的 frontmatter 与正文分开，返回 `(metadata, body)`。

    这是**最小可用**的解析器，不是 YAML 实现，刻意只支持：
    - 文件以 `---` 开头（先 `lstrip()`，从而容忍前置空行与 BOM）；
    - 用单独一行 `---` 收尾，未闭合直接抛 `SkillLoadError`（半截 frontmatter 会让正文被
      误当成元数据）；
    - 每行 `键: 值`；`#` 开头的整行注释与不含冒号的行被**跳过**（容错而不报错）；
    - 值去首尾空白，并剥掉一层成对引号。

    不支持嵌套结构、多行值与列表语法：技能只需要 `name` / `description` / `keywords` /
    `category` 这类扁平字符串键，为此引入 YAML 依赖并不划算（主路径只用标准库）。
    """
    stripped = content.lstrip()
    if not stripped.startswith("---\n"):
        raise SkillLoadError("SKILL.md 缺少 YAML frontmatter。")

    _, rest = stripped.split("---\n", 1)
    # partition 只在**第一个** "\n---\n" 处切开：正文里再出现 "---" 分隔线不会被误判成结束。
    frontmatter, separator, body = rest.partition("\n---\n")
    if not separator:
        raise SkillLoadError("SKILL.md frontmatter 未闭合。")

    metadata: dict[str, str] = {}
    for line in frontmatter.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # 只按第一个冒号切分：值里含冒号（如 URL、时间 09:30）不会被截断。
        key, separator, value = line.partition(":")
        if not separator:
            continue
        metadata[key.strip()] = value.strip().strip("'\"")

    return metadata, body
