"""关键词工具选择器：从工具集里挑出与本次请求最相关的一小撮。

定位（重要，别被方法名误导）：
- 这是**旧逐轮工具选择**路径的遗留组件。当前 chat / 单轮 agent 主路径
  （`harness/runner.py::HarnessRunner` + `harness/loop.py::LoopEngine`）**不做
  逐轮工具选择** —— 选择会改变工具 schema 的字节，击穿会话前缀缓存，因此新语义
  使用"全量工具 schema 静态前缀"。本模块现在只服务 CLI 的 `/tools for <query>`
  展示（`ToolRegistry.select_tools`）与相应测试。
- 原先的 `select_for_plan()` 依赖 `ToolPlan`（工具规划子系统
  `ToolPlanner` / `TaskPlanner` **已整体下线**），该入口连同
  `ToolRegistry.select_tools_for_plan` 一起退出生产路径，参考实现搬到了
  `旧版实现`；不要据此认为规划功能可用。

打分模型（有意做成"可解释的加权计数"，而不是向量检索）：
- 命中工具自身 `keywords`（本工具自报的关键词）权重最高，其次是把查询词
  与工具名/描述/分类/关键词做子串匹配，最后是分类级关键词表 `CATEGORY_KEYWORDS`；
- `_intent_score()` 是针对"用中文说'创建文件'"这类高频意图的硬编码加成 ——
  它掩盖了关键词表覆盖不到的表述差异，代价是新增意图要显式加规则。

不变量：排序键恒为 `(-分数, 工具名)`，同分时按名字定序，保证同样的输入得到
同样的工具子集（可测试、可复现；也避免前缀顺序抖动）。
"""

from __future__ import annotations

from dataclasses import dataclass

from agent_tools.base import BaseTool


# 分类级关键词表：查询里出现这些词时，对应 category 的工具得到 +2 加成。
# 中英混排是刻意的：中文是主要交互语言，英文词用于覆盖用户直接粘贴的英文术语
# （如 "git"、"http"）与英文提问。
#
# "task" 分类对应的工具是活代码：`agent_tools/task_tools.py` 里的统一 `task` 工具
# （`name = "task"`、`category = "task"`），但**只有 CLI 入口**会注册它
# （见 `agent_tools/__init__.py` 第 5 点的循环导入说明），因此这一项在其他入口的
# 工具集里仍然无工具可命中 —— 保留它不影响任何入口的选择结果。
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "memory": (
        "记忆",
        "记住",
        "忘记",
        "偏好",
        "边界",
        "不要",
        "memory",
        "remember",
        "forget",
        "preference",
    ),
    "system": (
        "命令",
        "运行",
        "执行",
        "终端",
        "shell",
        "git",
        "command",
        "terminal",
        "status",
    ),
    "filesystem": (
        "文件",
        "目录",
        "读取",
        "写入",
        "搜索文件",
        "查找文件",
        "workspace",
        "file",
        "directory",
        "read",
        "write",
        "search",
    ),
    "task": (
        "任务",
        "计划",
        "进度",
        "待办",
        "检查点",
        "task",
        "todo",
        "plan",
        "progress",
        "checkpoint",
    ),
    "web": (
        "网页",
        "网址",
        "链接",
        "查询",
        "上网",
        "网络",
        "http",
        "https",
        "url",
        "web",
        "fetch",
        "latest",
    ),
    "debug": (
        "测试",
        "调试",
        "验证",
        "debug",
        "test",
        "echo",
    ),
}


@dataclass(frozen=True)
class ToolSelection:
    """选择结果：选中的工具列表 + 人类可读的选择理由。

    `reason` 会进 trace / 展示面板，用来回答"这次为什么挑了这个工具" ——
    选择逻辑是启发式的，没有理由串时几乎无法排障。
    """

    tools: list[BaseTool]
    reason: str


class ToolSelector:
    """按关键词给用户请求挑选一小撮相关工具（无状态，可重复构造）。"""

    def __init__(self, *, max_tools: int = 6) -> None:
        # 上限是刻意的：选择器的目的是"缩小 schema 体积"，不设上限就失去意义。
        self.max_tools = max_tools

    def select(self, tools: list[BaseTool], query: str) -> ToolSelection:
        """纯关键词选择；一个都没命中时回退到 general / debug 类工具。

        回退到 general / debug 而不是"返回空"，是因为空列表会让模型无工具可用、
        直接给出凭空回答；debug 类工具（echo）至少保证链路可用。
        """
        normalized_query = query.lower()
        scored_tools = [
            (self._score(tool, normalized_query), tool)
            for tool in tools
        ]
        # 只保留分数 > 0 的工具：0 分意味着"与查询毫无字面关联"。
        # 排序键 (-分数, 名字) 见模块 docstring 的不变量。
        selected = [
            tool
            for score, tool in sorted(
                scored_tools,
                key=lambda item: (-item[0], item[1].name),
            )
            if score > 0
        ][: self.max_tools]

        if selected:
            names = ", ".join(tool.name for tool in selected)
            return ToolSelection(selected, f"按关键词匹配选择工具：{names}")

        fallback_tools = [
            tool
            for tool in sorted(tools, key=lambda item: item.name)
            if tool.category in {"general", "debug"}
        ][: self.max_tools]
        return ToolSelection(fallback_tools, "未匹配到专门工具，使用通用/调试工具。")

    def _score(self, tool: BaseTool, normalized_query: str) -> int:
        """单个工具对查询文本的加权得分。

        权重层级（从弱到强）反映"信号可信度"：
        - +1：查询分词后出现在工具名/描述/分类/关键词任意一处（弱信号，靠数量累积）；
        - +2：查询命中该分类的关键词表（分类级信号）；
        - +4：查询命中工具**自报**的 keywords（比分类级更精确）；
        - +8：查询里直接出现工具名（最强字面信号）；
        - 另加 `_intent_score()` 的意图加成。
        """
        score = 0
        haystacks = [
            tool.name.lower(),
            tool.description.lower(),
            tool.category.lower(),
            " ".join(keyword.lower() for keyword in tool.keywords),
        ]

        # 同一个 token 可以在多个 haystack 里各计一次：工具名与描述都提到某个词，
        # 说明相关性更高，重复计数是想要的效果而不是 bug。
        for haystack in haystacks:
            for token in self._tokens(normalized_query):
                if token and token in haystack:
                    score += 1

        for keyword in tool.keywords:
            if keyword.lower() in normalized_query:
                score += 4

        for keyword in CATEGORY_KEYWORDS.get(tool.category, ()):
            if keyword.lower() in normalized_query:
                score += 2

        if tool.name.lower() in normalized_query:
            score += 8

        score += self._intent_score(tool, normalized_query)

        return score

    def _intent_score(self, tool: BaseTool, normalized_query: str) -> int:
        """针对高频中文意图的硬编码加成（当前只覆盖"写文件"）。

        为什么需要它：`file_write` 的关键词是"写文件/保存文件/创建文件"，而用户
        与模型常用"创建文件 xxx.py""帮我生成一个文件"这类表述；只靠子串匹配会
        让 `file_read`（含"文件"）反而更容易胜出。这里用整句短语命中给一个远超
        其他权重的加分（60 / 40），把明显意图直接钉死。

        代价是硬编码：新增意图需要在这里加规则。仅在"误选代价高且表述稳定"时
        才值得加。
        """
        write_file_terms = (
            "创建文件",
            "写文件",
            "写入文件",
            "生成文件",
            "create file",
            "write file",
        )
        if tool.name == "file_write" and any(term in normalized_query for term in write_file_terms):
            return 60

        # 次强信号：提到可以是代码/文档/配置的扩展名 + 写类动词。
        # 用扩展名而非"任何英文单词"，是为了避免"读取 xxx.py 的内容"被误判成写入 ——
        # 那种情况不会同时出现"创建/写入/生成/实现"这类动词。
        if tool.name == "file_write" and (
            ".py" in normalized_query
            or ".md" in normalized_query
            or ".json" in normalized_query
        ) and any(term in normalized_query for term in ("创建", "写入", "生成", "实现")):
            return 40

        return 0

    def _tokens(self, normalized_query: str) -> list[str]:
        """把查询切成用于子串匹配的 token。

        规则：下划线视作空格（让 `file_write` 这样的工具名能被切成 `file`/`write`），
        并丢弃长度 < 2 的 token（单字符子串几乎必然误命中）。中文没有空格分词，
        整段中文会作为一个 token 参与匹配 —— 这也是 `CATEGORY_KEYWORDS` 里
        要放"文件""记忆"等中文词的原因。
        """
        return [
            token
            for token in normalized_query.replace("_", " ").split()
            if len(token) >= 2
        ]
