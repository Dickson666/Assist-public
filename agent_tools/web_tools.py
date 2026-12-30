"""Web 工具壳：`web_fetch`（抓网页取正文）+ `web_search`（搜索并对结果编号）。

搜索本体（provider 实现 / 路由与降级链 / 缓存与限速 / 去重排序）已拆到
`agent_tools/web_search/` 包（2026-11）。本模块只剩**工具职责**——面向模型的
那层契约与输出格式：

- 参数钳制与快速失败（`max_results` 越界直接报错，不静默钳掉）；
- URL 安全校验（`web_fetch`）；
- 检索结果的去重排序与引用编号；
- 把"用了哪个源 / 是否降级 / 是否只有免 Key 源"如实写进返回 —— trace 与模型都
  需要知道结果来自哪里（`keyless_only` 与 `notice:` 不静默降级）。

**兼容性**：本模块继续 re-export 拆出去的全部名字（含私有符号），因此既有的
`from agent_tools.web_tools import ...` 一行都不用改 —— 仓库里
`tests/test_web_tools.py` / `tests/test_search_config.py` 直接 import 它们。
新代码请从 `agent_tools.web_search` 包里的对应模块导入。

相关文档：README.md（各 provider 的请求/响应契约与路由规则）、
docs/config-reference.md（`tool_policy` 里 `web_fetch` / `web_search` 属
`external_call`、`search` 段的字段）、docs/development-progress.md（Web/搜索工具）。
"""

from __future__ import annotations

from typing import Callable

from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolPermission,
    ToolResult,
    require_int_range,
    truncate_for_output,
)
from agent_tools.registry import ToolRegistry
from agent_tools.web_search.foundation import (
    DEFAULT_USER_AGENT,
    _HTMLTextExtractor,
    _charset_from_content_type,
    _normalize_whitespace,
    _request_document,
    _validate_url,
)
from agent_tools.web_search.routing import (
    RoutingSearchEngine,
    _rewrite_search_query,
    create_search_engine,
)
from agent_tools.web_search.ranking import (
    _build_search_citations,
    _deduplicate_and_rank_results,
)




class WebFetchTool(BaseTool):
    """直接访问一个 URL，返回状态码 / 最终 URL / 标题 / 正文文本。"""

    name = "web_fetch"
    description = "直接访问指定 http 或 https URL，返回状态码、最终 URL、标题和截断后的文本。"
    category = "web"
    keywords = (
        "网页",
        "网址",
        "链接",
        "访问",
        "打开",
        "抓取",
        "http",
        "https",
        "url",
        "web",
        "fetch",
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "需要直接访问的 http 或 https URL。",
            },
            "timeout": {
                "type": "integer",
                "description": "超时时间，单位秒，默认 10，最大 30。",
            },
            "max_chars": {
                "type": "integer",
                "description": "最大返回文本字符数，默认 4000。",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    }
    # 外部网络调用：默认策略下不会自动执行（除非显式配置放行），
    # 因为"访问哪个 URL"本质上是数据外发行为。
    permission = ToolPermission.EXTERNAL_CALL

    def run(self, arguments: ToolArguments) -> ToolResult:
        url = arguments["url"].strip()
        # 上限 30s：网页抓取的合理上限；不设上限会让一次慢响应拖住整个循环。
        timeout = min(int(arguments.get("timeout", 10)), 30)
        max_chars = require_int_range(
            "max_chars", int(arguments.get("max_chars", 4000)), minimum=1
        )
        _validate_url(url)

        # 读多少字节：按 max_chars 估个 8 倍余量并至少 64 KiB。8 倍是因为 HTML 里
        # 标签/空白占比很高，正文之外的字节要一起读进来才能提取出 max_chars 的纯文本。
        # 发请求与失败转换在 `foundation._request_document`（与搜索 provider 共用同一
        # 套网络异常口径；差别只在它还要回状态码与**重定向后**的最终地址，并附结构
        # 化 `data`，让模型不必从中文文案里抠 status_code）。
        document = _request_document(
            url,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                # Accept 覆盖 html/json/plain：除了网页，本工具也常被用来直接取
                # API 的 JSON 响应与纯文本文件。
                "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.8",
            },
            timeout=timeout,
            max_bytes=max(max_chars * 8, 65536),
        )
        status = document.status
        content_type = document.content_type
        # geturl() 是重定向之后的最终地址：需要回填给模型，否则它引用的 URL
        # 与真实内容对不上。
        final_url = document.final_url

        text = document.body.decode(
            _charset_from_content_type(content_type), errors="replace"
        )
        title = ""
        # 只有 HTML 才做正文抽取：JSON / 纯文本原样返回（对它们做 HTML 解析会
        # 把内容搅乱）；`in` 判断容忍 "text/html; charset=utf-8" 这种带参数的写法。
        if "html" in content_type.lower():
            extractor = _HTMLTextExtractor()
            extractor.feed(text)
            title = extractor.title.strip()
            text = extractor.text()

        # 先归一化空白再截断：HTML 抽取出来的文本含大量缩进/换行，
        # 不归一化会让 max_chars 的预算被空白吃掉。截断统一走行边界 + 显式标记。
        text, text_truncated = truncate_for_output(
            _normalize_whitespace(text), max_chars
        )
        lines = [f"status: {status}", f"url: {final_url}"]
        if title:
            lines.append(f"title: {title}")
        lines.extend(["content:", text])

        return ToolResult.ok(
            "\n".join(lines),
            data={
                "status": status,
                "url": final_url,
                "title": title,
                "content_type": content_type,
                "text": text,
                "truncated": text_truncated,
            },
        )




class WebSearchTool(BaseTool):
    """搜索网页：**单引擎**壳 + 结果去重/排序/引用编号。"""

    name = "web_search"
    description = (
        "搜索网页并自动选择搜索源：中文和国内内容优先使用百度千帆、豆包；"
        "git/开源、学术论文、全球或英文内容优先使用 Tavily；"
        "上述源不可用时自动降级到免 Key 的必应 / 搜狗 / 360 网页搜索。"
    )
    category = "web"
    # 关键词把"触发场景"（最新/今天/实时信息）与"路由倾向"（学术/论文/github/
    # 英文/全球）都列了出来：前者帮助选择器命中，后者与 description 里的路由
    # 规则保持一致，避免模型自己发明规则。
    keywords = (
        "搜索",
        "检索",
        "查找",
        "查询",
        "百度",
        "豆包",
        "Tavily",
        "搜索引擎",
        "实时信息",
        "最新",
        "今天",
        "学术",
        "论文",
        "文献",
        "github",
        "git",
        "全球",
        "英文",
        "国际",
        "search",
        "query",
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词。",
            },
            "max_results": {
                "type": "integer",
                "description": "最大结果数，默认 5，最大 10。",
            },
            "timeout": {
                "type": "integer",
                "description": "超时时间，单位秒，默认 10，最大 30。",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    permission = ToolPermission.EXTERNAL_CALL

    def __init__(
        self,
        search_engine: SearchEngine | None = None,
        *,
        query_rewriter: Callable[[str], str] | None = None,
        default_timeout: int = 10,
    ) -> None:
        # 构造默认值是 `RoutingSearchEngine()`（自动路由 + 免 Key 兜底）。手工调试时
        # 也可以显式传单个引擎（如 `BingSearchEngine()`）；**生产装配走
        # `create_search_engine(config.search)`**（`register_web_tools`），因为只有
        # 路由版才有"逐级降级"的行为。
        self.search_engine = search_engine or RoutingSearchEngine()
        # 查询改写可注入：便于测试与替换策略（默认只是去掉"帮我搜索"这类礼貌前缀）。
        self.query_rewriter = query_rewriter or _rewrite_search_query
        # 模型没传 `timeout` 时用的值（来源：`search.timeout_seconds`）。模型传了
        # 就按它的——这里是"默认值来源"，不是"覆盖"。
        self.default_timeout = default_timeout
        super().__init__()

    def _engine_name(self) -> str:
        """报告实际使用的引擎名。

        路由引擎会在每次成功后更新 `last_engine_name`，因此用 getattr 探测该属性：
        有则用实际值，没有（单引擎）则用静态 `name`。这样输出里的 engine 字段
        对两种引擎都准确。
        """
        return getattr(self.search_engine, "last_engine_name", self.search_engine.name)

    def run(self, arguments: ToolArguments) -> ToolResult:
        original_query = arguments["query"].strip()
        # 快速失败（2026-11）：max_results 越界报错（旧实现把 0 / 负数 / >10 静默
        # 钳掉，0 在 results 切片处自然表现为"没有结果"，模型不知道参数没生效）。
        max_results = require_int_range(
            "max_results", int(arguments.get("max_results", 5)), minimum=1, maximum=10
        )
        timeout = min(int(arguments.get("timeout", self.default_timeout)), 30)
        search_query = self.query_rewriter(original_query)

        raw_results = self.search_engine.search(
            search_query,
            max_results=max_results,
            timeout=timeout,
        )
        # 去重 + 重排：不同源/同源的变体链接在这里收敛成唯一列表，
        # 顺序也会按相关度重排（而不是照抄 provider 给的顺序）。
        results = _deduplicate_and_rank_results(
            raw_results,
            search_query,
            max_results,
        )
        # 引用编号在**去重排序之后**生成：编号顺序 = 展示顺序，
        # 模型引用 [2] 时指向的就是它看到的第 2 条。
        citations = _build_search_citations(results)
        # 降级标注（2026-11 探针发现）：主源失败、结果来自免 Key 兜底链时
        # 显式告知——模型据此降低对结果来源权威性的假设。
        degraded = bool(getattr(self.search_engine, "last_degraded", False))
        # 链路里**一个带 Key 主源都没有**时显式说出来——公开默认配置下若
        # 用户没配任何搜索 key，结果就全部来自免 Key 网页抓取，那是有条款与
        # 权威性代价的，不能静默（只报 engine 名不足以让模型/用户意识到）。
        keyless_only = bool(getattr(self.search_engine, "keyless_only", False))
        keyless_notice = (
            f"notice: 未配置搜索 API Key，本次结果来自免 Key 网页抓取"
            f"（{self._engine_name()}）；其使用条款见 README「第三方条款」"
            if keyless_only
            else ""
        )

        if not results:
            # 空结果是成功观测：模型据此换关键词（而不是以为工具挂了去重试同一个查询）。
            return ToolResult.ok(
                "未找到搜索结果。" + (f"\n{keyless_notice}" if keyless_only else ""),
                data={
                    "engine": self._engine_name(),
                    "degraded": degraded,
                    "keyless_only": keyless_only,
                    "query": original_query,
                    # 同时返回原始查询与改写后查询：排障时需要知道改写有没有把
                    # 关键词改坏（这是常见的"搜不到"原因）。
                    "rewritten_query": search_query,
                    "results": [],
                    "citations": [],
                },
            )

        # 输出格式给模型看：引擎名 + 查询 + 带编号的结果列表。
        # 编号 + url 是刻意分开两行的：模型更容易把 url 原样抄进引用。
        lines = [
            f"engine: {self._engine_name()}",
            f"query: {original_query}",
            f"rewritten_query: {search_query}",
            "results:",
        ]
        if degraded:
            lines.insert(
                1,
                "degraded: true（主源不可用，结果来自免 Key 兜底源，"
                "引用前请注意来源权威性）",
            )
        if keyless_notice:
            lines.insert(1, keyless_notice)
        for citation in citations:
            lines.append(f"[{citation['number']}] {citation['title']}")
            lines.append(f"   url: {citation['url']}")
            if citation.get("snippet"):
                lines.append(f"   snippet: {citation['snippet']}")

        return ToolResult.ok(
            "\n".join(lines),
            data={
                "engine": self._engine_name(),
                "degraded": degraded,
                "keyless_only": keyless_only,
                "query": original_query,
                "rewritten_query": search_query,
                # 结构化结果与 citations 一一对应（zip 保证同序同长）；
                # citation_number 让下游能把 data 里的条目与文本里的编号对上。
                "results": [
                    {
                        "citation_number": citation["number"],
                        "title": result.title,
                        "url": result.url,
                        "snippet": result.snippet,
                    }
                    for citation, result in zip(citations, results)
                ],
                "citations": citations,
            },
        )




def register_web_tools(
    registry: ToolRegistry,
    *,
    search_config: object | None = None,
) -> None:
    """注册 `web_fetch` 与 `web_search`（后者用自动路由引擎）。

    搜索链经 `create_search_engine(search_config)` 构造：链路的 provider 顺序、
    免 Key 兜底链的开关与组成、缓存 TTL、限速间隔全部来自 `config.json` 的
    `search` 段（`config.SearchConfig`；缺段 = 内置默认链）。默认链路是
    "国内/全球带 Key 源 → 免 Key 兜底链（必应网页 / 搜狗 / 360）"，缺 Key 的源在
    构造期就被过滤掉，因此**没有任何搜索 Key 的部署也能搜**（此时返回里会显式
    写明"未配置搜索 API Key"）。单引擎（如 `BingSearchEngine`）没有降级，只适合
    手工调试。
    本函数不接 `path_guard`：web 工具只访问网络，不碰工作区路径。
    """
    engine = create_search_engine(search_config)
    registry.register(WebFetchTool())
    registry.register(
        WebSearchTool(
            search_engine=engine,
            default_timeout=int(getattr(search_config, "timeout_seconds", 10) or 10),
        )
    )


# ---------------------------------------------------------------------------
# 兼容 re-export：拆包后仍从这里导出全部符号（含私有），既有 import 零改动。
# 新代码请直接从 `agent_tools.web_search.<模块>` 导入。
# （BaiduSearchEngine / DuckDuckGoSearchEngine 2026-11 已搬 `旧版实现`，
#  不再从这里导出；连同只被它们用到的解析族一起搬走。）
# ---------------------------------------------------------------------------
from agent_tools.web_search.foundation import (  # noqa: F401
    DEFAULT_USER_AGENT,
    SearchEngine,
    SearchResult,
    _BLOCK_LEVEL_TAGS,
    _HTMLDOMBuilder,
    _HTMLNode,
    _HTMLTextExtractor,
    _NO_TEXT_TAGS,
    _charset_from_content_type,
    _clamp_max_results,
    _decode_json,
    _get_json,
    _normalize_whitespace,
    _parse_html,
    _post_json,
    _request_bytes,
    _require_api_key,
    _validate_url,
)
from agent_tools.web_search.providers import (  # noqa: F401
    BaiduQianfanSearchEngine,
    BingRssSearchEngine,
    BingSearchEngine,
    BochaSearchEngine,
    BraveSearchEngine,
    DoubaoSearchEngine,
    ExaSearchEngine,
    SerperSearchEngine,
    So360SearchEngine,
    SogouSearchEngine,
    TavilySearchEngine,
    _BING_SNIPPET_CLASS_PARTS,
    _SO360_SNIPPET_CLASS_PARTS,
    _SOGOU_SNIPPET_CLASS_PARTS,
    _absolutize_url,
    _class_contains_any,
    _extract_bing_result,
    _extract_so360_result,
    _extract_sogou_result,
    _first_link_in_heading,
    _first_link_with_href,
    _first_list_item,
    _format_doubao_snippet,
    _is_bing_result_container,
    _is_so360_result_container,
    _is_sogou_result_container,
    _longest_text_among,
    _parse_bing_rss_results,
    _parse_html_results,
)
from agent_tools.web_search.routing import (  # noqa: F401
    DEFAULT_KEYED_PROVIDERS,
    DEFAULT_KEYLESS_PROVIDERS,
    RoutingSearchEngine,
    _DEFAULT_SEARCH_CACHE_TTL_SECONDS,
    _DEFAULT_SEARCH_MIN_INTERVAL_SECONDS,
    _DOMESTIC_PROVIDERS,
    _KEYED_ENGINE_FACTORIES,
    _KEYLESS_ENGINE_FACTORIES,
    _RequestThrottle,
    _SEARCH_CACHE_MAX_ENTRIES,
    _SEARCH_MIN_INTERVAL_FACTORS,
    _SearchResultCache,
    _create_engines,
    _default_keyless_engines,
    _is_global_search_query,
    _keyed_provider_env_hint,
    _rewrite_search_query,
    _with_available_keys,
    create_keyed_engines,
    create_keyless_engines,
    create_search_engine,
)
from agent_tools.web_search.ranking import (  # noqa: F401
    _SEARCH_URL_TRACKING_PARAMS,
    _build_search_citations,
    _deduplicate_and_rank_results,
    _normalize_search_url,
    _search_result_score,
)
