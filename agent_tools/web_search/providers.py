"""搜索 provider 实现：11 个源，统一把各自响应归一成 `SearchResult`。

分三类：

- **免 Key（页面抓取 / RSS）**：`BingSearchEngine`（bing）、`SogouSearchEngine`、
  `So360SearchEngine`、`BingRssSearchEngine`（**默认不在链上**，条款受限）；
- **带 Key（结构化 API）**：`BaiduQianfanSearchEngine` / `DoubaoSearchEngine` /
  `BochaSearchEngine`（国内）、`TavilySearchEngine` / `BraveSearchEngine` /
  `SerperSearchEngine` / `ExaSearchEngine`（境外）；
- **解析辅助**：各家的 DOM 结果容器判定与抽取（`_parse_html_results` 统一收敛
  免 Key 源的"容器判定 + 字段抽取 + 绝对化链接"）。

2026-11 已把两个失效的免 Key 源及其解析族搬去 `旧版实现`：
`BaiduSearchEngine`（百度网页抓取，实测已失效）、`DuckDuckGoSearchEngine`（本机实测
不可达），连同 `_BaiduSearchResultParser` / `_DuckDuckGoSearchResultParser` 等只被它们
用到的符号。两者**本来就不在**任何默认链 / 工厂表（`routing._KEYLESS_ENGINE_FACTORIES`
只有 bing_rss / bing / sogou / so360）里，因此搬走不改变默认行为；要单独注入调试请从
`deprecated.legacy_providers` 导入。

实现约定（与 `foundation.SearchEngine` 的 docstring 一致）：空查询抛 `ToolError`、
`max_results` 经 `_clamp_max_results` 钳到 1–10、结果做归一化并丢弃空 url、
title 为空时用 url 兜底、网络层失败一律转 `ToolError`。

脆弱性是已知代价：页面结构与反爬策略一变就要修，因此免 Key 源只作**兜底**，
主力位置留给返回结构化结果的带 Key 源（顺序见 `routing`）。

拆自 `agent_tools/web_tools.py`（2026-11，纯搬移、行为不变）。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from abc import abstractmethod
from typing import Any, Callable, Iterable
from xml.etree import ElementTree

from agent_tools.base import ToolError
from agent_tools.web_search.foundation import (
    DEFAULT_USER_AGENT,
    SearchEngine,
    SearchResult,
    _HTMLNode,
    _clamp_max_results,
    _fetch_bytes,
    _fetch_html,
    _get_json,
    _normalize_whitespace,
    _parse_html,
    _post_json,
    _require_api_key,
    _require_query,
)

__all__ = [
    "BaiduQianfanSearchEngine",
    "BochaSearchEngine",
    "BraveSearchEngine",
    "DoubaoSearchEngine",
    "ExaSearchEngine",
    "SerperSearchEngine",
    "So360SearchEngine",
    "SogouSearchEngine",
    "TavilySearchEngine",
]


class _HtmlSearchEngine(SearchEngine):
    """免 Key 的**页面抓取**型 provider 基类（模板方法：流程只写一遍）。

    子类只声明，不写流程：`name` / `search_url` / `query_param`（各家的查询参数名
    不同：bing 与 360 是 `q`、搜狗是 `query`；已搬去 `旧版实现`
    的百度源用的是 `wd`，仍然继承本基类）与 `_parse_results`。

    此前 Bing / 搜狗 / 360 / DuckDuckGo 四个源各抄了一份约 25 行的 `search()`
    （空查询挡掉 → urlencode → 带 UA/Accept-Language 发请求 → 按 Content-Type
    解码 → 解析）：改一次 UA 或语言头就得改四处，漏一处就变成"某个源悄悄用旧头"。
    """

    search_url: str = ""
    query_param: str = "q"
    # 免 Key 源都是中文站点抓取，默认声明中文优先（影响返回语言/排序，也减少
    # "跳转到国际版"这类分支）；不需要的源在子类里显式置 None。
    accept_language: str | None = "zh-CN,zh;q=0.9"
    # 单次响应读取上限：结果页远小于 1 MB，截断读取可避免被超大响应拖住。
    max_bytes: int = 1_000_000

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout: int = 10,
    ) -> list[SearchResult]:
        text = _require_query(query)
        url = self.search_url + "?" + urllib.parse.urlencode({self.query_param: text})
        html = _fetch_html(
            url,
            timeout=timeout,
            accept_language=self.accept_language,
            max_bytes=self.max_bytes,
        )
        return self._parse_results(html, _clamp_max_results(max_results))

    @abstractmethod
    def _parse_results(self, html: str, max_results: int) -> list[SearchResult]:
        """解析结果页（`max_results` 已钳到 1–10）。"""


class _KeyedSearchEngine(SearchEngine):
    """带 API Key 的 provider 基类（`__init__` / 缺 Key 报错 / 空查询 / 结果映射）。

    子类只实现 `_search()`：拿**已归一化**的 `query` 与**已钳制**的
    `max_results` 发请求并映射结果。三件每次都一样的活在这里写一遍：

    - `api_key` 的来源（显式传入优先于环境变量）；
    - **缺 Key 在发请求前就报错**：Key 缺失是配置问题，不该浪费一次往返，也不该
      被路由层当成"这个源挂了"而静默降级；
    - **空查询在发请求前就挡掉**：否则会白发一次**付费**请求（此前只有免 Key 源
      实现了这条契约，7 个带 Key 源空串照发）。
    """

    api_key_env: str = ""
    endpoint: str = ""

    def __init__(self, api_key: str | None = None) -> None:
        # 显式传入优先于环境变量：便于测试注入假 Key、也便于将来从配置读。
        self.api_key = api_key or os.getenv(self.api_key_env)

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout: int = 10,
    ) -> list[SearchResult]:
        _require_api_key(self.name, self.api_key, self.api_key_env)
        return self._search(
            _require_query(query),
            max_results=_clamp_max_results(max_results),
            timeout=timeout,
        )

    @abstractmethod
    def _search(
        self,
        query: str,
        *,
        max_results: int,
        timeout: int,
    ) -> list[SearchResult]:
        """发请求并把结果映射成 `SearchResult`（`max_results` 已钳到 1–10）。"""


def _map_result_items(
    items: Iterable[Any],
    *,
    limit: int,
    url_key: str = "url",
    title_keys: tuple[str, ...] = ("title",),
    snippet: Callable[[dict[str, Any]], str] | None = None,
) -> list[SearchResult]:
    """把 provider 的"结果数组"映射成 `SearchResult` 列表（7 个带 Key 源共用）。

    统一三条约定（此前每个源各抄一遍循环，漏一条就是"某个源的结果缺引用"）：
    - **丢弃无 url 的条目**：本工具的输出会被模型当引用用，没有链接的条目等于
      不可核实的断言；
    - **title 缺失时用 url 兜底**，保证非空；
    - 只取前 `limit` 条，并跳过非 dict 的脏数据（外部 API 的数组里混进 null 是
      常见现象，一条坏数据不该让整次搜索失败）。
    """
    results: list[SearchResult] = []
    for item in list(items or [])[:limit]:
        if not isinstance(item, dict):
            continue
        url = str(item.get(url_key) or "").strip()
        if not url:
            continue
        title = ""
        for key in title_keys:
            title = str(item.get(key) or "").strip()
            if title:
                break
        snippet_text = (
            snippet(item)
            if snippet is not None
            else str(item.get("snippet") or "").strip()
        )
        results.append(
            SearchResult(title=title or url, url=url, snippet=snippet_text)
        )
    return results




class BingRssSearchEngine(SearchEngine):
    """必应搜索的 **RSS 输出**（`format=rss`，无需任何 API Key）。

    为什么它值得保留：必应对该参数返回的是结构化 XML（`<item>` 里的 title /
    link / description），响应体只有几 KB —— 既省解码，也省掉一整层脆弱的 HTML
    结构解析。

    **默认不在免 Key 链上**：必应 RSS 的版权声明限「个人非商业用途、
    在 RSS 聚合器中呈现必应结果」，其他用途需微软书面许可。要启用就在 `config.json`
    的 `search.keyless_providers` 里显式写上 `bing_rss`，或传 `include_bing_rss=True`
    （见 README.md）。

    它**不走 `_HtmlSearchEngine` 模板**：RSS 要拿原始字节（见下面 search 的注释），
    Accept 头与解析路径都与 HTML 抓取不同。
    """

    name = "bing_rss"
    search_url = "https://cn.bing.com/search"

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout: int = 10,
    ) -> list[SearchResult]:
        text = _require_query(query)
        url = self.search_url + "?" + urllib.parse.urlencode(
            {"q": text, "format": "rss"}
        )
        # 抓的是国内版域名 cn.bing.com：www.bing.com 会先按地区重定向一次。
        raw_body = _fetch_bytes(
            url,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "application/rss+xml,application/xml,text/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9",
            },
            timeout=timeout,
        )
        # 把**原始字节**交给解析器（见 `_fetch_bytes` 的说明：RSS 自带 encoding
        # 声明，字符集交给 XML 声明自己说了算）。
        return _parse_bing_rss_results(raw_body, _clamp_max_results(max_results))




class BingSearchEngine(_HtmlSearchEngine):
    """必应网页搜索（HTML 抓取，无需 API Key）。

    结果结构多年稳定：容器 `li.b_algo`、标题链接 `h2 > a`、摘要 `div.b_caption`；
    同一容器里还有站点图标链接 `a.tilk`（指向同一目标 URL），作为标题缺失时的兜底。
    页面改版或触发风控时宁可抛 `ToolError` 让路由换源，也不返回半截垃圾。
    """

    name = "bing"
    search_url = "https://cn.bing.com/search"

    def _parse_results(self, html: str, max_results: int) -> list[SearchResult]:
        return _parse_html_results(
            html,
            _is_bing_result_container,
            _extract_bing_result,
            max_results,
        )




class SogouSearchEngine(_HtmlSearchEngine):
    """搜狗网页搜索（HTML 抓取，无需 API Key）。

    结果容器有两种：普通网页结果 `div.rb`、垂直/聚合卡片 `div.vrwrap`；标题都固定在
    `h3 > a` 里。**链接形态是主要陷阱**：普通结果的 href 是 `/link?url=...` 跳转
    （短令牌，页面里拿不到目标地址），聚合卡片才是直链。

    本实现对 `/link?url=...` **不逐条解跳转**：解开要为每条结果再发一次 HTTP
    （N 次额外往返，语音场景直接变成可见延迟）。该跳转链接本身可直接访问（302 到
    目标），因此补成绝对地址后原样交给上层，避免"为了漂亮的 url 字段付出延迟"。
    这是与 `SearchResult.url`"可直接访问"约定一致的取舍，已登记在
    README.md。
    """

    name = "sogou"
    search_url = "https://www.sogou.com/web"
    query_param = "query"
    site_root = "https://www.sogou.com"

    def _parse_results(self, html: str, max_results: int) -> list[SearchResult]:
        return _parse_html_results(
            html,
            _is_sogou_result_container,
            _extract_sogou_result,
            max_results,
        )




class So360SearchEngine(_HtmlSearchEngine):
    """360 搜索（`so.com`，HTML 抓取，无需 API Key）。

    容器是 `li.res-list`（注意是 `li` 不是 `div`），标题 `h3.res-title > a`，
    摘要 `p.res-desc`。与搜狗不同，360 在标题链接上直接给了**真实目标地址**
    ——`data-mdurl` 属性；href 反而是 `so.com/link?m=...` 跳转。因此优先取
    `data-mdurl`，取不到才退化为补全后的跳转链接。
    """

    name = "so360"
    search_url = "https://www.so.com/s"
    site_root = "https://www.so.com"

    def _parse_results(self, html: str, max_results: int) -> list[SearchResult]:
        return _parse_html_results(
            html,
            _is_so360_result_container,
            _extract_so360_result,
            max_results,
        )




class TavilySearchEngine(_KeyedSearchEngine):
    """Tavily 搜索 API，面向 Agent 的结构化搜索结果。"""

    name = "tavily"
    # 环境变量名声明在类上（而不是散落在 __init__ 里）：报错文案需要它，
    # 测试也可以用同一个名字打桩。
    api_key_env = "TAVILY_API_KEY"
    endpoint = "https://api.tavily.com/search"

    def _search(
        self,
        query: str,
        *,
        max_results: int,
        timeout: int,
    ) -> list[SearchResult]:
        payload = {
            "api_key": self.api_key,
            "query": query,
            "max_results": max_results,
            # basic 深度：更快更便宜；Agent 场景要的是"找到链接"而不是"读完正文"。
            "search_depth": "basic",
        }
        data = _post_json(
            self.endpoint,
            payload,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        return _map_result_items(
            data.get("results", []),
            limit=max_results,
            # Tavily 的正文片段字段叫 content，兼容旧名 snippet。
            snippet=lambda item: str(
                item.get("content") or item.get("snippet") or ""
            ).strip(),
        )




class BraveSearchEngine(_KeyedSearchEngine):
    """Brave Search API，适合独立索引与隐私友好的搜索。"""

    name = "brave"
    api_key_env = "BRAVE_SEARCH_API_KEY"
    endpoint = "https://api.search.brave.com/res/v1/web/search"

    def _search(
        self,
        query: str,
        *,
        max_results: int,
        timeout: int,
    ) -> list[SearchResult]:
        # 唯一一个用 GET + 查询参数传 Key 的 provider（Key 在请求头的
        # X-Subscription-Token 里，不进 URL，因此不会出现在日志/代理记录中）。
        url = self.endpoint + "?" + urllib.parse.urlencode(
            {"q": query, "count": max_results}
        )
        data = _get_json(
            url,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": self.api_key or "",
            },
            timeout=timeout,
        )
        # Brave 把结果放在 web.results 下（同一个响应里还有 news/video 等其它集合，
        # 这里只要网页结果）；它的摘要字段叫 description。
        return _map_result_items(
            data.get("web", {}).get("results", []),
            limit=max_results,
            snippet=lambda item: str(item.get("description") or "").strip(),
        )




class SerperSearchEngine(_KeyedSearchEngine):
    """Serper.dev 提供的 Google 搜索结构化结果。"""

    name = "serper"
    api_key_env = "SERPER_API_KEY"
    endpoint = "https://google.serper.dev/search"

    def _search(
        self,
        query: str,
        *,
        max_results: int,
        timeout: int,
    ) -> list[SearchResult]:
        data = _post_json(
            self.endpoint,
            {"q": query, "num": max_results},
            headers={
                "Content-Type": "application/json",
                # Serper 用 X-API-KEY 头（不是 Authorization）。
                "X-API-KEY": self.api_key or "",
            },
            timeout=timeout,
        )
        # 只取 organic（自然结果）：answerBox / peopleAlsoAsk 等块结构不同，
        # 混进统一结构会得到一堆空 url 的条目；它的链接字段叫 link。
        return _map_result_items(
            data.get("organic", []),
            limit=max_results,
            url_key="link",
        )




class ExaSearchEngine(_KeyedSearchEngine):
    """Exa 搜索 API，偏向自然语言语义检索与正文提取。"""

    name = "exa"
    api_key_env = "EXA_API_KEY"
    endpoint = "https://api.exa.ai/search"

    def _search(
        self,
        query: str,
        *,
        max_results: int,
        timeout: int,
    ) -> list[SearchResult]:
        data = _post_json(
            self.endpoint,
            {
                "query": query,
                "numResults": max_results,
                # 顺手要 500 字正文：Exa 的强项就是正文提取，摘要字段往往为空，
                # 有正文才能给出有信息量的 snippet。
                "contents": {"text": {"maxCharacters": 500}},
            },
            headers={
                "Content-Type": "application/json",
                # Exa 用小写 x-api-key（大小写不敏感但保持与官方示例一致）。
                "x-api-key": self.api_key or "",
            },
            timeout=timeout,
        )
        return _map_result_items(
            data.get("results", []),
            limit=max_results,
            # 优先正文，其次 highlights 的第一条（Exa 另一种摘要形态）。
            snippet=lambda item: str(
                item.get("text") or _first_list_item(item.get("highlights")) or ""
            ).strip(),
        )




class BochaSearchEngine(_KeyedSearchEngine):
    """博查 Web Search API，面向国内环境的中文 Agent 搜索。"""

    name = "bocha"
    api_key_env = "BOCHA_API_KEY"
    endpoint = "https://api.bochaai.com/v1/web-search"

    def _search(
        self,
        query: str,
        *,
        max_results: int,
        timeout: int,
    ) -> list[SearchResult]:
        data = _post_json(
            self.endpoint,
            {
                "query": query,
                "count": max_results,
                # noLimit：不限制时间范围（搜索是"查资料"而不是"看新闻"）；
                # summary=False：不要额外付费的长摘要，snippet 够用。
                "freshness": "noLimit",
                "summary": False,
            },
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            timeout=timeout,
        )

        # 博查的失败是 HTTP 200 + body 里的业务码（code != 200），
        # 因此必须显式检查，否则会静默返回空结果。
        code = data.get("code")
        if code is not None and int(code) != 200:
            message = data.get("msg") or data.get("message") or f"code={code}"
            raise ToolError(f"博查搜索失败：{message}")

        # 成功时结果在 data 里；也兼容"没有 data 包裹"的形态。
        payload = data.get("data", data)
        web_pages = payload.get("webPages", {})
        if not isinstance(web_pages, dict):
            web_pages = {}
        return _map_result_items(
            web_pages.get("value", []),
            limit=max_results,
            # 博查网页结果的标题字段是 name（不是 title），摘要字段是 summary。
            title_keys=("name", "title"),
            snippet=lambda item: str(
                item.get("summary") or item.get("snippet") or ""
            ).strip(),
        )




class BaiduQianfanSearchEngine(_KeyedSearchEngine):
    """百度千帆 AI 搜索官方接口，返回结构化引用结果。"""

    name = "baidu_qianfan"
    api_key_env = "BAIDU_QIANFAN_API_KEY"
    endpoint = "https://qianfan.baidubce.com/v2/ai_search/web_search"

    def _search(
        self,
        query: str,
        *,
        max_results: int,
        timeout: int,
    ) -> list[SearchResult]:
        data = _post_json(
            self.endpoint,
            {
                # 千帆是"对话式"接口：查询要包成 messages，而不是 query 字段。
                "messages": [{"role": "user", "content": query}],
                "search_source": "baidu_search_v2",
                # 结果数量藏在资源类型过滤器里（top_k），不是顶层 max_results。
                "resource_type_filter": [{"type": "web", "top_k": max_results}],
            },
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            timeout=timeout,
        )

        # 千帆的业务码：code == 0 才是成功（与博查的 200 不同）。
        code = data.get("code")
        if code is not None and int(code) != 0:
            message = data.get("message") or data.get("msg") or f"code={code}"
            raise ToolError(f"百度千帆搜索失败：{message}")

        # 千帆把网页结果放在 references 里（"引用"），字段是 title/url/content。
        return _map_result_items(
            data.get("references", []),
            limit=max_results,
            snippet=lambda item: str(
                item.get("content") or item.get("snippet") or ""
            ).strip(),
        )




class DoubaoSearchEngine(_KeyedSearchEngine):
    """火山引擎豆包搜索，面向国内 Agent 的长摘要联网搜索。"""

    name = "doubao"
    api_key_env = "DOUBAO_SEARCH_API_KEY"
    endpoint = "https://open.feedcoopapi.com/search_api/global_search"

    def _search(
        self,
        query: str,
        *,
        max_results: int,
        timeout: int,
    ) -> list[SearchResult]:
        data = _post_json(
            self.endpoint,
            {
                "query": query,
                "doc_count": max_results,
                # 摘要放宽到 600 字（比别家长）：豆包返回的是"长摘要"形态，
                # 截太短会丢掉关键信息；max_image_count_per_doc=0 表示
                # 不要随文档返回图片（我们不做图片展示）。
                "max_snippet_length": 600,
                "max_image_count_per_doc": 0,
            },
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            timeout=timeout,
        )

        # 火山引擎的错误结构嵌在 ResponseMetadata.Error 里（HTTP 也可能仍是 200）。
        error = data.get("ResponseMetadata", {}).get("Error")
        if error:
            message = error.get("Message") or json.dumps(error, ensure_ascii=False)
            raise ToolError(f"豆包搜索失败：{message}")

        # 结果路径是 Result.Documents，字段名首字母大写（火山引擎风格）；
        # Snippet 是结构化片段数组，要拼成一段文本（见 `_format_doubao_snippet`：
        # 会把来源域名与发布时间也带上）。
        return _map_result_items(
            data.get("Result", {}).get("Documents", []),
            limit=max_results,
            url_key="Url",
            title_keys=("Title",),
            snippet=_format_doubao_snippet,
        )




def _first_link_with_href(node: _HTMLNode) -> _HTMLNode | None:
    """返回子树里第一个 href 非空的 `a` 标签。"""
    for candidate in node.iter_nodes():
        if candidate.tag == "a" and candidate.attrs.get("href", "").strip():
            return candidate
    return None




def _class_contains_any(node: _HTMLNode, parts: tuple[str, ...]) -> bool:
    """节点的任一 class 名包含给定片段之一（子串匹配，容忍 `c-abstract-new` 这类后缀）。"""
    return any(part in class_name for class_name in node.class_names() for part in parts)




# 各免 Key 源摘要所在的候选类名：摘要位置的类名随版本漂移，取"候选里最长的一段"，
# 比绑定单一类名耐改版（摘要抽取的统一启发式，见 `_longest_text_among`）。
_BING_SNIPPET_CLASS_PARTS = ("b_caption", "b_lineclamp", "b_snippet")


_SOGOU_SNIPPET_CLASS_PARTS = ("ft", "str_info", "str-text-info", "space-txt", "fz-mid")


_SO360_SNIPPET_CLASS_PARTS = ("res-desc", "res-comm-con", "res-abstract")




def _parse_html_results(
    html: str,
    is_container,
    extract,
    max_results: int,
) -> list[SearchResult]:
    """HTML 结果页的通用解析：定位容器 → 逐条抽取 → 按 url 去重 → 截断。

    抽不出来（返回 None）的容器直接跳过，而不是让整页失败：结果页里混着广告位、
    天气卡片、"相关搜索"这类同构但非结果的块，跳过它们是常态而非异常。
    """
    root = _parse_html(html)
    results: list[SearchResult] = []
    seen_urls: set[str] = set()
    for container in root.find_all(is_container):
        result = extract(container)
        if result is None or result.url in seen_urls:
            continue
        seen_urls.add(result.url)
        results.append(result)
        if len(results) >= max_results:
            break
    return results




def _absolutize_url(base_url: str, href: str) -> str | None:
    """把结果链接补成可直接访问的绝对 http(s) URL；不可用则返回 None。

    处理三种真实形态：`//host/path`（协议相对）、`/path`（站内相对）、直接绝对 URL。
    `#` 锚点、`javascript:`、`data:` 一律判为无效——它们不是"可以去读的页面"，
    让它们进结果只会污染引用编号。
    """
    href = (href or "").strip()
    if not href or href.startswith(("#", "javascript:", "data:")):
        return None
    if href.startswith("//"):
        return "https:" + href
    if href.startswith("/"):
        return base_url.rstrip("/") + href
    if href.startswith(("http://", "https://")):
        return href
    return None




def _first_link_in_heading(node: _HTMLNode) -> _HTMLNode | None:
    """找标题链接：在 `h2` / `h3` 里取第一个带 href 的 `a`。

    这几家（必应 / 搜狗 / 360）都把结果标题固定放在 `h2` 或 `h3` 里，而页面上的
    其它 `a`（翻页、相关搜索、站点图标）都在标题之外——只认标题位置能显著减少误抽。
    """
    for heading in node.find_all(lambda child: child.tag in {"h2", "h3"}):
        link = _first_link_with_href(heading)
        if link is not None:
            return link
    return None




def _longest_text_among(node: _HTMLNode, class_parts: tuple[str, ...]) -> str:
    """在若干候选类名里取**最长**的一段文本（摘要抽取的统一启发式）。

    为什么不按固定类名取：各家对摘要用的类名都随版本变化。取最长者的启发式更耐改版，
    代价是偶尔会把"相关搜索"之类的长文本当摘要——对搜索场景可以接受（错误摘要只会
    降低可读性，不会误导引用，因为 url 才是引用凭据）。
    """
    best = ""
    for candidate in node.find_all(
        lambda child: _class_contains_any(child, class_parts)
    ):
        text = _normalize_whitespace(candidate.text_content())
        if len(text) > len(best):
            best = text
    return best




def _is_bing_result_container(node: _HTMLNode) -> bool:
    """必应结果容器：`li.b_algo`（多年稳定的类名）。"""
    return node.tag == "li" and node.has_class("b_algo")




def _extract_bing_result(node: _HTMLNode) -> SearchResult | None:
    """抽取必应的一条结果：标题 `h2 > a`，退化用站点图标链接 `a.tilk`。"""
    link = _first_link_in_heading(node)
    if link is None:
        # 部分卡片（新闻/视频聚合）把链接挂在 `a.tilk` 上，没有 h2。
        tilks = node.find_all(lambda child: child.tag == "a" and child.has_class("tilk"))
        link = tilks[0] if tilks else None
    if link is None:
        return None

    title = _normalize_whitespace(link.text_content())
    url = _absolutize_url("https://cn.bing.com", link.attrs.get("href", ""))
    if not title or not url:
        return None
    return SearchResult(
        title=title,
        url=url,
        snippet=_longest_text_among(node, _BING_SNIPPET_CLASS_PARTS),
    )




def _is_sogou_result_container(node: _HTMLNode) -> bool:
    """搜狗结果容器：普通结果 `div.rb`，垂直/聚合卡片 `div.vrwrap`。"""
    if node.tag != "div":
        return False
    return node.has_class("rb") or node.has_class("vrwrap")




def _extract_sogou_result(node: _HTMLNode) -> SearchResult | None:
    """抽取搜狗的一条结果（链接多为 `/link?url=...` 跳转，见引擎 docstring）。"""
    link = _first_link_in_heading(node)
    if link is None:
        return None

    title = _normalize_whitespace(link.text_content())
    url = _absolutize_url("https://www.sogou.com", link.attrs.get("href", ""))
    if not title or not url:
        return None
    return SearchResult(
        title=title,
        url=url,
        snippet=_longest_text_among(node, _SOGOU_SNIPPET_CLASS_PARTS),
    )




def _is_so360_result_container(node: _HTMLNode) -> bool:
    """360 结果容器：`li.res-list`（注意是 li。同页还有天气卡片等同构块）。"""
    return node.tag == "li" and node.has_class("res-list")




def _extract_so360_result(node: _HTMLNode) -> SearchResult | None:
    """抽取 360 的一条结果：优先用 `data-mdurl` 给出的真实目标地址。"""
    link = _first_link_in_heading(node)
    if link is None:
        return None

    title = _normalize_whitespace(link.text_content())
    # `data-mdurl` 是 360 直接给的目标地址；href 反而是 `so.com/link?m=...` 跳转。
    url = _absolutize_url("https://www.so.com", link.attrs.get("data-mdurl", ""))
    if not url:
        url = _absolutize_url("https://www.so.com", link.attrs.get("href", ""))
    if not title or not url:
        return None
    return SearchResult(
        title=title,
        url=url,
        snippet=_longest_text_among(node, _SO360_SNIPPET_CLASS_PARTS),
    )




def _parse_bing_rss_results(raw_body: bytes, max_results: int) -> list[SearchResult]:
    """解析必应 RSS：`<item>` 里取 title / link / description。

    入参是**原始字节**：RSS 头带 `encoding=` 声明，先 decode 再解析会抛
    "Unicode strings with encoding declaration are not supported"。
    被限流或改版时会返回 HTML 错误页 → 解析失败 → 抛 `ToolError`（让路由换源），
    而不是当成"这个源可用但没搜到"。
    """
    try:
        root = ElementTree.fromstring(raw_body)
    except ElementTree.ParseError as exc:
        raise ToolError("必应 RSS 返回了非 XML 内容（可能被限流或已改版）。") from exc

    # 根节点必须是 RSS / Atom：被限流或跳转到验证页时，返回的可能是一个**格式合法**
    # 的 HTML 文档（`<html>...</html>` 本身就是良构 XML）。那种情况如果放过去，
    # 会变成"解析成功、0 条结果"，被路由层理解成"这个源可用但确实没搜到"——
    # 与"源已不可用"是两回事，必须显式报错。
    root_tag = root.tag.split("}")[-1].lower() if isinstance(root.tag, str) else ""
    if root_tag not in {"rss", "feed"}:
        raise ToolError("必应 RSS 返回的不是 RSS/Atom 内容（可能被限流或已改版）。")

    results: list[SearchResult] = []
    seen_urls: set[str] = set()
    for item in root.iter("item"):
        title = _normalize_whitespace(item.findtext("title") or "")
        url = (item.findtext("link") or "").strip()
        # 只收 http(s) 链接：RSS 里偶有相对地址或缺链接的条目，它们没法被引用。
        if not title or not url.startswith(("http://", "https://")):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=_normalize_whitespace(item.findtext("description") or ""),
            )
        )
        if len(results) >= max_results:
            break
    return results




def _first_list_item(value: object) -> str | None:
    """取列表的首个字符串元素（Exa 的 highlights 形态）；否则返回 None。"""
    if isinstance(value, list) and value and isinstance(value[0], str):
        return value[0]
    return None




def _format_doubao_snippet(item: dict) -> str:
    """把豆包的 Snippet 结构拼成一段文本（来源域名 + 发布时间 + 正文片段）。

    为什么要拼：豆包的 Snippet 是 `[{Type: "text", Text: ...}, ...]` 的数组，
    直接 str() 会得到一大串带花括号的字典；只保留 `Type == "text"` 的片段，
    并额外附上来源域名与发布时间 —— 这两项对"这条信息可信吗、多新"很关键。
    """
    hostname = str(item.get("HostInfo", {}).get("Hostname", "")).strip()
    publish_time = str(item.get("DocumentInfo", {}).get("PublishTime", "")).strip()

    text_parts: list[str] = []
    # `or []` 兜住 None；逐项判 dict 与 Type：Snippet 里也可能有图片等其它类型。
    for part in item.get("Snippet", []) or []:
        if not isinstance(part, dict) or part.get("Type") != "text":
            continue
        text = str(part.get("Text", "")).strip()
        if text:
            text_parts.append(text)

    lines: list[str] = []
    if hostname:
        lines.append(f"来源：{hostname}")
    if publish_time:
        lines.append(f"时间：{publish_time}")
    if text_parts:
        lines.append("\n".join(text_parts))
    return "\n".join(lines)
