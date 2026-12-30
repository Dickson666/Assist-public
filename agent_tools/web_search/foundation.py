"""搜索基础设施：结果契约 + HTTP 请求 + HTML DOM 解析（无 provider 逻辑）。

放在最底层是因为上面三层（provider 实现 / 路由 / 排序）都要用它，而它只用标准库。
三个子部分：

1. **结果契约**：`SearchResult`（所有 provider 的输出契约，冻结 dataclass）与
   `SearchEngine`（唯一接口 `search(query, *, max_results, timeout)`）；
2. **HTTP**：统一 UA 与"发请求 → 只抛 `ToolError`"的转换（`_request_bytes` /
   `_get_json` / `_post_json`），外加 URL 安全校验（`_validate_url`：只允许
   http/https 且拒绝本机地址，防 `file://` 与"让 agent 打自己内网"）、
   字符集解码、`_require_api_key`（缺 Key 在发请求前就报错）与结果数钳制；
3. **DOM**：一个只够用的极小 DOM（`_parse_html` → `_HTMLNode` 树）与正文抽取
   （`_HTMLTextExtractor`）。免 Key 源靠页面结构解析、`web_fetch` 靠它取正文，
   两者共用同一棵树，避免"同一页两种解析结果"。

不变量：错误一律是 `ToolError`（不泄露 urllib 原始异常），这是路由层能"逐个尝试
下一个源"的前提 —— 它只捕获 `ToolError`。

拆自 `agent_tools/web_tools.py`（2026-11，纯搬移、行为不变）。
"""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from html.parser import HTMLParser

from agent_tools.base import ToolError




# 固定 UA：默认的 `Python-urllib/3.x` 会被不少站点直接拒绝或返回精简页。
# 值本身是项目代号，不带版本指纹意义上的浏览器伪装（如需伪装应显式评估合规性）。
DEFAULT_USER_AGENT = "my-assist-agent/0.1"




@dataclass(frozen=True)
class SearchResult:
    """搜索结果的统一结构：**所有** provider 的输出契约。

    - `title`：结果标题（provider 未给标题时用 url 兜底，保证非空）；
    - `url`：可**直接访问**的链接（中转/跳转链接必须在此处还原成目标地址，
      见 `_resolve_baidu_result_url` / `_resolve_duckduckgo_redirect`）；
    - `snippet`：摘要或正文片段，允许为空字符串。

    冻结 dataclass：结果会在去重、排序、引用编号之间被反复传递，
    任何环节就地修改都会让"最终引用"与"被引用的结果"对不上。
    """

    title: str
    url: str
    snippet: str = ""




class SearchEngine(ABC):
    """可替换的搜索 provider 基类（统一抽象，见模块 docstring 的第 1 层）。

    实现约定：
    - 空查询抛 `ToolError`（不要返回空列表：那会被路由层理解成"搜到了 0 条"）；
    - `max_results` 用 `_clamp_max_results()` 钳到 1–10（各家的上限与语义不同：
      Tavily/Brave 叫 max_results/count、Exa 叫 numResults、博查叫 count、
      千帆放在 resource_type_filter.top_k 里）；
    - 结果做字符串归一化 + 空 url 过滤 + 空 title 用 url 兜底；
    - 网络层 / JSON 解析失败一律转 `ToolError`，不把 urllib 异常抛给上层。

    不需要 API Key 的实现走页面抓取或 RSS：`BingSearchEngine` / `SogouSearchEngine` /
    `So360SearchEngine`（HTML 抓取）、`BingRssSearchEngine`（必应 RSS，**默认不在
    默认链上**，条款受限，要显式启用）——这三个是 `providers.py` 里在世的那批；
    另有两个已不在任何链上的源（`BaiduSearchEngine` 实测已失效、`DuckDuckGoSearchEngine`
    本机不可达）2026-11 已搬进 `旧版实现`，保留仅供单独注入调试。
    脆弱性是已知代价：页面结构或反爬策略一变就要修，因此免 Key 源只作**兜底源**，
    主力位置留给返回结构化结果的带 Key 源。
    """

    name: str

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout: int = 10,
    ) -> list[SearchResult]:
        """搜索网页并返回规范化结果。"""




# 块级标签：文本抽取时在它们两侧补空格，避免"<div>标题</div><div>摘要</div>"被
# 粘成"标题摘要"。行内标签（strong/em/span/a/code…）**不补**，否则
# "<em>北京天气</em>预报" 会被拆成"北京天气 预报"。
_BLOCK_LEVEL_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
        "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3",
        "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre",
        "section", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
    }
)


# 整棵子树都不是"页面文本"的标签：混进摘要会得到一串 JS/CSS。
_NO_TEXT_TAGS = frozenset({"script", "style", "noscript"})




class _HTMLNode:
    """极简 DOM 节点：只服务搜索结果页解析（不引第三方依赖）。

    文本用 `parts`（`str` 与子节点按**文档序**混排）表示，而不是把文本单独挂在
    节点上：后者在遇到行内标签时会丢顺序——`<a>北京<strong>天气</strong>预报</a>`
    会被拼成"北京预报 天气"（这条在必应/搜狗/360 的标题上**真实出现过**，
    三家的标题都带 `<strong>`/`<em>` 高亮）。`children` 仍保留全部子节点，
    供 `iter_nodes` / `find_all` 遍历使用。
    """

    def __init__(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]] | None = None,
    ) -> None:
        # 标签名与属性名统一小写：HTML 大小写不敏感，统一后才能稳定比较；
        # 属性值用 `or ""` 把 None（布尔属性如 `disabled`）归一成空串。
        self.tag = tag.lower()
        self.attrs = {name.lower(): value or "" for name, value in attrs or []}
        self.children: list[_HTMLNode] = []
        # 文档序的文本片段与子节点（见类 docstring 的顺序问题说明）。
        self.parts: list[str | _HTMLNode] = []

    def class_names(self) -> list[str]:
        """class 属性拆成列表（按空白切分，与 CSS 的 class 语义一致）。"""
        return self.attrs.get("class", "").split()

    def has_class(self, name: str) -> bool:
        """是否含指定 class（精确匹配单个 class 名，不是子串）。"""
        return name in self.class_names()

    def iter_nodes(self):
        """深度优先遍历所有后代（不含自身）。"""
        for child in self.children:
            yield child
            # 递归生成器：yield from 让遍历顺序是"子树优先"（前序）。
            yield from child.iter_nodes()

    def find_all(self, predicate) -> list[_HTMLNode]:
        """按谓词筛选后代节点（linear scan，页面规模小，够用）。"""
        return [node for node in self.iter_nodes() if predicate(node)]

    def text_content(self) -> str:
        """按文档序拼出节点及其后代的可见文本。

        - `script` / `style` / `noscript` 整棵子树返回空串；
        - 行内子节点原样相接（保住 "北京天气" 这类被高亮拆开的词）；
        - 块级子节点两侧补空格（保住 "标题" 与 "摘要" 的分隔）。
        结果通常还带多余空白，调用方一律再过一遍 `_normalize_whitespace`。
        """
        if self.tag in _NO_TEXT_TAGS:
            return ""
        chunks: list[str] = []
        for part in self.parts:
            if isinstance(part, str):
                chunks.append(part)
                continue
            inner = part.text_content()
            if inner and part.tag in _BLOCK_LEVEL_TAGS:
                chunks.append(" " + inner + " ")
            else:
                chunks.append(inner)
        return "".join(chunks)




class _HTMLDOMBuilder(HTMLParser):
    """把 HTML 流构建成 `_HTMLNode` 树（容错优先，不做严格校验）。"""

    def __init__(self) -> None:
        super().__init__()
        # 自造 root 节点：真实页面可能有多个顶层标签，需要统一挂载点。
        self.root = _HTMLNode("root")
        self._stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = _HTMLNode(tag, attrs)
        parent = self._stack[-1]
        parent.children.append(node)
        parent.parts.append(node)
        self._stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        # 从栈顶往下找匹配的开标签（而不是只看栈顶）：真实页面里未闭合标签很常见，
        # 只看栈顶会因为一个 `<br>` 就让整棵树的层级错位。
        for index in range(len(self._stack) - 1, 0, -1):
            if self._stack[index].tag == tag.lower():
                del self._stack[index:]
                break

    def handle_data(self, data: str) -> None:
        # 文本按出现顺序挂到"当前最深的开标签"的 parts 上；text_content() 按序拼接。
        if self._stack:
            self._stack[-1].parts.append(data)




def _parse_html(html: str) -> _HTMLNode:
    """解析 HTML 字符串，返回 DOM 根节点。"""
    builder = _HTMLDOMBuilder()
    builder.feed(html)
    # close() 触发解析器收尾（处理未闭合标签），保证栈内容被完整处理。
    builder.close()
    return builder.root




class _HTMLTextExtractor(HTMLParser):
    """HTML 正文抽取器：收集 `<title>` 与可见文本（供 `web_fetch` 使用）。"""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self._in_title = False
        # 忽略深度（而不是布尔标记）：script 里嵌套的内容也可能有同名标签，
        # 用深度计数保证正确配对。
        self._ignored_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        if tag in {"script", "style", "noscript"}:
            self._ignored_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        # `and self._ignored_depth` 防止页面里多出闭合标签时把计数压成负数。
        if tag in {"script", "style", "noscript"} and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        # title 的内容单独收集（不混进正文），因为它是"网页标题"这一独立字段。
        if self._in_title:
            self.title += data
            return
        if not self._ignored_depth:
            self._parts.append(data)

    def text(self) -> str:
        """把收集到的文本片段拼成一段（片段间用空格分隔，避免粘连）。"""
        return " ".join(self._parts)




def _validate_url(url: str) -> None:
    """URL 安全校验：只允许 http/https，且拒绝本机 / 内网地址。

    分三层：
    1. scheme 必须是 http / https —— 挡住 `file://`（本地文件读取）、
       `ftp://`、`data:` 等协议；
    2. 必须有 host（`http:///path` 这类畸形 URL 直接拒）；
    3. 字面 IP 不得是私有 / 回环 / 链路本地地址，另加一个 `localhost` 名字检查。

    已知边界（有意保持简单，不做 DNS 解析）：**只检查字面 IP**。像
    `http://127.0.0.1.nip.io/` 这种"域名解析到内网"的写法不会被拦下 ——
    要真正封死需要解析后校验并防 DNS rebinding，属于更大范围的设计（当前
    `web_fetch` 的权限级别是 `external_call`，默认不自动执行，是另一道防线）。
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ToolError("只支持 http 或 https URL。")
    if not parsed.netloc:
        raise ToolError("URL 缺少 host。")

    hostname = parsed.hostname or ""
    if hostname.lower() in {"localhost"}:
        raise ToolError("不允许访问 localhost。")

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        # 不是字面 IP（是域名）：本层放行，见 docstring 的"已知边界"。
        return

    if address.is_private or address.is_loopback or address.is_link_local:
        raise ToolError("不允许访问私有、回环或链路本地地址。")




def _charset_from_content_type(content_type: str) -> str:
    """从 Content-Type 头里取 charset，取不到返回 utf-8。

    只做"找 charset= 参数"这一件事，不处理引号包裹（`charset="gbk"` 会带着引号
    传给 codecs，Python 的解码器能容忍常见写法）。默认 utf-8 是现代站点的绝大多数
    情况；中文老站点靠这里取到的 gbk/gb2312 兜住。
    """
    _, _, params = content_type.partition(";")
    for param in params.split(";"):
        key, separator, value = param.strip().partition("=")
        if separator and key.lower() == "charset":
            return value.strip()
    return "utf-8"




def _normalize_whitespace(text: str) -> str:
    """把任意空白序列（含换行/缩进）压成单个空格。"""
    return " ".join(text.split())




def _request_bytes(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    method: str = "GET",
    data: bytes | None = None,
    timeout: int = 10,
    max_bytes: int = 1_000_000,
    error_prefix: str = "搜索请求失败",
) -> tuple[bytes, str]:
    """provider 共用的 HTTP 请求：返回 (响应体, Content-Type)。

    统一读上限 1 MB（`max_bytes` 可调：百度结果页只要 256 KiB 就截得住，读满
    一页可能含内联大图 base64 的响应纯属浪费）：响应超过这个量级说明返回的不是
    预期内容（错误页、登录页），截断读取比无限读取更安全。
    两类网络异常统一转 `ToolError`：路由层靠它来判定"这个源不可用"并降级。
    """
    request = urllib.request.Request(
        url,
        headers=headers or {},
        data=data,
        method=method,
    )
    try:
        body, content_type, _status, _final_url = _read_response(
            request, timeout, max_bytes
        )
    except urllib.error.HTTPError as exc:
        raise ToolError(f"{error_prefix}：HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise ToolError(f"{error_prefix}：{exc.reason}") from exc
    return body, content_type


def _read_response(
    request: urllib.request.Request,
    timeout: int,
    max_bytes: int,
) -> tuple[bytes, str, int, str]:
    """真正发请求并读回 (响应体, Content-Type, 状态码, **重定向后**的最终地址)。

    网络异常原样抛出（不在这里转 `ToolError`）：两个调用方对失败的处理不同——
    provider 只报一句可读文案，`web_fetch` 还要附结构化 `data`（status_code /
    url）并回填最终地址，各自的 `except` 就地做各自的转换。
    """
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return (
            response.read(max_bytes),
            response.headers.get("Content-Type", ""),
            response.status,
            response.geturl(),
        )


@dataclass(frozen=True)
class FetchedDocument:
    """一次网页抓取的结果：响应体 + 三项元数据。"""

    body: bytes
    content_type: str
    status: int
    # `response.geturl()` 是**重定向之后**的最终地址：要回填给模型，否则它引用的
    # URL 与真实内容对不上。
    final_url: str


def _request_document(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 10,
    max_bytes: int = 1_000_000,
) -> FetchedDocument:
    """抓一个 URL 并带回状态码与最终地址（`web_fetch` 用；与 provider 共用同一套
    网络异常转换，只是失败时附结构化 `data`，让模型不必从中文文案里抠数字）。"""
    request = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        body, content_type, status, final_url = _read_response(
            request, timeout, max_bytes
        )
    except urllib.error.HTTPError as exc:
        raise ToolError(
            f"网络请求失败：HTTP {exc.code}",
            data={"error_code": "http_error", "status_code": exc.code, "url": url},
        ) from exc
    except urllib.error.URLError as exc:
        raise ToolError(
            f"网络请求失败：{exc.reason}",
            data={"error_code": "url_error", "url": url},
        ) from exc
    return FetchedDocument(
        body=body,
        content_type=content_type,
        status=status,
        final_url=final_url,
    )




def _fetch_html(
    url: str,
    *,
    timeout: int = 10,
    accept: str = "text/html,*/*;q=0.8",
    accept_language: str | None = "zh-CN,zh;q=0.9",
    max_bytes: int = 1_000_000,
) -> str:
    """抓一个**网页**并解码成文本（免 Key 的页面抓取型 provider 共用）。

    把四件每次都一样的活收在一处：统一 UA、Accept / Accept-Language、
    `_request_bytes` 的失败语义、按 `Content-Type` 定字符集解码（中文站点常有
    GBK 页面）。此前每个免 Key 源各抄一份，改一次头信息要改四处。
    """
    headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": accept}
    if accept_language:
        headers["Accept-Language"] = accept_language
    raw_body, content_type = _request_bytes(
        url, headers=headers, timeout=timeout, max_bytes=max_bytes
    )
    return raw_body.decode(
        _charset_from_content_type(content_type), errors="replace"
    )


def _fetch_bytes(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 10,
    max_bytes: int = 1_000_000,
) -> bytes:
    """抓一个 URL 的**原始字节**（RSS 这类要自己按声明解字符集的响应）。

    与 `_fetch_html` 同源、只差最后一步不做字符集解码：RSS 头里带 `encoding=`
    声明，先 decode 成 str 再喂 ElementTree 会抛 "Unicode strings with encoding
    declaration are not supported"，所以字节必须原样交给解析器。

    两者都经 `_request_bytes`：providers 一律不直接拿 `_request_bytes`，改它的
    网络/报错语义只需在一处（测试的假响应也只 patch 那一处即可覆盖全部源）。
    """
    raw_body, _content_type = _request_bytes(
        url, headers=headers, timeout=timeout, max_bytes=max_bytes
    )
    return raw_body


def _require_query(query: str) -> str:
    """归一化查询并在为空时立刻报错。

    空查询**必须抛错**而不是返回空列表：路由层把"返回空列表"理解成"这个源可用
    但确实没搜到"，于是不会继续尝试后面的源；而把空查询交给带 Key 的 provider
    还会白发一次**付费**请求。
    """
    text = str(query or "").strip()
    if not text:
        raise ToolError("搜索关键词不能为空。")
    return text


def _get_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 10,
) -> dict:
    """GET 并解析 JSON（Brave 等用查询参数传参的 provider）。"""
    raw_body, content_type = _request_bytes(url, headers=headers, timeout=timeout)
    return _decode_json(raw_body, content_type)




def _post_json(
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 10,
) -> dict:
    """POST JSON 并解析响应（多数 provider 的形态）。

    `ensure_ascii=False` + UTF-8 编码：中文查询要以原字节发出（转义成 \\uXXXX 虽然
    合法，但部分服务端按字节长度计费/截断时会多算）。
    `setdefault` 而不是覆盖：允许调用方自定义 Content-Type（当前无此用法，
    但保留扩展点）。
    """
    request_headers = dict(headers or {})
    request_headers.setdefault("Content-Type", "application/json")
    raw_body, content_type = _request_bytes(
        url,
        headers=request_headers,
        method="POST",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=timeout,
    )
    return _decode_json(raw_body, content_type)




def _decode_json(raw_body: bytes, content_type: str) -> dict:
    """按响应字符集解码并解析 JSON，失败统一转 `ToolError`。

    顶层必须是对象：本模块的 provider 都按"对象取字段"的方式解析，
    遇到数组/标量响应时在这里明确报错，而不是让 `.get()` 在调用方崩掉。
    """
    text = raw_body.decode(_charset_from_content_type(content_type), errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        # 常见原因是 Key 无效时服务端返回了 HTML 错误页 —— 文案保留"无效 JSON"
        # 而不是猜原因，避免误导。
        raise ToolError("搜索服务返回了无效 JSON。") from exc
    if not isinstance(data, dict):
        raise ToolError("搜索服务返回了意外的数据结构。")
    return data




def _require_api_key(engine_name: str, api_key: str | None, env_name: str = "") -> None:
    """缺 API Key 时在**发请求前**报错，并把环境变量名写进文案。

    提前失败的价值：这是配置问题，不该浪费一次网络往返；更重要的是不能让路由层
    把它当成"这个源临时不可用"而降级 —— 降级会掩盖"忘了配 Key"这个真实原因。
    """
    if api_key:
        return
    hint = f"，请设置环境变量 {env_name}" if env_name else ""
    raise ToolError(f"{engine_name} 搜索需要 API Key{hint}。")




def _clamp_max_results(max_results: int) -> int:
    """把结果数钳到 1–10：各 provider 的上限与语义不同，这里统一。"""
    return max(1, min(int(max_results), 10))
