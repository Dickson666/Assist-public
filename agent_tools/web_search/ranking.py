"""搜索结果的后处理：URL 归一化、去重、按相关度重排与引用编号。

为什么必须有这一层：不同源常返回同一链接的多个变体（带跟踪参数、http/https、
末尾斜杠），不先归一化就会在结果里出现多条重复；而引用编号（`[1] [2] ...`）
必须**在去重排序之后**生成 —— 编号顺序 = 展示顺序，模型引用 `[2]` 时才指向它
真正看到的第 2 条。

本模块只做纯变换、不发请求、不读配置（`_deduplicate_and_rank_results` 的输入就是
各 provider 的原始结果），因此可以独立单测。

拆自 `agent_tools/web_tools.py`（2026-11，纯搬移、行为不变）。
"""

from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request

from agent_tools.web_search.foundation import SearchResult




# 需要从"去重键"里剔除的跟踪参数：不同源（或同源的不同位置）会给同一目标链接
# 挂上不同的跟踪串，不去掉的话同一条结果会被当成多条，引用编号也跟着膨胀。
# `ref` / `source` / `from` 也列入其中 —— 它们在少数站点上有语义，但它们导致的
# 重复问题更常见，且引用场景里丢掉这些参数不影响访问。
_SEARCH_URL_TRACKING_PARAMS = {
    "fbclid",
    "gclid",
    "from",
    "ref",
    "session_id",
    "source",
    "spm",
    "utm_campaign",
    "utm_content",
    "utm_medium",
    "utm_source",
    "utm_term",
    "wfr",
    "_ga",
}




def _normalize_search_url(url: str) -> str:
    """把 URL 归一化成"去重键"（同一目标的不同写法应得到同一个键）。

    归一化动作：补协议相对链接 → 去除跟踪参数 → host 小写 → 路径去掉末尾斜杠
    → 丢掉 fragment（`#anchor` 不影响内容）与 params（`;jsessionid=` 之类）。
    非 http/https 的 url 原样返回（无法理解的东西不做归一化，避免误合并）。
    """
    url = url.strip()
    if not url:
        return url
    if url.startswith("//"):
        url = "https:" + url

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return url

    # keep_blank_values=True：保留 `?a=` 这种空值参数（去掉它可能改变目标行为）。
    query_pairs = [
        (key, value)
        for key, value in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in _SEARCH_URL_TRACKING_PARAMS
    ]
    # 根路径的 `rstrip("/")` 会得到空串，补回 "/" 保证 URL 合法。
    path = parsed.path.rstrip("/") or "/"
    return urllib.parse.urlunparse(
        (
            parsed.scheme,
            parsed.netloc.lower(),
            path,
            "",
            urllib.parse.urlencode(query_pairs),
            "",
        )
    )




def _search_result_score(result: SearchResult, query: str) -> float:
    """结果与查询的字面相关度打分（用于重排，不追求语义准确）。

    计分项与其动机：
    - 查询的英文/数字 token 出现在标题（+1）或摘要（+0.5）—— 标题权重更高；
    - `min(len(tokens), 5) * 0.1`：命中多个词的查询整体加分（封顶 5 个，
      避免长查询只靠"词多"取胜）；
    - 无 ASCII token（纯中文查询）时退化为整串子串匹配（标题 +2 / 摘要 +1）：
      中文没有空格分词，整串匹配是当前唯一可用的廉价信号；
    - https 结果 +0.2（微弱的可信度倾向）；
    - 摘要长度 / 1000（封顶 500 字符）：摘要长的通常更有信息量，
      但权重刻意很小（<0.5），不能盖过词命中。
    """
    query_lower = query.lower()
    title_lower = result.title.lower()
    snippet_lower = result.snippet.lower()
    score = 0.0

    tokens = re.findall(r"[a-z0-9]+", query_lower)
    if tokens:
        for token in tokens:
            if token in title_lower:
                score += 1.0
            if token in snippet_lower:
                score += 0.5
        score += min(len(tokens), 5) * 0.1
    else:
        if query_lower and query_lower in title_lower:
            score += 2.0
        if query_lower and query_lower in snippet_lower:
            score += 1.0

    if result.url.startswith("https://"):
        score += 0.2
    score += min(len(result.snippet), 500) / 1000.0
    return score




def _deduplicate_and_rank_results(
    results: list[SearchResult],
    query: str,
    max_results: int,
) -> list[SearchResult]:
    """按归一化 URL 去重，再按相关度排序，取前 `max_results` 条。

    去重时保留"信息更全"的那条（而不是先到先得）：
    优先保留摘要更长的；摘要长度相同时，若已存条目的标题为空而新条目有标题，
    则换成新条目。这样同一链接若在两个源里各返回一次（一次带摘要一次不带），
    最终留下的是带摘要的那条。

    排序用 `reverse=True` 对分数降序；Python 的 sort 是稳定的，因此同分结果会
    保持去重时插入的顺序（即 provider 给出的原始顺序），不引入额外随机性。
    """
    deduped: dict[str, SearchResult] = {}
    for result in results:
        key = _normalize_search_url(result.url)
        # 归一化后为空的 url（非 http/https 或纯空白）不参与去重与排序：
        # 它们不能被引用，价值为负。
        if not key:
            continue
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = result
            continue
        if len(result.snippet) > len(existing.snippet):
            deduped[key] = result
        elif not existing.title and result.title:
            deduped[key] = result

    # 同站"语言镜像"折叠（2026-11 探针发现）：同一域名下仅语言段不同的 URL
    # （/en/platform vs /platform）会占掉结果名额，信息增益极低。规则刻意保守：
    # 只有去掉语言段后完全同路径才算重复，避免误伤同域名的不同页面。
    folded: dict[str, SearchResult] = {}
    for result in deduped.values():
        folded_key = re.sub(
            r"/(en|zh|ja|ko|fr|de|es|pt|ru)(/|$)",
            "/",
            result.url,
            count=1,
            flags=re.IGNORECASE,
        )
        folded.setdefault(folded_key, result)

    ranked = [
        (_search_result_score(result, query), result)
        for result in folded.values()
    ]
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [result for _, result in ranked[:max_results]]




def _build_search_citations(results: list[SearchResult]) -> list[dict]:
    """给最终结果编引用号（1 起），返回带编号的引用列表。

    编号顺序即展示顺序，`id` 字段给的是文本形态的 `[n]`，方便上层直接拼进
    Markdown/纯文本（模型引用时也照这个格式写）。
    """
    citations: list[dict] = []
    for index, result in enumerate(results, start=1):
        citations.append(
            {
                "number": index,
                "id": f"[{index}]",
                "title": result.title,
                "url": result.url,
                "snippet": result.snippet,
            }
        )
    return citations
