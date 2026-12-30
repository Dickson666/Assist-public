import json
import os
import threading
import unittest
from unittest.mock import patch

from agent_tools.base import ToolError
from agent_tools.web_tools import (
    _absolutize_url,
    _build_search_citations,
    _deduplicate_and_rank_results,
    _format_doubao_snippet,
    _is_global_search_query,
    _normalize_search_url,
    _rewrite_search_query,
    _RequestThrottle,
    _SearchResultCache,
    BaiduQianfanSearchEngine,
    BingRssSearchEngine,
    BingSearchEngine,
    BochaSearchEngine,
    BraveSearchEngine,
    DoubaoSearchEngine,
    ExaSearchEngine,
    RoutingSearchEngine,
    SearchEngine,
    SearchResult,
    SerperSearchEngine,
    So360SearchEngine,
    SogouSearchEngine,
    TavilySearchEngine,
    WebSearchTool,
)


class SearchRoutingTest(unittest.TestCase):
    def test_global_query_detection(self):
        self.assertTrue(_is_global_search_query("github actions 如何配置"))
        self.assertTrue(_is_global_search_query("Python unittest best practices"))
        self.assertTrue(_is_global_search_query("arxiv 论文搜索"))
        self.assertFalse(_is_global_search_query("今天上海天气"))
        self.assertFalse(_is_global_search_query("北京有哪些景点"))


class RoutingSearchEngineTest(unittest.TestCase):
    def test_domestic_route_uses_only_first_successful_engine(self):
        class FakeEngine(SearchEngine):
            name = "first"
            calls = 0

            def search(self, query, *, max_results=5, timeout=10):
                self.calls += 1
                return [SearchResult(title="first result", url="https://first.example")]

        class FallbackEngine(SearchEngine):
            name = "second"
            calls = 0

            def search(self, query, *, max_results=5, timeout=10):
                self.calls += 1
                return [SearchResult(title="second result", url="https://second.example")]

        first = FakeEngine()
        second = FallbackEngine()
        router = RoutingSearchEngine(
            domestic_engines=[first, second],
            global_engine=second,
        )

        results = router.search("今天天气", max_results=2)

        self.assertEqual(first.calls, 1)
        self.assertEqual(second.calls, 0)
        self.assertEqual(router.last_engine_name, "first")
        self.assertEqual(results[0].title, "first result")


class SearchResultPipelineTest(unittest.TestCase):
    def test_rewrite_query_strips_prefix_and_punctuation(self):
        self.assertEqual(_rewrite_search_query("请帮我搜索：今天天气。"), "今天天气")
        self.assertEqual(_rewrite_search_query("Python unittest"), "Python unittest")
        self.assertEqual(_rewrite_search_query("搜索引擎原理"), "搜索引擎原理")

    def test_normalize_url_removes_tracking_params(self):
        url = "https://example.com/a/b/?utm_source=x&from=feed&id=1#section"
        normalized = _normalize_search_url(url)
        self.assertNotIn("utm_source", normalized)
        self.assertNotIn("from=feed", normalized)
        self.assertIn("id=1", normalized)
        self.assertNotIn("#section", normalized)

    def test_deduplicate_and_rank_results(self):
        results = [
            SearchResult(
                title="Python 教程",
                url="https://example.com/a?utm_source=x",
                snippet="",
            ),
            SearchResult(
                title="Python 教程",
                url="https://example.com/a",
                snippet="better python guide",
            ),
            SearchResult(
                title="天气",
                url="https://example.com/weather",
                snippet="今天天气晴",
            ),
        ]
        ranked = _deduplicate_and_rank_results(results, "python", 10)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0].title, "Python 教程")
        self.assertEqual(ranked[0].snippet, "better python guide")

    def test_build_search_citations(self):
        citations = _build_search_citations(
            [SearchResult(title="A", url="https://a.example", snippet="s")]
        )
        self.assertEqual(citations[0]["number"], 1)
        self.assertEqual(citations[0]["id"], "[1]")

    def test_web_search_tool_output_has_structured_citations(self):
        class FakeEngine(SearchEngine):
            name = "fake"

            def search(self, query, *, max_results=5, timeout=10):
                return [
                    SearchResult(
                        title="Python docs",
                        url="https://docs.python.org",
                        snippet="guide",
                    ),
                    SearchResult(
                        title="Another",
                        url="https://example.com",
                        snippet="more",
                    ),
                ]

        tool = WebSearchTool(
            search_engine=FakeEngine(),
            query_rewriter=lambda query: query,
        )
        result = tool.invoke({"query": "python", "max_results": 2})

        self.assertTrue(result.success)
        self.assertEqual(result.data["rewritten_query"], "python")
        self.assertEqual(len(result.data["citations"]), 2)
        self.assertEqual(result.data["citations"][0]["id"], "[1]")
        self.assertEqual(result.data["results"][0]["citation_number"], 1)
        self.assertIn("[1] Python docs", result.content)


class DoubaoSnippetFormatterTest(unittest.TestCase):
    def test_formats_source_time_and_text_snippet(self):
        snippet = _format_doubao_snippet(
            {
                "HostInfo": {"Hostname": "example.com"},
                "DocumentInfo": {"PublishTime": "2026-08-19 10:00:00"},
                "Snippet": [
                    {"Type": "text", "Text": "正文片段"},
                    {"Type": "image", "Image": {"ImageUrl": "https://img.example/1.jpg"}},
                ],
            }
        )
        self.assertIn("来源：example.com", snippet)
        self.assertIn("时间：2026-08-19 10:00:00", snippet)
        self.assertIn("正文片段", snippet)
        self.assertNotIn("https://img.example/1.jpg", snippet)


class ApiKeyProviderTest(unittest.TestCase):
    KEYED_ENGINES = [
        BaiduQianfanSearchEngine,
        TavilySearchEngine,
        BraveSearchEngine,
        SerperSearchEngine,
        ExaSearchEngine,
        BochaSearchEngine,
        DoubaoSearchEngine,
    ]

    def test_keyed_engines_fail_fast_without_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            for engine_class in self.KEYED_ENGINES:
                with self.subTest(engine=engine_class.__name__):
                    with self.assertRaises(ToolError):
                        engine_class(api_key=None).search("example")

    def test_keyed_engines_reject_empty_query_before_paying(self):
        """空查询契约（2026-11）：带 Key 源也必须在发请求前挡掉。

        `SearchEngine` 基类 docstring 一直写着"空查询抛 ToolError"，但此前只有
        免 Key 源落实了 —— 7 个带 Key 源空串会照发一次**付费**请求（生产上被路由
        层兜住，但 `WebSearchTool(engine=...)` 的单引擎调试路径没有那层保护）。
        这里用"发请求的那一处没被调用"来钉住"在花钱之前就挡掉"。
        """
        for engine_class in self.KEYED_ENGINES:
            with self.subTest(engine=engine_class.__name__):
                engine = engine_class(api_key="fake-key")
                with patch(
                    "agent_tools.web_search.foundation._request_bytes"
                ) as request:
                    for query in ("", "   ", "\n\t"):
                        with self.assertRaises(ToolError):
                            engine.search(query)
                    request.assert_not_called()

    def test_keyed_engine_clamps_max_results_before_slicing(self):
        """钳制值与切片取同一个值（此前"传下去的已钳、切的还是原值"）。"""
        engine = TavilySearchEngine(api_key="fake")
        items = [
            {"url": f"https://x.example/{index}", "title": f"t{index}", "content": "c"}
            for index in range(30)
        ]
        with patch(
            "agent_tools.web_search.foundation._request_bytes",
            return_value=(json.dumps({"results": items}).encode("utf-8"), "application/json"),
        ):
            results = engine.search("今天天气", max_results=99)
        # 钳到 10：既问 API 要 10 条，也只映射 10 条。
        self.assertEqual(len(results), 10)


class _FakeClock:
    """可推进的假时钟（配合假 sleep，验证 TTL 与限速而不真等）。"""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _RecordingSleep:
    """记录每次"睡眠"的秒数，并把假时钟一起推进（模拟真实等待的时间流逝）。"""

    def __init__(self, clock: _FakeClock) -> None:
        self._clock = clock
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        self._clock.advance(seconds)


class _CountingEngine(SearchEngine):
    """按调用次数返回结果的假引擎（第一次可指定抛错）。"""

    def __init__(self, name="counting", *, results_per_call=None, fail_first=False) -> None:
        self.name = name
        self.calls = 0
        self._results_per_call = results_per_call
        self._fail_first = fail_first

    def search(self, query, *, max_results=5, timeout=10):
        self.calls += 1
        if self._fail_first and self.calls == 1:
            raise ToolError("暂时不可用")
        if self._results_per_call is None:
            return [SearchResult(title=f"结果{self.calls}", url="https://x.example/a")]
        return [
            SearchResult(title=f"结果{index}", url=f"https://x.example/{index}")
            for index in range(self._results_per_call)
        ]


class SearchCacheTest(unittest.TestCase):
    """成功结果的 TTL 缓存：少打对方服务器，且不改写对外语义。"""

    def _router(self, engine, clock, **kwargs):
        return RoutingSearchEngine(
            domestic_engines=[engine],
            global_engine=engine,
            keyless_engines=[],
            clock=clock,
            sleep=lambda seconds: clock.advance(seconds),
            **kwargs,
        )

    def test_identical_query_is_served_from_cache(self):
        clock = _FakeClock()
        engine = _CountingEngine(name="cached_source")
        router = self._router(engine, clock)

        first = router.search("北京天气", max_results=3)
        second = router.search("北京天气", max_results=3)

        self.assertEqual(engine.calls, 1)
        self.assertEqual([item.title for item in second], [item.title for item in first])
        # 命中缓存也要如实回报来源（trace 不能因为缓存而说谎）。
        self.assertEqual(router.last_engine_name, "cached_source")

    def test_cache_entry_expires_after_ttl(self):
        clock = _FakeClock()
        engine = _CountingEngine(name="cached_source")
        router = self._router(engine, clock, cache_ttl_seconds=60)

        router.search("北京天气", max_results=3)
        clock.advance(59)
        router.search("北京天气", max_results=3)
        self.assertEqual(engine.calls, 1)

        clock.advance(2)
        router.search("北京天气", max_results=3)
        self.assertEqual(engine.calls, 2)

    def test_result_count_is_part_of_the_key(self):
        clock = _FakeClock()
        engine = _CountingEngine(name="cached_source")
        router = self._router(engine, clock)

        router.search("北京天气", max_results=3)
        router.search("北京天气", max_results=5)
        self.assertEqual(engine.calls, 2)

    def test_failures_are_not_cached(self):
        clock = _FakeClock()
        engine = _CountingEngine(name="flaky_source", fail_first=True)
        router = self._router(engine, clock)

        # 首次全链路失败：必须抛错，且**不能**把失败写进缓存——否则一次抖动会在
        # TTL 内持续表现为"这个源坏了"。
        with self.assertRaises(ToolError):
            router.search("北京天气", max_results=3)
        results = router.search("北京天气", max_results=3)

        self.assertEqual(engine.calls, 2)
        self.assertEqual(results[0].url, "https://x.example/a")

    def test_empty_result_is_cached_but_not_reported_as_error(self):
        clock = _FakeClock()
        engine = _CountingEngine(name="empty_source", results_per_call=0)
        router = self._router(engine, clock)

        self.assertEqual(router.search("不存在的词", max_results=3), [])
        self.assertEqual(router.search("不存在的词", max_results=3), [])
        self.assertEqual(engine.calls, 1)

    def test_cache_can_be_disabled(self):
        clock = _FakeClock()
        engine = _CountingEngine(name="cached_source")
        router = self._router(engine, clock, cache_ttl_seconds=0)

        router.search("北京天气", max_results=3)
        router.search("北京天气", max_results=3)
        self.assertEqual(engine.calls, 2)

    def test_cache_evicts_least_recently_used_entry(self):
        clock = _FakeClock()
        cache = _SearchResultCache(ttl_seconds=300, max_entries=2, clock=clock)
        one = [SearchResult(title="1", url="https://x.example/1")]
        two = [SearchResult(title="2", url="https://x.example/2")]
        three = [SearchResult(title="3", url="https://x.example/3")]

        cache.put(("a", 5), "src", one)
        cache.put(("b", 5), "src", two)
        self.assertIsNotNone(cache.get(("a", 5)))  # 让 a 变成"最近用过"
        cache.put(("c", 5), "src", three)

        self.assertIsNotNone(cache.get(("a", 5)))
        self.assertIsNotNone(cache.get(("c", 5)))
        self.assertIsNone(cache.get(("b", 5)))  # 最久未用的 b 被淘汰

    def test_cached_results_are_returned_as_a_copy(self):
        clock = _FakeClock()
        cache = _SearchResultCache(ttl_seconds=300, max_entries=4, clock=clock)
        cache.put(("a", 5), "src", [SearchResult(title="1", url="https://x.example/1")])

        _, first = cache.get(("a", 5))
        first.clear()
        _, second = cache.get(("a", 5))
        self.assertEqual(len(second), 1)


class RequestThrottleTest(unittest.TestCase):
    """按源最小间隔：礼貌抓取，且不在缓存命中时白等。"""

    def test_same_engine_is_spaced_by_min_interval(self):
        clock = _FakeClock()
        sleeper = _RecordingSleep(clock)
        throttle = _RequestThrottle(1.0, {}, clock, sleeper)

        self.assertEqual(throttle.wait("bing_rss"), 0.0)
        self.assertAlmostEqual(throttle.wait("bing_rss"), 1.0)
        self.assertEqual(sleeper.calls, [1.0])

    def test_no_wait_when_interval_already_elapsed(self):
        clock = _FakeClock()
        sleeper = _RecordingSleep(clock)
        throttle = _RequestThrottle(1.0, {}, clock, sleeper)

        throttle.wait("bing_rss")
        clock.advance(5)
        self.assertEqual(throttle.wait("bing_rss"), 0.0)
        self.assertEqual(sleeper.calls, [])

    def test_different_engines_do_not_share_the_budget(self):
        clock = _FakeClock()
        sleeper = _RecordingSleep(clock)
        throttle = _RequestThrottle(1.0, {}, clock, sleeper)

        throttle.wait("bing_rss")
        self.assertEqual(throttle.wait("sogou"), 0.0)

    def test_per_engine_override_applies(self):
        clock = _FakeClock()
        sleeper = _RecordingSleep(clock)
        throttle = _RequestThrottle(1.0, {"sogou": 2.0}, clock, sleeper)

        throttle.wait("sogou")
        self.assertAlmostEqual(throttle.wait("sogou"), 2.0)
        self.assertEqual(throttle.interval_for("bing_rss"), 1.0)

    def test_zero_interval_disables_throttling(self):
        clock = _FakeClock()
        sleeper = _RecordingSleep(clock)
        throttle = _RequestThrottle(0.0, {}, clock, sleeper)

        throttle.wait("bing_rss")
        throttle.wait("bing_rss")
        self.assertEqual(sleeper.calls, [])

    def test_cache_hit_does_not_wait(self):
        clock = _FakeClock()
        sleeper = _RecordingSleep(clock)
        engine = _CountingEngine(name="cached_source")
        router = RoutingSearchEngine(
            domestic_engines=[engine],
            global_engine=engine,
            keyless_engines=[],
            clock=clock,
            sleep=sleeper,
        )

        router.search("北京天气", max_results=3)
        waits_after_first = len(sleeper.calls)
        router.search("北京天气", max_results=3)  # 命中缓存：不打网络、不等待
        self.assertEqual(len(sleeper.calls), waits_after_first)
        self.assertEqual(engine.calls, 1)

    def test_every_attempted_engine_goes_through_the_throttle(self):
        clock = _FakeClock()
        sleeper = _RecordingSleep(clock)
        failing = _CountingEngine(name="keyed", fail_first=True)
        fallback = _CountingEngine(name="bing_rss")
        router = RoutingSearchEngine(
            domestic_engines=[failing],
            global_engine=failing,
            keyless_engines=[fallback],
            clock=clock,
            sleep=sleeper,
            cache_ttl_seconds=0,
        )

        # 限速必须覆盖链路上的**每一次真实请求**（含失败的源与兜底源），
        # 否则"某一家被反复重试"仍然是打对方服务器。
        waited: list[str] = []
        original_wait = router._throttle.wait
        router._throttle.wait = lambda name: (waited.append(name), original_wait(name))[1]

        router.search("北京天气", max_results=3)
        self.assertEqual(waited, ["keyed", "bing_rss"])


class AbsolutizeUrlTest(unittest.TestCase):
    """免 Key 源的结果链接补全规则。"""

    def test_completes_relative_and_protocol_relative(self):
        self.assertEqual(
            _absolutize_url("https://www.so.com", "/link?m=abc"),
            "https://www.so.com/link?m=abc",
        )
        self.assertEqual(_absolutize_url("https://a.example", "//x.example/y"), "https://x.example/y")
        self.assertEqual(_absolutize_url("https://a.example", "http://b.example/c"), "http://b.example/c")

    def test_rejects_non_navigable_links(self):
        self.assertIsNone(_absolutize_url("https://a.example", "javascript:alert(1)"))
        self.assertIsNone(_absolutize_url("https://a.example", "#fragment"))
        self.assertIsNone(_absolutize_url("https://a.example", ""))


BING_RSS_FIXTURE = (
    '<?xml version="1.0" encoding="utf-8" ?>'
    '<rss version="2.0"><channel><title>必应：北京天气</title>'
    "<item><title>北京天气预报</title>"
    "<link>https://www.weather.com.cn/a.shtml</link>"
    "<description>摘要一</description></item>"
    "<item><title>北京-天气预报</title>"
    "<link>http://www.nmc.cn/b.html</link>"
    "<description>摘要二</description></item>"
    "<item><title>没有链接的条目</title><description>应被丢弃</description></item>"
    "</channel></rss>"
).encode("utf-8")

BING_HTML_FIXTURE = """
<html><body><ol id="b_results">
  <li class="b_algo"><h2><a href="https://www.weather.com.cn/a.shtml">
      <strong>北京天气</strong>预报</a></h2>
    <div class="b_caption"><p>19 小时之前 · 摘要一</p></div></li>
  <li class="b_algo"><h2><a href="http://www.nmc.cn/b.html">北京-天气预报</a></h2>
    <div class="b_caption"><p>摘要二</p></div></li>
  <li class="b_algo"><div class="b_tpcn">
      <a class="tilk" href="https://tianqi.moji.com/c">墨迹天气</a></div></li>
  <li class="b_ad"><h2><a href="https://ads.example/x">广告位</a></h2></li>
</ol></body></html>
"""

SOGOU_HTML_FIXTURE = """
<html><body><div class="results">
  <div class="rb"><h3 class="pt"><a href="/link?url=TOKEN1">北京天气预报一周</a></h3>
    <div class="ft">摘要一</div></div>
  <div class="vrwrap"><h3 class="vr-title">
      <a href="https://weatherol.cn/a.html"><em>北京天气</em>预报</a></h3>
    <div class="str_info">摘要二</div></div>
</div></body></html>
"""

SO360_HTML_FIXTURE = """
<html><body><ul class="result">
  <li class="res-list"><h3 class="res-title">
      <a href="https://www.so.com/link?m=TOKEN1"
         data-mdurl="http://www.nmc.cn/b.html">北京-<em>天气</em>预报</a></h3>
    <p class="res-desc">摘要一</p></li>
  <li class="res-list"><h3 class="res-title">
      <a href="/link?m=TOKEN2">无 mdurl 的结果</a></h3>
    <p class="res-desc">摘要二</p></li>
  <li class="res-list"><style>#mohe-weather{color:red}</style></li>
</ul></body></html>
"""


class KeylessSearchEngineTest(unittest.TestCase):
    """4 个免 Key 源的结果解析（离线夹具，不联网）。

    夹具按 2026-09 实测的真实页面结构精简而来；其中**行内高亮标签**的用例是
    回归保护：`<a>北京<strong>天气</strong>预报</a>` 曾被拼成"北京预报 天气"。
    """

    def _search(self, engine, body: bytes, content_type: str = "text/html; charset=utf-8"):
        # patch 的是**唯一**的发请求处：providers 一律经 foundation 的
        # `_fetch_html` / `_fetch_bytes` / `_get_json`，它们都调这一个
        # `_request_bytes`（所以一处 patch 覆盖全部源）。
        with patch(
            "agent_tools.web_search.foundation._request_bytes",
            return_value=(body, content_type),
        ):
            return engine.search("北京天气", max_results=5)

    def test_bing_rss_parses_items_and_drops_linkless(self):
        results = self._search(
            BingRssSearchEngine(),
            BING_RSS_FIXTURE,
            "text/xml; charset=utf-8",
        )
        self.assertEqual([item.title for item in results], ["北京天气预报", "北京-天气预报"])
        self.assertEqual(results[0].url, "https://www.weather.com.cn/a.shtml")
        self.assertEqual(results[1].snippet, "摘要二")

    def test_bing_rss_rejects_non_rss_body(self):
        # 两种真实形态：截断/非法 XML（解析失败）与"格式合法的 HTML 验证页"
        # （能解析但根节点不是 rss）——后者若被当成空结果，就会被误报成"没搜到"。
        for body in (b"<html>blocked", b"<html><body>blocked</body></html>"):
            with self.subTest(body=body[:20]):
                with self.assertRaises(ToolError):
                    self._search(BingRssSearchEngine(), body)

    def test_bing_html_keeps_inline_title_order_and_skips_ads(self):
        results = self._search(BingSearchEngine(), BING_HTML_FIXTURE.encode("utf-8"))
        self.assertEqual(
            [item.title for item in results],
            ["北京天气预报", "北京-天气预报", "墨迹天气"],
        )
        self.assertEqual(results[0].url, "https://www.weather.com.cn/a.shtml")
        self.assertEqual(results[0].snippet, "19 小时之前 · 摘要一")
        # `li.b_ad`（广告位）不是结果容器，必须被跳过。
        self.assertNotIn("广告位", [item.title for item in results])

    def test_sogou_absolutizes_redirect_link(self):
        results = self._search(SogouSearchEngine(), SOGOU_HTML_FIXTURE.encode("utf-8"))
        self.assertEqual(
            [item.title for item in results],
            ["北京天气预报一周", "北京天气预报"],
        )
        self.assertEqual(results[0].url, "https://www.sogou.com/link?url=TOKEN1")
        self.assertEqual(results[1].url, "https://weatherol.cn/a.html")
        self.assertEqual(results[0].snippet, "摘要一")

    def test_so360_prefers_data_mdurl(self):
        results = self._search(So360SearchEngine(), SO360_HTML_FIXTURE.encode("utf-8"))
        self.assertEqual(
            [item.title for item in results],
            ["北京-天气预报", "无 mdurl 的结果"],
        )
        self.assertEqual(results[0].url, "http://www.nmc.cn/b.html")
        self.assertEqual(results[1].url, "https://www.so.com/link?m=TOKEN2")
        self.assertEqual(results[0].snippet, "摘要一")

    def test_all_keyless_engines_reject_empty_query(self):
        for engine in (
            BingRssSearchEngine(),
            BingSearchEngine(),
            SogouSearchEngine(),
            So360SearchEngine(),
        ):
            with self.subTest(engine=engine.name):
                with self.assertRaises(ToolError):
                    engine.search("   ")


class KeylessFallbackRoutingTest(unittest.TestCase):
    """免 Key 兜底链：没有 Key 的部署也必须能搜到东西。"""

    class _FailingEngine(SearchEngine):
        name = "keyed"

        def search(self, query, *, max_results=5, timeout=10):
            raise ToolError("keyed 搜索需要 API Key")

    class _KeylessEngine(SearchEngine):
        name = "keyless"

        def search(self, query, *, max_results=5, timeout=10):
            return [SearchResult(title="兜底结果", url="https://keyless.example/a")]

    def test_keyless_engine_used_after_keyed_source_fails(self):
        router = RoutingSearchEngine(
            domestic_engines=[self._FailingEngine()],
            global_engine=self._FailingEngine(),
            keyless_engines=[self._KeylessEngine()],
        )
        results = router.search("今天天气", max_results=3)
        self.assertEqual(router.last_engine_name, "keyless")
        self.assertEqual(results[0].title, "兜底结果")

    def test_engines_without_keys_are_dropped_from_default_chain(self):
        with patch.dict(os.environ, {}, clear=True):
            router = RoutingSearchEngine()
        self.assertEqual(router.domestic_engines, [])
        self.assertIsNone(router.global_engine)
        # `bing_rss` 默认不在链上（条款受限）——顺序与组成见
        # tests/test_search_config.py 的链构成断言。
        self.assertEqual(
            [engine.name for engine in router.keyless_engines],
            ["bing", "sogou", "so360"],
        )

    def test_engines_with_keys_are_kept(self):
        with patch.dict(
            os.environ,
            {"BAIDU_QIANFAN_API_KEY": "fake", "TAVILY_API_KEY": "fake"},
            clear=True,
        ):
            router = RoutingSearchEngine()
        self.assertEqual(
            [engine.name for engine in router.domestic_engines], ["baidu_qianfan"]
        )
        self.assertIsNotNone(router.global_engine)
        self.assertEqual(router.global_engine.name, "tavily")

    def test_all_sources_failing_reports_engine_name(self):
        with patch.dict(os.environ, {}, clear=True):
            router = RoutingSearchEngine(
                domestic_engines=[],
                keyless_engines=[self._FailingEngine()],
            )
            with self.assertRaises(ToolError) as ctx:
                router.search("今天天气")
        self.assertIn("所有搜索源均不可用", str(ctx.exception))
        self.assertIn("keyed", str(ctx.exception))

    def test_no_source_at_all_fails_with_actionable_message(self):
        with patch.dict(os.environ, {}, clear=True):
            router = RoutingSearchEngine(domestic_engines=[], keyless_engines=[])
            with self.assertRaises(ToolError) as ctx:
                router.search("今天天气")
        self.assertIn("没有可用的搜索源", str(ctx.exception))


class PerCallOutcomeStateTest(unittest.TestCase):
    """"本次调用用了哪个源 / 是否降级"是按次结果，不是实例上的常驻状态。

    回归对象（2026-11 修正）：这两个属性曾是普通实例属性，且 `last_degraded`
    在 `search()` 内首次赋值；后果有三：① 读方只能 `getattr` 探测；② 缓存命中
    路径不回填 `last_degraded`，把上一次调用的值残留下来（把零成本的缓存命中
    报成"降级到了免 Key 链"）；③ 路由实例是进程内共享的（webapp 多会话跑在线程
    里），并发调用会互相覆盖。
    """

    class _ToggleEngine(SearchEngine):
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail
            self.calls = 0

        def search(self, query, *, max_results=5, timeout=10):
            self.calls += 1
            if self.fail:
                raise ToolError(f"{self.name} 暂时不可用")
            return [SearchResult(title=f"{self.name} 结果", url=f"https://x.example/a")]

    def _router(self, keyed, keyless):
        return RoutingSearchEngine(
            domestic_engines=[keyed],
            global_engine=None,
            keyless_engines=[keyless],
            # 关掉限速与缓存：本类只看"按次结果状态"，缓存命中另有用例（否则
            # 第二次同名查询会直接命中缓存，走不到"主源失败"的分支）。
            cache_ttl_seconds=0.0,
            min_interval_seconds=0.0,
            sleep=lambda seconds: None,
        )

    def test_attributes_have_initial_values_without_any_call(self):
        """未调用过时也要可读：源名回落成路由自身名，降级标记为 False。"""
        router = RoutingSearchEngine(
            domestic_engines=[],
            global_engine=None,
            keyless_engines=[],
            min_interval_seconds=0.0,
            sleep=lambda seconds: None,
        )
        self.assertEqual(router.last_engine_name, router.name)
        self.assertIs(router.last_degraded, False)

    def test_degraded_flag_follows_the_engine_that_answered(self):
        keyed = self._ToggleEngine("keyed")
        router = self._router(keyed, self._ToggleEngine("keyless"))

        router.search("今天天气")
        self.assertEqual(router.last_engine_name, "keyed")
        self.assertIs(router.last_degraded, False)

        # 主源挂掉 → 落到免 Key 兜底链 → 该次必须标成降级。
        keyed.fail = True
        router.search("今天天气")
        self.assertEqual(router.last_engine_name, "keyless")
        self.assertIs(router.last_degraded, True)

    def test_cache_hit_reports_degraded_of_the_cached_source_only(self):
        """缓存命中不回填降级标记 → 会把上一次的 True 残留给下一次（本次修正点）。"""
        keyed = self._ToggleEngine("keyed")
        router = RoutingSearchEngine(
            domestic_engines=[keyed],
            global_engine=None,
            keyless_engines=[self._ToggleEngine("keyless")],
            min_interval_seconds=0.0,
            sleep=lambda seconds: None,
            cache_ttl_seconds=300.0,
        )
        # q1 由主源回答 → 入缓存（源名 = keyed，不算降级）。
        router.search("北京天气", max_results=3)
        self.assertIs(router.last_degraded, False)

        # q2 主源失败 → 走免 Key 兜底链 → 本次降级标记变 True。
        keyed.fail = True
        router.search("上海天气", max_results=3)
        self.assertIs(router.last_degraded, True)

        # 再查 q1：命中缓存，实际来源是 keyed，不能被上一轮的 True 污染。
        router.search("北京天气", max_results=3)
        self.assertEqual(router.last_engine_name, "keyed")
        self.assertIs(router.last_degraded, False)

    def test_call_state_is_isolated_per_thread(self):
        """线程局部：A 线程的调用结果不能被 B 线程读到（路由实例是进程内共享的）。"""
        keyed = self._ToggleEngine("keyed", fail=True)
        router = self._router(keyed, self._ToggleEngine("keyless"))

        seen: dict[str, object] = {}

        def worker() -> None:
            # 在另一个线程里先读一次：还没发起任何调用，必须是初始值。
            seen["engine_name"] = router.last_engine_name
            seen["degraded"] = router.last_degraded

        router.search("今天天气")  # 本线程：降级到 keyless
        self.assertIs(router.last_degraded, True)

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()

        self.assertEqual(seen["engine_name"], router.name)
        self.assertIs(seen["degraded"], False)
        # 本线程的值也没被别的线程改成默认。
        self.assertEqual(router.last_engine_name, "keyless")


if __name__ == "__main__":
    unittest.main()
