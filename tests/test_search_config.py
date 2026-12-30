"""合规整改的守卫：搜索链默认不含条款受限源 + 搜索参数可配置。

公开整理前的自查指出三件事：

1. 免 Key 兜底链的**默认为** `bing_rss → bing → sogou → so360`，而 `bing_rss`
   （必应 RSS）的版权声明限定"个人非商业用途"——公开默认不该依赖条款受限的数据源；
2. 搜索参数（provider 顺序 / 免 Key 链开关 / 缓存 TTL / 限速）**只能经构造参数改**，
   `config.json` 关不掉，公开用户只能改代码；
3. 没有任何搜索 Key 时**静默**走免 Key 链，调用方看不出结果的来源代价。

本文件把三件事固化成语义断言（验收口径：默认链不含 `bing_rss`、`search:` 段能覆盖
默认链、无凭据时显式提示）：

- `DefaultChainTest`：默认链**不含** `bing_rss`；显式开关（`include_bing_rss` /
  配置名单）能让它回来，且仍排第一位；
- `SearchConfigParsingTest`：`search` 段缺省 / 部分写 / 写错各自的解析结果；
- `SearchConfigWiringTest`：`create_search_engine()` 真正按配置装配（顺序、免 Key 链
  开关、缓存 TTL、限速倍率、超时透传）；
- `NoCredentialNoticeTest`：无凭据时返回里有显式提示、结构化字段 `keyless_only`；
  一个源都没有时是可读错误（提到该配什么 + README 章节）；
- `ExampleTemplateTest`：公开模板的 `search` 段本身不含 `bing_rss`（否则"默认链不含
  它"只是代码里的一句话，模板又会把它带回来）。

全部用例不联网（不真的发搜索请求）。
"""

from __future__ import annotations

import json
import os
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from agent_tools.base import ToolError
from agent_tools.registry import ToolRegistry
from agent_tools.web_tools import (
    BingRssSearchEngine,
    BingSearchEngine,
    DEFAULT_KEYED_PROVIDERS,
    DEFAULT_KEYLESS_PROVIDERS,
    RoutingSearchEngine,
    SearchEngine,
    SearchResult,
    SogouSearchEngine,
    So360SearchEngine,
    WebSearchTool,
    create_keyed_engines,
    create_keyless_engines,
    create_search_engine,
    register_web_tools,
)
from config import EXAMPLE_CONFIG_FILENAME, SearchConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = REPO_ROOT / EXAMPLE_CONFIG_FILENAME

# 所有搜索 provider 的 key 环境变量：清环境时一起清掉，避免用例依赖本机 .env。
_SEARCH_KEY_ENVS = (
    "BAIDU_QIANFAN_API_KEY",
    "DOUBAO_SEARCH_API_KEY",
    "BOCHA_API_KEY",
    "TAVILY_API_KEY",
    "BRAVE_SEARCH_API_KEY",
    "SERPER_API_KEY",
    "EXA_API_KEY",
)


def _no_search_keys() -> dict[str, str]:
    """只保留非搜索 key 的环境拷贝。"""
    return {k: v for k, v in os.environ.items() if k not in _SEARCH_KEY_ENVS}


def _names(engines: list[SearchEngine]) -> list[str]:
    return [engine.name for engine in engines]


class _StubEngine(SearchEngine):
    """假引擎：搜一次直接返回固定结果，用来断言"本次结果来自哪条链"。"""

    def __init__(self, name: str = "stub", results: list[SearchResult] | None = None):
        self.name = name
        self._results = results

    def search(self, query, *, max_results=5, timeout=10):
        if self._results is not None:
            return list(self._results)
        return [SearchResult(title="结果", url="https://example.com/a", snippet="s")]


class DefaultChainTest(unittest.TestCase):
    """验收点 1：默认构造出来的搜索链**不含** `bing_rss`。"""

    def test_default_keyless_chain_excludes_bing_rss(self):
        engine = create_search_engine()
        self.assertNotIn("bing_rss", _names(engine.keyless_engines))
        self.assertEqual(_names(engine.keyless_engines), list(DEFAULT_KEYLESS_PROVIDERS))
        self.assertEqual(_names(engine.keyless_engines), ["bing", "sogou", "so360"])

    def test_plain_router_default_also_excludes_bing_rss(self):
        """不经工厂、直接构造路由版，同样不含 `bing_rss`（两处默认必须一致）。"""
        with patch.dict(os.environ, {}, clear=True):
            router = RoutingSearchEngine()
        self.assertNotIn("bing_rss", _names(router.keyless_engines))

    def test_bing_rss_comes_back_when_explicitly_requested(self):
        engine = create_search_engine(include_bing_rss=True)
        names = _names(engine.keyless_engines)
        # 显式启用时仍排第一位：当初的实测结论是它最省（几 KB XML、结构最稳）。
        self.assertEqual(names[0], "bing_rss")
        self.assertEqual(names, ["bing_rss", "bing", "sogou", "so360"])

    def test_explicit_class_still_exists_and_is_not_in_default_chain(self):
        """类本身保留（条款注记也在），只是默认链不挂它。"""
        self.assertEqual(BingRssSearchEngine().name, "bing_rss")
        self.assertIn("个人非商业用途", BingRssSearchEngine.__doc__ or "")

    def test_default_keyed_order_is_domestic_first(self):
        with patch.dict(
            os.environ,
            {"BAIDU_QIANFAN_API_KEY": "x", "DOUBAO_SEARCH_API_KEY": "x",
             "TAVILY_API_KEY": "x"},
            clear=True,
        ):
            engine = create_search_engine()
        self.assertEqual(_names(engine.domestic_engines), ["baidu_qianfan", "doubao"])
        self.assertIsNotNone(engine.global_engine)
        self.assertEqual(engine.global_engine.name, "tavily")
        self.assertEqual(
            DEFAULT_KEYED_PROVIDERS, ("baidu_qianfan", "doubao", "tavily")
        )


class SearchConfigParsingTest(unittest.TestCase):
    """`search` 段的解析：缺省 = 内置默认；写错 provider 名在构造期报错。"""

    def _load(self, payload: dict) -> SearchConfig:
        """把一份配置写进仓库内的忽略目录再读回来。

        刻意**不用 `tempfile`**：受限沙箱里系统临时目录不可写（写进去就
        `PermissionError`），仓库内的 `tmpdir/` 已在 `.gitignore` 中。
        """
        temp_dir = REPO_ROOT / "tmpdir"
        temp_dir.mkdir(exist_ok=True)
        path = temp_dir / f"search_config_{uuid.uuid4().hex}.json"
        path.write_text(
            json.dumps({"llm_provider": "deepseek", "llm_model": "m", **payload}),
            encoding="utf-8",
        )
        try:
            return load_config(str(path)).search
        finally:
            path.unlink(missing_ok=True)

    def test_missing_section_means_builtin_defaults(self):
        config = self._load({})
        self.assertIsNone(config.providers)
        self.assertIsNone(config.keyless_providers)
        self.assertTrue(config.keyless_enabled)
        self.assertEqual(config.timeout_seconds, 10)
        self.assertEqual(config.cache_ttl_seconds, 300.0)
        self.assertEqual(config.throttle_seconds, 1.0)

    def test_empty_list_is_not_the_same_as_missing(self):
        """`[]` = "一个都不要"，`null`/不写 = "用内置默认"——两者不能混。"""
        config = self._load({"search": {"providers": []}})
        self.assertEqual(config.providers, [])
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            engine = create_search_engine(config)
        self.assertEqual(engine.domestic_engines, [])
        self.assertIsNone(engine.global_engine)  # 没被悄悄补回 Tavily

    def test_provider_names_are_normalized(self):
        config = self._load({"search": {"providers": ["  Tavily ", "BAIDU_QIANFAN"]}})
        self.assertEqual(config.providers, ["tavily", "baidu_qianfan"])
        # 名字合法但没 key ⇒ 构造期被过滤，不报错（"写着但还没配 key"是安全状态）。
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            engine = create_search_engine(config)
        self.assertEqual(engine.domestic_engines, [])
        self.assertIsNone(engine.global_engine)

    def test_unknown_provider_name_fails_loudly(self):
        """写错名字必须报错（死键教训），并给出可选值清单。"""
        message = str(
            _raise_value_error(lambda: create_keyless_engines(["no_such_engine"]))
        )
        self.assertIn("search.keyless_providers", message)
        self.assertIn("bing_rss", message)  # 可选值清单要在（含条款受限的那个）
        message = str(
            _raise_value_error(lambda: create_keyed_engines(["no_such_provider"]))
        )
        self.assertIn("search.providers", message)
        self.assertIn("baidu_qianfan", message)

    def test_timeout_and_numbers_are_clamped(self):
        config = self._load(
            {
                "search": {
                    "timeout_seconds": 999,
                    "cache_ttl_seconds": -5,
                    "throttle_seconds": -1,
                },
            }
        )
        self.assertEqual(config.timeout_seconds, 30)
        self.assertEqual(config.cache_ttl_seconds, 0.0)
        self.assertEqual(config.throttle_seconds, 0.0)

    def test_non_list_provider_field_is_rejected(self):
        with self.assertRaises(ValueError):
            self._load({"search": {"providers": "tavily"}})


def _raise_value_error(action) -> Exception:
    try:
        action()
    except Exception as exc:  # noqa: BLE001 —— 测试辅助：把异常原样交回断言
        return exc
    raise AssertionError("预期抛 ValueError，但没有抛")


class SearchConfigWiringTest(unittest.TestCase):
    """验收点 2：`search:` 段真的能覆盖默认链（不只是被解析了）。"""

    def _engine(self, **fields):
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            return create_search_engine(SearchConfig(**fields))

    def test_providers_order_overrides_default_chain(self):
        with patch.dict(
            os.environ,
            {"BOCHA_API_KEY": "x", "TAVILY_API_KEY": "x"},
            clear=True,
        ):
            engine = create_search_engine(
                SearchConfig(providers=["bocha", "tavily"])
            )
        self.assertEqual(_names(engine.domestic_engines), ["bocha"])
        self.assertEqual(engine.global_engine.name, "tavily")

    def test_keyless_providers_override_chain_composition(self):
        engine = self._engine(keyless_providers=["so360", "sogou"])
        self.assertEqual(_names(engine.keyless_engines), ["so360", "sogou"])

    def test_bing_rss_can_be_enabled_by_config(self):
        engine = self._engine(keyless_providers=["bing_rss", "bing"])
        self.assertEqual(_names(engine.keyless_engines), ["bing_rss", "bing"])

    def test_keyless_chain_can_be_disabled_entirely(self):
        engine = self._engine(keyless_enabled=False)
        self.assertEqual(engine.keyless_engines, [])
        # 此时一个源都没有：必须抛可读错误，而不是静默返回"没搜到"。
        with self.assertRaises(ToolError) as ctx:
            engine.search("今天天气")
        message = str(ctx.exception)
        self.assertIn("没有可用的搜索源", message)
        self.assertIn("README", message)
        self.assertIn("TAVILY_API_KEY", message)  # 报错要点明该配什么

    def test_cache_ttl_and_throttle_come_from_config(self):
        engine = self._engine(cache_ttl_seconds=0, throttle_seconds=2.0)
        # TTL=0 → 缓存关闭（写不进、读不出）
        self.assertFalse(engine._cache.enabled)
        # 限速间隔 = 配置值 × 源倍率（sogou 2×、so360 1.5×）
        self.assertAlmostEqual(engine._throttle.interval_for("bing"), 2.0)
        self.assertAlmostEqual(engine._throttle.interval_for("sogou"), 4.0)
        self.assertAlmostEqual(engine._throttle.interval_for("so360"), 3.0)

    def test_zero_throttle_turns_off_every_source_including_heavy_ones(self):
        """`throttle_seconds=0` 要是真的"全都不限速"，倍率不能把重源留在链上。"""
        engine = self._engine(throttle_seconds=0)
        for name in ("bing", "sogou", "so360"):
            self.assertEqual(engine._throttle.wait(name), 0.0)

    def test_register_web_tools_uses_the_config_for_search(self):
        registry = ToolRegistry()
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            register_web_tools(
                registry,
                search_config=SearchConfig(
                    keyless_providers=["so360"], timeout_seconds=7
                ),
            )
        tool = registry.get("web_search")
        self.assertEqual(_names(tool.search_engine.keyless_engines), ["so360"])
        # 模型没传 timeout 时用配置值（这里是 7，不是写死的 10）。
        self.assertEqual(tool.default_timeout, 7)

    def test_register_web_tools_without_config_is_the_default_chain(self):
        registry = ToolRegistry()
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            register_web_tools(registry)
        tool = registry.get("web_search")
        self.assertNotIn("bing_rss", _names(tool.search_engine.keyless_engines))


class NoCredentialNoticeTest(unittest.TestCase):
    """验收点 3：没有搜索凭据时**显式提示**，不静默走免 Key 链。"""

    def _tool(self, engine: RoutingSearchEngine) -> WebSearchTool:
        return WebSearchTool(search_engine=engine, query_rewriter=lambda q: q)

    def test_keyless_only_chain_marks_result_and_prints_notice(self):
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            engine = RoutingSearchEngine(
                domestic_engines=[],
                keyless_engines=[_StubEngine("bing")],
                include_bing_rss=False,
            )
        self.assertTrue(engine.keyless_only)
        result = self._tool(engine).invoke({"query": "今天天气"})
        self.assertTrue(result.success)
        self.assertTrue(result.data["keyless_only"])
        self.assertIn("未配置搜索 API Key", result.content)
        self.assertIn("第三方条款", result.content)

    def test_empty_result_also_carries_the_notice(self):
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            engine = RoutingSearchEngine(
                domestic_engines=[], keyless_engines=[_StubEngine("bing", [])]
            )
        result = self._tool(engine).invoke({"query": "今天天气"})
        self.assertTrue(result.success)
        self.assertIn("未找到搜索结果。", result.content)
        self.assertIn("未配置搜索 API Key", result.content)

    def test_keyed_chain_has_no_keyless_notice(self):
        """有带 Key 主源时不发免 Key 提示（否则提示会变成噪音）。"""
        keyed = _StubEngine("baidu_qianfan")
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            engine = RoutingSearchEngine(
                domestic_engines=[keyed],
                keyless_engines=[_StubEngine("bing")],
            )
        self.assertFalse(engine.keyless_only)
        result = self._tool(engine).invoke({"query": "今天天气"})
        self.assertFalse(result.data["keyless_only"])
        self.assertNotIn("未配置搜索 API Key", result.content)


class ExampleTemplateTest(unittest.TestCase):
    """公开模板与 README 的 `search` 指引必须与"默认链不含 bing_rss"一致。"""

    @classmethod
    def setUpClass(cls):
        cls.template = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        cls.readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    def test_template_search_section_excludes_bing_rss(self):
        keyless = self.template["search"]["keyless_providers"]
        self.assertNotIn("bing_rss", keyless)
        self.assertEqual(keyless, ["bing", "sogou", "so360"])

    def test_template_search_providers_are_all_known(self):
        names = self.template["search"]["providers"]
        self.assertEqual(names, list(DEFAULT_KEYED_PROVIDERS))

    def test_template_value_matches_builtin_defaults(self):
        """模板写的那份就是代码里的内置默认（两处不能漂）。"""
        config = load_config(str(EXAMPLE_PATH)).search
        self.assertEqual(config.providers, list(DEFAULT_KEYED_PROVIDERS))
        self.assertEqual(config.keyless_providers, list(DEFAULT_KEYLESS_PROVIDERS))
        self.assertTrue(config.keyless_enabled)

    def test_readme_documents_the_third_party_terms_section(self):
        self.assertIn("## 第三方条款", self.readme)
        # 条款章节必须点名被移出默认链的那个源，以及它的条款限制
        self.assertIn("bing_rss", self.readme)
        self.assertIn("个人非商业用途", self.readme)
        # 也要写清"没配 key 会显式提示"，与 NoCredentialNoticeTest 的断言对应
        self.assertIn("未配置搜索 API Key", self.readme)

    def test_engines_built_from_template_contain_no_bing_rss(self):
        with patch.dict(os.environ, _no_search_keys(), clear=True):
            engine = create_search_engine(load_config(str(EXAMPLE_PATH)).search)
        self.assertNotIn("bing_rss", _names(engine.keyless_engines))


class KeylessEngineConstructorsTest(unittest.TestCase):
    """名单 → 实例的映射本身（免 Key 与带 Key 两张注册表各一条）。"""

    def test_keyless_names_map_to_the_expected_classes(self):
        engines = create_keyless_engines(["bing", "sogou", "so360", "bing_rss"])
        self.assertIsInstance(engines[0], BingSearchEngine)
        self.assertIsInstance(engines[1], SogouSearchEngine)
        self.assertIsInstance(engines[2], So360SearchEngine)
        self.assertIsInstance(engines[3], BingRssSearchEngine)

    def test_keyed_names_split_into_domestic_and_global(self):
        domestic, global_engine = create_keyed_engines(["tavily", "doubao", "bocha"])
        self.assertEqual(_names(domestic), ["doubao", "bocha"])
        self.assertEqual(global_engine.name, "tavily")

    def test_second_global_provider_is_ignored(self):
        """路由只有一条全球链：第二个全球源不占位（多写不报错，但只生效第一个）。"""
        _, global_engine = create_keyed_engines(["brave", "tavily"])
        self.assertEqual(global_engine.name, "brave")


if __name__ == "__main__":
    unittest.main()
