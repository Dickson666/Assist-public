"""搜索路由与降级链（含成功结果缓存与按源限速）。

职责：
- **工厂表**：`search.providers` / `search.keyless_providers` 里的名字 → 引擎类，
  未知名字**在构造期报错**（写错的 provider 名不该被静默忽略）；
- **路由与降级链**：`RoutingSearchEngine` 按查询内容在"国内链"与"全球链"之间选
  一条，链尾统一挂免 Key 兜底源；前一个源报错就换下一个，**只有全部报错才失败**，
  全部返回空结果则视为"确实没搜到"（失败与无结果是两件事）；
- **跨源的两件状态**：成功结果的短 TTL 缓存（`_SearchResultCache`）与按源最小
  请求间隔（`_RequestThrottle`）。两者都不改变对外语义：只缓存成功（失败必须
  每次重试）、命中缓存不发请求也不等待；
- **配置入口**：`create_search_engine()` 把 `config.json` 的 `search` 段落到构造
  参数（三个入口都经它装配）。

两个最容易踩的配置语义：`search.providers` 的**缺省（null）与 `[]` 不同**——前者
用内置默认顺序（`DEFAULT_KEYED_PROVIDERS`），后者是"一个带 Key 主源都不要"；
`throttle_seconds` 是**基准间隔**，搜狗 / 360 按倍率缩放，所以 `0` 才是真的不限速。

拆自 `agent_tools/web_tools.py`（2026-11，纯搬移、行为不变）。
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from typing import Callable, Iterable

from agent_tools.base import ToolError
from agent_tools.web_search.foundation import (
    SearchEngine,
    SearchResult,
    _clamp_max_results,
    _normalize_whitespace,
)
from agent_tools.web_search.providers import (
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
)




# ---------------------------------------------------------------------------
# 搜索结果缓存与按源限速（2026-09）
# ---------------------------------------------------------------------------
# 都放在**路由层**而不是各 engine 里：路由是生产装配的唯一入口，改一处就覆盖全部源
# （含带 Key 的源与将来新增的源），也不必给每个 engine 复制一份样板代码。
#
# 值来自实测经验，不来自"往大里给"：
# - TTL 300s：分钟级查询（天气/新闻/价格）在几分钟内重复问的概率很高，而结果本身
#   也不会秒级变化；再长就会让"刚部署/刚改版"的验证失真。
# - 间隔 1.0s：免 Key 源是页面抓取，对同一家连打会把验证码/限流请出来；1s 对
#   "一轮 agent 里偶尔调一两次搜索"完全无感。
_DEFAULT_SEARCH_CACHE_TTL_SECONDS = 300.0


_DEFAULT_SEARCH_MIN_INTERVAL_SECONDS = 1.0


# 少数源页面明显更重（搜狗约 470 KB、360 约 430 KB），更该客气一点。
# 存的是**倍率**（相对 `min_interval_seconds`）而不是绝对秒数：配置里把
# `search.throttle_seconds` 调小/调成 0 时，倍率一起缩放，语义才是"全局限速"。
_SEARCH_MIN_INTERVAL_FACTORS = {"sogou": 2.0, "so360": 1.5}


# 条目上限：防长时间运行内存无界增长（超出按 LRU 淘汰最久未用的一条）。
_SEARCH_CACHE_MAX_ENTRIES = 128




class _SearchResultCache:
    """按 `(查询, 结果数)` 缓存**成功**的搜索结果，带 TTL 与条目上限。

    三条语义（都是"缓存不能改变对外行为"的必要条件）：

    1. **只缓存成功**：失败（`ToolError`）绝不入缓存——否则一次网络抖动会被缓存成
       "这个源坏了"，在 TTL 内持续失败，而实际上它早恢复了。空列表算成功
       （"源可用但确实没搜到"），也缓存，省掉重复的必然空查询。
    2. **缓存值带引擎名**：命中时把 `last_engine_name` 回填成"当时命中的那个源"，
       否则 trace 会因为缓存而报告错误的来源。
    3. **命中返回副本**：`SearchResult` 是冻结的，但列表本身可变，返回内部列表
       会让调用方的排序/裁剪改到缓存内容。

    `clock` 可注入（默认 `time.monotonic`，不受系统改时间影响），测试用假时钟推进
    过期，不真等。加锁是因为 webapp 把 agent 跑在线程里，缓存是进程内共享状态。
    """

    def __init__(
        self,
        ttl_seconds: float,
        max_entries: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._max_entries = max(0, int(max_entries))
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: "OrderedDict[tuple[str, int], tuple[float, str, list[SearchResult]]]" = (
            OrderedDict()
        )

    @property
    def enabled(self) -> bool:
        """TTL 或条目上限为 0 即视为关闭（便于"临时关掉缓存"地排查问题）。"""
        return self._ttl_seconds > 0 and self._max_entries > 0

    def get(self, key: tuple[str, int]) -> tuple[str, list[SearchResult]] | None:
        """取未过期的缓存项；未命中或已过期返回 None。"""
        if not self.enabled:
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            stored_at, engine_name, results = entry
            if self._clock() - stored_at >= self._ttl_seconds:
                # 过期即删：留着只会占位置，还会让 LRU 误判它是"最近用过"。
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return engine_name, list(results)

    def put(self, key: tuple[str, int], engine_name: str, results: list[SearchResult]) -> None:
        """写入缓存并做 LRU 淘汰（按插入/访问顺序）。"""
        if not self.enabled:
            return
        with self._lock:
            self._entries[key] = (self._clock(), engine_name, list(results))
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)




class _RequestThrottle:
    """按源限速：同一源的两次**真实请求**之间至少间隔 `min_interval` 秒。

    - 间隔按引擎名取：`overrides` 里的源用各自的值，其余用 `default_interval`；
      间隔 <= 0 的源不限速（带 Key 的官方接口按 QPS 计费，通常不需要客户端限速）。
    - 先占位再睡：时间戳在锁内就更新为"本次请求"的时刻，并发线程不会因为同时通过
      检查而一起打出去（否则限速在多线程入口下形同虚设）。
    - `clock` / `sleep` 可注入：测试用假时钟 + 假 sleep 验证间隔与退避，不真睡 1 秒。
    - 只对"即将发出的请求"调用（在 `search()` 的循环里），命中缓存时不调用——
      限速的目的是"少打对方服务器"，缓存命中根本不发请求。
    """

    def __init__(
        self,
        default_interval: float,
        overrides: dict[str, float] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._default_interval = float(default_interval)
        self._overrides = dict(overrides or {})
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._last_request_at: dict[str, float] = {}

    def interval_for(self, engine_name: str) -> float:
        """该源的最小间隔（秒）。"""
        return float(self._overrides.get(engine_name, self._default_interval))

    def wait(self, engine_name: str) -> float:
        """必要时等待，返回实际等待的秒数（0 表示直接放行）。"""
        interval = self.interval_for(engine_name)
        if interval <= 0:
            return 0.0
        with self._lock:
            now = self._clock()
            last = self._last_request_at.get(engine_name)
            delay = 0.0 if last is None else max(0.0, interval - (now - last))
            # 占位：把"这次请求"的时刻记成 now+delay，后面的线程据此排队。
            self._last_request_at[engine_name] = now + delay
        if delay > 0:
            self._sleep(delay)
        return delay




# 免 Key 源的构造注册表（配置 `search.keyless_providers` 里写的就是这里的键）。
# 未知名字**在构造期报错**（带可选值清单），不静默忽略——"写了不生效"是本仓
# 反复返工的那类问题（死键教训：写了不生效的配置键必须有守卫）。
_KEYLESS_ENGINE_FACTORIES: dict[str, Callable[[], SearchEngine]] = {
    "bing_rss": BingRssSearchEngine,
    "bing": BingSearchEngine,
    "sogou": SogouSearchEngine,
    "so360": So360SearchEngine,
}



# 默认免 Key 链（顺序即优先级）——**不含 `bing_rss`**，理由见
# `_default_keyless_engines` 的 docstring。
DEFAULT_KEYLESS_PROVIDERS: tuple[str, ...] = ("bing", "sogou", "so360")



# 带 Key 主源的构造注册表（配置 `search.providers` 里写的就是这里的键）。
# 缺 Key 的源在构造期被 `_with_available_keys` 过滤掉，所以"写着但没配 key"不报错。
_KEYED_ENGINE_FACTORIES: dict[str, Callable[[], SearchEngine]] = {
    "baidu_qianfan": BaiduQianfanSearchEngine,
    "doubao": DoubaoSearchEngine,
    "bocha": BochaSearchEngine,
    "tavily": TavilySearchEngine,
    "brave": BraveSearchEngine,
    "serper": SerperSearchEngine,
    "exa": ExaSearchEngine,
}



# 区域划分决定这个源进"国内链"还是"全球链"（路由规则见
# README.md）：中文/国内内容走国内链，英文/学术/开源走全球链。
_DOMESTIC_PROVIDERS: frozenset[str] = frozenset(
    {"baidu_qianfan", "doubao", "bocha"}
)



# 默认带 Key 主源顺序：国内先（稳定、便宜、快），全球兜底（Tavily 面向 Agent、
# 返回结构化结果）。`search.providers` 缺省时就用这份。
DEFAULT_KEYED_PROVIDERS: tuple[str, ...] = ("baidu_qianfan", "doubao", "tavily")




def _create_engines(
    providers: Iterable[str],
    factories: dict[str, Callable[[], SearchEngine]],
    *,
    field_name: str,
) -> list[SearchEngine]:
    """按名字列表建引擎；名字不存在就在构造期失败，而不是静默少一个源。"""
    engines: list[SearchEngine] = []
    for raw_name in providers:
        name = str(raw_name).strip().lower()
        factory = factories.get(name)
        if factory is None:
            known = "、".join(sorted(factories))
            raise ValueError(
                f"{field_name} 里有未知的搜索源：{raw_name!r}（可选：{known}）"
            )
        engines.append(factory())
    return engines




def create_keyless_engines(providers: Iterable[str]) -> list[SearchEngine]:
    """按名字列表构造免 Key 源（顺序即优先级）；未知名字抛 `ValueError`。"""
    return _create_engines(
        providers,
        _KEYLESS_ENGINE_FACTORIES,
        field_name="search.keyless_providers",
    )




def create_keyed_engines(
    providers: Iterable[str],
) -> tuple[list[SearchEngine], SearchEngine | None]:
    """按名字列表构造带 Key 主源，返回（国内链, 全球源）。

    区域由 `_DOMESTIC_PROVIDERS` 决定；列表里出现多个"全球源"时只用第一个
    （路由层只有一条全球链，第二/第三个全球源会白占位置），其余忽略。
    """
    names = [str(item).strip().lower() for item in providers]
    engines = _create_engines(
        names, _KEYED_ENGINE_FACTORIES, field_name="search.providers"
    )
    domestic: list[SearchEngine] = []
    global_engine: SearchEngine | None = None
    for engine, name in zip(engines, names):
        if name in _DOMESTIC_PROVIDERS:
            domestic.append(engine)
        elif global_engine is None:
            global_engine = engine
    return domestic, global_engine




def _keyed_provider_env_hint() -> str:
    """带 Key 主源需要的环境变量名（写进"没有任何搜索源"的报错文案）。"""
    return "、".join(
        sorted(
            {
                getattr(factory, "api_key_env", "")
                for factory in _KEYED_ENGINE_FACTORIES.values()
            }
            - {""}
        )
    )




def _default_keyless_engines(*, include_bing_rss: bool = False) -> list[SearchEngine]:
    """默认免 Key 兜底链（顺序即优先级）。

    顺序依据（2026-09 本机实测）：必应网页版（结果更全）→ 搜狗 → 360。三者都不需要
    任何凭据，因此**只要网络可达就一定能搜**——这修掉了此前"没配任何 Key 就 100%
    搜不到"的硬伤。

    **`bing_rss` 默认不在链上（2026-11-27 合规核对）**：必应 RSS 的版权声明
    限定"个人非商业用途、在 RSS 聚合器中呈现必应结果"，其他用途需微软书面许可。
    公开默认不该依赖这样一个条款受限的数据源，所以它被移出默认链、改为**显式启用**：
    要么在 `config.json` 的 `search.keyless_providers` 里写上 `"bing_rss"`，要么在
    代码里传 `include_bing_rss=True`。显式启用时它仍排第一位（当初的实测结论是它最省：
    几 KB XML、结构最稳）。

    百度网页抓取**不在此链**：实测它已稳定返回约 1.4 KiB 的"安全验证"页
    （当年的实现会识别并如实报错），放进链路只会多一次必然失败的往返 —— 它 2026-11
    已随 `DuckDuckGoSearchEngine` 一起搬进 `旧版实现`。
    """
    names = list(DEFAULT_KEYLESS_PROVIDERS)
    if include_bing_rss:
        names.insert(0, "bing_rss")
    return create_keyless_engines(names)




def _with_available_keys(engines: list[SearchEngine]) -> list[SearchEngine]:
    """只保留"当前进程里 Key 可用"的带 Key 源。

    缺 Key 的源在链上只会白跑一趟（`_require_api_key` 在发请求前就抛错），既拉长
    降级路径，又让最终错误信息指向一个**本来就不可能成功**的源。构造期一次性过滤，
    语义等价于"路由只在可用的源之间降级"；代价是进程内后补的环境变量不会生效
    （与入口装配"启动期定型"的既有取向一致）。

    没声明 `api_key_env` 的源（免 Key 源、测试用的假引擎）一律保留。
    """
    available: list[SearchEngine] = []
    for engine in engines:
        env_name = getattr(engine, "api_key_env", "")
        if env_name and not (getattr(engine, "api_key", "") or os.environ.get(env_name)):
            continue
        available.append(engine)
    return available




class RoutingSearchEngine(SearchEngine):
    """根据查询内容在国内搜索源和全球搜索源之间自动路由。

    除路由外还承担两件"跨源"的事（放这里是刻意的，见上文常量区说明）：
    **成功结果的短 TTL 缓存**（`_SearchResultCache`）与**按源最小请求间隔**
    （`_RequestThrottle`）。两者都能从构造参数关掉/调参，便于排查与测试。

    生产装配走 `create_search_engine()`（读 `config.json` 的 `search` 段）；
    直接构造本类（或传构造参数）是配置之外的另一条调参路径，测试与调试用。

    `keyless_only` 是构造期定型的只读事实（链路里没有任何带 Key 主源）：工具层
    据此把"这次结果是免 Key 网页抓取来的"写进返回，而不是静默降级。
    """

    name = "auto"

    def __init__(
        self,
        *,
        domestic_engines: list[SearchEngine] | None = None,
        global_engine: SearchEngine | None = None,
        keyless_engines: list[SearchEngine] | None = None,
        include_bing_rss: bool = False,
        use_default_keyed: bool = True,
        cache_ttl_seconds: float = _DEFAULT_SEARCH_CACHE_TTL_SECONDS,
        cache_max_entries: int = _SEARCH_CACHE_MAX_ENTRIES,
        min_interval_seconds: float = _DEFAULT_SEARCH_MIN_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # 默认带 Key 主源取自 DEFAULT_KEYED_PROVIDERS（千帆 → 豆包为国内链、
        # Tavily 为全球源）；只有调用方没显式给那部分时才建默认那份。
        default_domestic: list[SearchEngine] = []
        default_global: SearchEngine | None = None
        # `use_default_keyed=False` 时"没传"就真的是"不要"——配置化构造
        # （`create_search_engine`）靠它表达 `search.providers = []` 这种显式空链，
        # 否则 None 会被当成"没传"而补回内置默认源。
        if use_default_keyed and (domestic_engines is None or global_engine is None):
            default_domestic, default_global = create_keyed_engines(
                DEFAULT_KEYED_PROVIDERS
            )
        # 默认国内链路：千帆（官方接口，稳定）→ 豆包（长摘要，作为备用源）。
        # 顺序即优先级：稳定、便宜、快的放前面。
        self.domestic_engines = _with_available_keys(
            domestic_engines if domestic_engines is not None else default_domestic
        )
        # 默认全球源：Tavily（面向 Agent，返回结构化结果）。缺 Key 时置 None，
        # 链路自然只剩免 Key 兜底源——而不是先在链上放一个必然失败的源。
        global_source = global_engine if global_engine is not None else default_global
        global_candidates = _with_available_keys(
            [global_source] if global_source is not None else []
        )
        self.global_engine: SearchEngine | None = (
            global_candidates[0] if global_candidates else None
        )
        # 免 Key 兜底链：链尾常驻，保证"没有任何 Key 也能搜到"。
        # `bing_rss` 默认**不在**链上（条款受限，见 `_default_keyless_engines`）：
        # 要它就在配置里显式点名，或在这里传 `include_bing_rss=True`。
        self.keyless_engines = (
            keyless_engines
            if keyless_engines is not None
            else _default_keyless_engines(include_bing_rss=include_bing_rss)
        )
        self._cache = _SearchResultCache(cache_ttl_seconds, cache_max_entries, clock)
        self._throttle = _RequestThrottle(
            min_interval_seconds,
            # 倍率随全局间隔缩放：throttle_seconds=0 才是真的"全都不限速"。
            {
                name: min_interval_seconds * factor
                for name, factor in _SEARCH_MIN_INTERVAL_FACTORS.items()
            },
            clock,
            sleep,
        )
        # "本次调用用了哪个源 / 是否降级"是**按次**结果，放进线程局部存储：
        # 同一个路由实例是进程内共享的（registry 每个入口建一次），而 webapp 把
        # agent 跑在线程里；写成普通实例属性会让 A 会话的 trace 报出 B 会话的源名
        # 与降级标记。读取沿用 `last_engine_name` / `last_degraded` 两个属性
        # （见下面 property），因此 WebSearchTool 与测试的写法不变。
        self._call_state = threading.local()
        # 链路里**一个带 Key 的主源都没有**时为 True：此时结果全部来自免 Key
        # 网页抓取，WebSearchTool 会把这件事显式写进返回（不再静默走免 Key 链）。
        # 它只取决于构造期已定型的链路构成，因此不需要按次回填。
        self.keyless_only = not (self.domestic_engines or self.global_engine is not None)

    @property
    def last_engine_name(self) -> str:
        """本次调用实际给出结果的源名；还没调用过时回落成路由自身的 `name`。"""
        return getattr(self._call_state, "engine_name", self.name)

    @last_engine_name.setter
    def last_engine_name(self, value: str) -> None:
        self._call_state.engine_name = value

    @property
    def last_degraded(self) -> bool:
        """本次调用是否降级到了免 Key 兜底链（未调用过时恒 False）。

        必须有初值：此前它在 `search()` 内首次赋值，读取方只能靠
        `getattr(..., False)` 探测，同一语义出现两种表示。
        """
        return bool(getattr(self._call_state, "degraded", False))

    @last_degraded.setter
    def last_degraded(self, value: bool) -> None:
        self._call_state.degraded = bool(value)

    def _is_keyless_name(self, engine_name: str) -> bool:
        """给定的源名是否属于免 Key 兜底链（= 这次结果算"降级"）。"""
        return any(engine.name == engine_name for engine in self.keyless_engines)

    def _mark_call_outcome(self, engine_name: str, degraded: bool) -> None:
        """记录一次调用的结果归属（两个属性唯一的写入点）。

        缓存命中路径也必须调用它——否则上一次调用的 `last_degraded` 会残留，
        让"零成本的缓存命中"被报告成"降级到了免 Key 链"。
        """
        self.last_engine_name = engine_name
        self.last_degraded = degraded

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout: int = 10,
    ) -> list[SearchResult]:
        query = query.strip()
        # 空查询由路由层自己挡（provider 也会挡，但这里挡更早、文案更一致）。
        if not query:
            raise ToolError("搜索关键词不能为空。")

        # 缓存键用**钳制后**的结果数：各家对 max_results 的语义不同（统一钳到 1–10），
        # 不钳制会让 `5` 与 `99` 落成不同条目、白白多打一次对方服务器。
        cache_key = (query, _clamp_max_results(max_results))
        cached = self._cache.get(cache_key)
        if cached is not None:
            # 命中时同样如实回报来源：trace 里必须看得出这是"当时哪个源给的"。
            engine_name, results = cached
            # 降级标记同样要按缓存的源名回填（不能沿用上一次调用的值）。
            self._mark_call_outcome(
                engine_name, self._is_keyless_name(engine_name)
            )
            return results

        # 路由规则（详见 README.md）：
        # - 全球/学术/开源类查询：全球源优先，**失败后回退**免 Key 兜底链；
        # - 其余（默认中文/国内内容）：国内链路 + 免 Key 兜底链
        #   （避免把中文查询发给英文索引，既费钱又搜不到）。
        # 两条链路都以 `keyless_engines` 收尾：没有 Key 的部署也能搜到东西。
        if _is_global_search_query(query):
            engines = [*self._global_chain(), *self.keyless_engines]
        else:
            engines = [*self.domestic_engines, *self.keyless_engines]

        # 全部源都被过滤掉（例如显式传入空的 keyless 链且没有任何 Key）时，
        # 必须给出可执行的错误文案，而不是静默返回"没搜到"。
        # 文案要指出**怎么配**（key 名 / 配置项 / README 章节），而不只是"不可用"。
        if not engines:
            raise ToolError(
                "没有可用的搜索源：未配置任何搜索 API Key"
                f"（可选 {_keyed_provider_env_hint()}），"
                "且免 Key 兜底链被关闭（config.json 的 search.keyless_enabled=false）"
                "或为空。请在 .env 里配置任一搜索 Key，或在 search 段启用免 Key 源；"
                "见 README「第三方条款」。"
            )

        last_error: ToolError | None = None
        last_engine_name = self.name
        # 降级标注（2026-11 探针发现）：结果来自免 Key 兜底链而链路里存在主源时，
        # WebSearchTool 把它显式写进返回——静默降级会让调用方误判结果质量与预期源
        # 一致。本次调用到底算不算降级，在**每条出口**上按"实际给出结果的源"定型。
        last_degraded = False

        # 降级链：逐个尝试，只捕获 ToolError（见模块 docstring 的不变量 1）。
        for engine in engines:
            last_engine_name = engine.name
            last_degraded = self._is_keyless_name(engine.name)
            # 限速只挡"真的要发出去的请求"：命中缓存时根本走不到这里。
            self._throttle.wait(engine.name)
            try:
                results = engine.search(
                    query,
                    max_results=max_results,
                    timeout=timeout,
                )
            except ToolError as exc:
                last_error = exc
                continue

            # 拿到非空结果就返回：**不**继续尝试后面的源。
            # 语义是"这个源可用且有结果"，而不是"把多个源的结果合并"——
            # 合并会让引用编号混乱、成本成倍，收益却很小。
            if results:
                self._mark_call_outcome(engine.name, last_degraded)
                self._cache.put(cache_key, engine.name, results)
                return results

        # 走到这里有两种情况：全部报错（last_error 非空），或全部返回空结果。
        # 前者必须失败（否则"网络不通"会被伪装成"没搜到"），
        # 后者返回空列表，由工具层回"未找到搜索结果。"。
        if last_error is not None:
            self._mark_call_outcome(last_engine_name, last_degraded)
            # 带上报错的源名：链路现在有 3~6 个源，不写清楚没法排查"到底是谁挂了"。
            raise ToolError(
                f"所有搜索源均不可用（最后失败：{last_engine_name}）：{last_error}"
            ) from last_error
        # "确实没搜到"也是成功结果，一样缓存：同一句话在 TTL 内不会被反复重打。
        self._mark_call_outcome(last_engine_name, last_degraded)
        self._cache.put(cache_key, last_engine_name, [])
        return []

    def _global_chain(self) -> list[SearchEngine]:
        """全球链：Tavily 可用时在前，否则为空（由免 Key 链兜底）。"""
        return [self.global_engine] if self.global_engine is not None else []




def create_search_engine(
    search_config: object | None = None,
    *,
    include_bing_rss: bool = False,
) -> RoutingSearchEngine:
    """按 `config.json` 的 `search` 段构造生产用搜索链（配置化入口）。

    形参接受 `config.SearchConfig`（鸭子类型，避免无谓的跨层 import：`agent_tools`
    一律不 import `config`）；传 `None`（或字段缺省）＝ 内置默认链。

    构造结果与三点约定：
    - `providers=None` → `DEFAULT_KEYED_PROVIDERS`；`providers=[]` → 不要主源。
      缺 Key 的主源在构造期被 `_with_available_keys` 过滤（不报错、也不占位）。
    - `keyless_enabled=False` → 整条免 Key 兜底链都不挂（`keyless_engines=[]`）。
    - `keyless_providers` 缺省用 `DEFAULT_KEYLESS_PROVIDERS`（**不含 `bing_rss`**）；
      写了 `"bing_rss"` 才挂——条款见 README「第三方条款」。

    `include_bing_rss=True` 是给"代码里显式要它"的场景留的开关，与配置无关。
    """

    def _field(name: str, default):
        if search_config is None:
            return default
        return getattr(search_config, name, default)

    providers = _field("providers", None)
    if providers is None:
        domestic, global_engine = create_keyed_engines(DEFAULT_KEYED_PROVIDERS)
    else:
        domestic, global_engine = create_keyed_engines(providers)

    if _field("keyless_enabled", True):
        keyless_providers = _field("keyless_providers", None)
        keyless: list[SearchEngine] = (
            _default_keyless_engines(include_bing_rss=include_bing_rss)
            if keyless_providers is None
            else create_keyless_engines(keyless_providers)
        )
    else:
        keyless = []

    return RoutingSearchEngine(
        domestic_engines=domestic,
        global_engine=global_engine,
        # 主源已由本函数按配置算完：不要再让路由层补内置默认（否则
        # `providers: []` 会被悄悄变回"千帆+豆包+Tavily"）。
        use_default_keyed=False,
        keyless_engines=keyless,
        cache_ttl_seconds=float(
            _field("cache_ttl_seconds", _DEFAULT_SEARCH_CACHE_TTL_SECONDS)
        ),
        min_interval_seconds=float(
            _field("throttle_seconds", _DEFAULT_SEARCH_MIN_INTERVAL_SECONDS)
        ),
    )




def _is_global_search_query(query: str) -> bool:
    """判断查询该走"全球源"还是"国内源"。

    两条判据，命中任一即视为全球查询：
    1. **显式关键词**：学术（arxiv/pubmed/doi/论文/文献/会议/专利）、开源与代码
       （github/gitlab/bitbucket/repository/commit/pull request/issue/npm/pypi/
       源代码/开源/代码仓库）、以及"全球/国际/国外/英文"这类明确的空间限定。
       这些内容在国内源上覆盖普遍较差，这是路由规则而非偏好。
    2. **纯 ASCII 无中文**：整条查询没有任何汉字但含拉丁字母 —— 按"英文查询"
       处理。中文查询则不落到这条（避免把中文查询发给英文索引）。
    """
    normalized = query.strip().lower()
    if not normalized:
        return False

    global_keywords = (
        "arxiv",
        "pubmed",
        "doi",
        "academic",
        "research",
        "journal",
        "paper",
        "论文",
        "文献",
        "学术",
        "会议",
        "专利",
        "github",
        "gitlab",
        "bitbucket",
        "git",
        "repository",
        "repo",
        "commit",
        "pull request",
        "merge request",
        "issue",
        "npm",
        "pypi",
        "package",
        "源代码",
        "开源",
        "代码仓库",
        "提交",
        "合并请求",
        "全球",
        "国际",
        "国外",
        "英文",
    )
    if any(keyword in normalized for keyword in global_keywords):
        return True

    # CJK 统一表意文字区间（\u4e00–\u9fff）：够覆盖常用汉字；
    # 未覆盖假名/谚文等，那些语种会被当成"非中文"走全球源（可接受）。
    has_cjk = any("\u4e00" <= char <= "\u9fff" for char in query)
    has_ascii_word = any(char.isascii() and char.isalpha() for char in query)
    return has_ascii_word and not has_cjk




def _rewrite_search_query(query: str) -> str:
    """把用户口吻的查询改写成搜索引擎友好的关键词串。

    改动都很保守（只删不加），因为改写错了会静默改变检索语义：
    - 压空白、去掉首尾成对引号；
    - 去掉"请帮我搜索/帮我查一下"这类**前缀礼貌语**（只删一个前缀，且只删开头）；
    - 去掉尾部的句末标点（句号/问号/分号在检索里是噪音）；
    - 截到 200 字符：超长查询既检索不出精度，也容易触发服务端的参数限制。
    """
    query = _normalize_whitespace(query.strip())
    if not query:
        return query

    query = query.strip("\"'“”‘’")
    prefixes = (
        "请帮我搜索",
        "帮我搜索",
        "请搜索",
        "搜索一下",
        "查询一下",
        "查找一下",
        "帮我查一下",
        "帮我查",
    )
    for prefix in prefixes:
        if query.startswith(prefix):
            # 去掉前缀后还要剥掉紧跟的冒号/逗号，否则会留下 "：关键词" 这种残渣。
            # 只处理第一个命中的前缀（break），避免连续剥掉多层。
            query = query[len(prefix) :].lstrip(":：,， ").strip()
            break

    return query.rstrip("。.!?？;；")[:200]
