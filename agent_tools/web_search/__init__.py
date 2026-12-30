"""搜索子系统（`agent_tools/web_search/`）：从 `web_tools.py` 拆出的四层。

层次自下而上，依赖单向（下层不 import 上层）：

- `foundation`：结果契约（`SearchResult` / `SearchEngine`）+ HTTP 请求与 URL 校验
  + HTML DOM 解析；
- `providers`：13 个源，统一把各自响应归一成 `SearchResult`；
- `routing`：工厂表、路由与降级链、成功结果缓存、按源限速、`create_search_engine`；
- `ranking`：URL 归一化、去重、按相关度重排、引用编号。

对外使用请从具体模块导入（本 `__init__` 刻意不 eager-import，避免 import 这个包
就把 13 个 provider 全拉起来）。面向模型的工具壳仍在 `agent_tools/web_tools.py`
（`web_fetch` / `web_search`），它会 re-export 本包的名字。
"""
