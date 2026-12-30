"""cost 包的公开导出面（记账 · 会话日志 · 记账装饰器 · 调用语义 scope）。

职责：收敛成本模块的对外名字，让 chat.py / webapp 后端只写 `from cost import ...`。

关键设计不变量：
- 导出面**故意很小**：`CostTracker`（内存累计 + 落盘）、`CostTrackingLLM`（装饰器）、
  `ConversationTraceLogger`（prompt 日志）、`LLMCallContext`（scope 载荷）与
  `llm_call_scope`（标注入口）。价格表与计算/估算函数属于内部实现细节，
  由本包内模块直接互相 import（如 tracker → calculator），不对外暴露，
  以免调用方绕过 tracker 自己算钱导致口径不一致。
- `LLMCallContext` 被导出是给测试与自定义 sink 构造用的；业务代码应通过
  `scope` / `llm_call_scope` 间接表达语义，不要手改 ContextVar。
- 本文件是**惰性求值**的（PEP 562 `__getattr__`，2026-10 为 harness 包级解耦
  从急性求值切换而来）：每个公开名首次被访问时才 import `cost.tracker`。切换前
  "import 任意 `cost.<子模块>` 都会连带 import tracker，进而 import `llm`（包级）"，
  因此 `harness/translation.py` 的 `from cost.estimator import ...`（估算是叶子，
  只用 llm 的类型标注）会被拖去加载整个记账链。现在那条 import 只加载
  `cost.estimator`。直接 `import cost.<子模块>` 的调用方同样只付目标模块的导入。
  注意 tracker → llm 的依赖仍在：访问任何本 facade 名字仍会拉起 llm 包。
"""

from typing import Any

# 公开名 → (子模块, 属性名)。当前导出全部住在 cost.tracker。
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ConversationTraceLogger": ("cost.tracker", "ConversationTraceLogger"),
    "CostTracker": ("cost.tracker", "CostTracker"),
    "CostTrackingLLM": ("cost.tracker", "CostTrackingLLM"),
    "LLMCallContext": ("cost.tracker", "LLMCallContext"),
    "llm_call_scope": ("cost.tracker", "llm_call_scope"),
}


def __getattr__(name: str) -> Any:
    """按需 import 公开名所在的子模块（结果写回 globals 缓存）。"""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value  # 缓存，后续访问不再走 __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "ConversationTraceLogger",
    "CostTracker",
    "CostTrackingLLM",
    "LLMCallContext",
    "llm_call_scope",
]
