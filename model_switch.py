"""模型切换（GUI 供应商/模型选择器）：目录、当前项与持久化选择。

职责边界：
- 本模块只回答四个问题——**有哪些可选**（`options`）、**当前用哪个**
  （`current`）、**切到哪个**（`select`）、**从哪里更新可选列表**
  （`refresh`），并把选择与查询发现分别持久化（`data/model_switch.json` 与
  `data/discovered_models.json`，测试模式隔离）；
- **不自己造 LLM 客户端、也不自己发 HTTP**：客户端经构造参数 `client_factory`
  注入（入口用 `config.create_llm` + `CostTrackingLLM` 组装，见
  `webapp/backend/app/service.py`）；查询经 `query_factory` 注入（入口用
  `llm/catalog.query_provider_models`），因此本模块不 import llm / cost，可独立单测；
- **只影响 primary 角色**（对话与工具决策）。utility / vision / mediator 仍只读
  各自配置段（`config.py:create_llm` 对非 primary 角色的覆盖会直接抛错）。

向后兼容：`config.json` 没有 `models` 段（或目录为空）时，本模块合成**一条隐式
条目**（id=`__config__`，取顶层 `llm_provider` / `llm_model`）——GUI 只展示当前
配置的那个模型，切换能力不出现，行为与加该段之前逐字节一致。

目录的两种来源：**config 手写条目**（权威，label/description 由人维护）+ 
**刷新发现的条目**（`refresh` 从供应商 API 查到后按 provider 分组落盘，按
(provider, model) 与 id 双重去重后合并进 `options()`）。一次成功的刷新会**整个
替换**该 provider 的发现集（下架的模型随之消失）；失败的 provider 保留旧发现，
不会被误擦。
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from config import AppConfig, ModelOption

# 目录为空时的隐式条目 id。这个双下划线前缀是为了不与真实目录里的 id 撞车
# （`_load_models` 不禁止这个 id，但目录项用它会很难排查）。
IMPLICIT_ENTRY_ID = "__config__"


def _default_state_path(test_mode: bool) -> str:
    """选择状态的落盘路径；测试模式切独立文件（与备忘库同一隔离策略）。"""
    return "data/test_model_switch.json" if test_mode else "data/model_switch.json"


def _default_discovered_path(test_mode: bool) -> str:
    """「刷新模型列表」发现集的落盘路径；测试模式同样隔离。"""
    return (
        "data/test_discovered_models.json"
        if test_mode
        else "data/discovered_models.json"
    )


class ModelSwitch:
    """主模型目录 + 当前选择 + 刷新发现 + 持久化（线程安全；入口共用）。"""

    def __init__(
        self,
        config: AppConfig,
        *,
        state_path: str | Path | None = None,
        discovered_path: str | Path | None = None,
        client_factory: Callable[[ModelOption], Any] | None = None,
        query_factory: Callable[[str], list[ModelOption]] | None = None,
    ) -> None:
        self._config = config
        self._catalog: list[ModelOption] = list(config.models.catalog)
        self._client_factory = client_factory
        self._query_factory = query_factory
        self._lock = threading.RLock()
        path = (
            state_path
            if state_path is not None
            else _default_state_path(config.runtime.test_mode)
        )
        self._state_path = Path(path)
        discovered = (
            discovered_path
            if discovered_path is not None
            else _default_discovered_path(config.runtime.test_mode)
        )
        self._discovered_path = Path(discovered)
        # provider -> 该次刷新查得的模型 id 列表（只存 id；label/description 在
        # options() 里按 provider 确定性重建）。
        self._discovered: dict[str, list[str]] = self._load_discovered()
        # 启动顺序：先有目录与默认项，再读持久化选择（读到的 id 必须落在目录里，
        # 否则视为无效并退回默认——坏文件绝不让入口起不来）。
        self._default_id = self._resolve_default_id()
        self._current_id = self._restore_current_id()

    # ---- 目录与当前项 ----

    def options(self) -> list[ModelOption]:
        """可选条目：config 手写目录 + 刷新发现（按 (provider, model) 与 id 去重）。

        目录为空时基线是隐式条目；那时发现的模型同样合并进去（否则“没配目录
        就永远刷不出东西”）。
        """
        base = list(self._catalog) if self._catalog else [self._implicit_option()]
        if not self._discovered:
            return base
        seen_pairs = {(o.provider, o.model) for o in base}
        seen_ids = {o.id for o in base}
        merged = list(base)
        for provider, models in self._discovered.items():
            for model in models:
                if (provider, model) in seen_pairs or model in seen_ids:
                    continue
                seen_pairs.add((provider, model))
                seen_ids.add(model)
                merged.append(
                    ModelOption(
                        id=model,
                        provider=provider,
                        model=model,
                        label=model,
                        description=f"由「刷新模型列表」从 {provider} API 查询得到",
                    )
                )
        return merged

    def _implicit_option(self) -> ModelOption:
        config = self._config
        return ModelOption(
            id=IMPLICIT_ENTRY_ID,
            provider=config.llm_provider,
            model=config.llm_model,
            label=f"配置默认（{config.llm_provider} / {config.llm_model}）",
            description="未配置 models 目录，仅展示当前配置",
        )

    def _find(self, model_id: str) -> ModelOption | None:
        for option in self.options():
            if option.id == model_id:
                return option
        return None

    def _resolve_default_id(self) -> str:
        """目录默认项：config.models.default → catalog 第一条 → 隐式条目。"""
        configured = self._config.models.default
        if self._catalog:
            if configured and any(o.id == configured for o in self._catalog):
                return configured
            return self._catalog[0].id
        return IMPLICIT_ENTRY_ID

    def default_id(self) -> str:
        return self._default_id

    def current_id(self) -> str:
        return self._current_id

    def current(self) -> ModelOption:
        option = self._find(self._current_id)
        # 读到的当前项不在目录里只可能是外部改了配置/状态文件：退回默认项，
        # 让 current() 永远有值（调用方不需要判 None）。
        return option or self._find(self._default_id) or self._implicit_option()

    # ---- 切换 ----

    def select(self, model_id: str) -> ModelOption:
        """把当前选择切到 `model_id` 并持久化；返回新的当前项。

        未知 id 抛 `KeyError`（消息里带上可选 id，GUI 可直接展示）；重复选当前
        项是幂等的（直接返回，不写盘）。
        """
        with self._lock:
            option = self._find(model_id)
            if option is None:
                choices = ", ".join(o.id for o in self.options())
                raise KeyError(f"未知模型 id：{model_id}（可选：{choices}）")
            if option.id != self._current_id:
                self._current_id = option.id
                self._persist_current_id(option.id)
            return option

    # ---- 刷新模型列表 ----

    def refresh_providers(self) -> list[str]:
        """默认要查询的供应商：config 目录里出现过的（按出现顺序去重）。

        目录为空时返回空列表——调用方（API / GUI）此时应显式指定要查谁。
        """
        providers: list[str] = []
        for option in self._catalog:
            if option.provider and option.provider not in providers:
                providers.append(option.provider)
        return providers

    def refresh(self, providers: list[str] | None = None) -> dict[str, Any]:
        """按供应商查询可用模型并更新发现集；返回逐供应商的报告。

        语义（“列表会变”是这个功能存在的原因）：
        - 一次成功的查询**整个替换**该 provider 的发现集（下架的模型随之消失）；
        - 某个 provider 失败（缺 Key / 网络 / 结构异常）**保留它上次的发现**，
          报告 `ok: False` 带上原因——绝不让一次失败的刷新擦掉已有列表；
        - 至少一个 provider 成功才写盘（全失败时盘上文件不变）。
        """
        if self._query_factory is None:
            raise RuntimeError("ModelSwitch 未注入 query_factory，无法刷新模型列表。")
        with self._lock:
            targets = (
                providers if providers is not None else self.refresh_providers()
            )
            report: dict[str, Any] = {}
            changed = False
            for provider in targets:
                name = (provider or "").strip().lower()
                previous = list(self._discovered.get(name, []))
                try:
                    options = self._query_factory(name)
                except Exception as exc:  # noqa: BLE001 - 逐个 try：一个挂不擦别的
                    report[name] = {
                        "ok": False,
                        "error": str(exc),
                        "kept": len(previous),
                    }
                    continue
                models = [option.model for option in options]
                self._discovered[name] = models
                added = len([m for m in models if m not in previous])
                removed = len([m for m in previous if m not in models])
                changed = True
                report[name] = {
                    "ok": True,
                    "count": len(models),
                    "added": added,
                    "removed": removed,
                }
            if changed:
                self._persist_discovered()
            return report

    def build_client(self, option: ModelOption | None = None) -> Any:
        """用入口注入的工厂造一个主 LLM 客户端（默认造当前项的）。

        工厂在入口侧负责 `create_llm(..., role="primary", provider=..., model=...)`
        与 `CostTrackingLLM` 包装——没注入时明确报错，而不是静默返回旧客户端。
        """
        if self._client_factory is None:
            raise RuntimeError("ModelSwitch 未注入 client_factory，无法构造客户端。")
        return self._client_factory(option or self.current())

    # ---- 持久化 ----

    def _restore_current_id(self) -> str:
        """读持久化选择；任何异常 / 无效值都退回默认项（启动不能被打败）。"""
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._default_id
        if isinstance(payload, dict):
            current = payload.get("current")
            if isinstance(current, str) and self._find(current) is not None:
                return current
        return self._default_id

    def _persist_current_id(self, model_id: str) -> None:
        """全量写回（选择是低频的人手点击，不做增量优化）。

        写失败只向上抛：切换已发生在内存里，GUI 会收到错误并可提示用户；
        静默吞掉会让"看着切了、重启后回退"更难排查。
        """
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(
            json.dumps({"current": model_id}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _load_discovered(self) -> dict[str, list[str]]:
        """读发现集；文件缺失 / 损坏 / 结构不符一律视为空（启动不能被打败）。"""
        try:
            payload = json.loads(self._discovered_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(payload, dict):
            return {}
        providers = payload.get("providers")
        if not isinstance(providers, dict):
            return {}
        loaded: dict[str, list[str]] = {}
        for provider, models in providers.items():
            if isinstance(models, list):
                loaded[str(provider)] = [str(model) for model in models]
        return loaded

    def _persist_discovered(self) -> None:
        """全量写回发现集（空 provider 组不落盘）。"""
        self._discovered_path.parent.mkdir(parents=True, exist_ok=True)
        self._discovered_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "providers": {
                        provider: list(models)
                        for provider, models in sorted(self._discovered.items())
                        if models
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # ---- 给 API 的快照 ----

    def snapshot(self) -> dict[str, Any]:
        """`{current, default, options, discovered_count, refresh_providers}`。

        `discovered_count` 是当前合并进来的发现条目数（供 GUI 标注“含 N 个查询
        发现”）；`refresh_providers` 是默认刷新目标（GUI 可在按钮提示里展示）。
        """
        config_ids = {o.id for o in (self._catalog or [self._implicit_option()])}
        discovered_count = len(
            [o for o in self.options() if o.id not in config_ids]
        )
        return {
            "current": self._current_id,
            "default": self._default_id,
            "options": [asdict(option) for option in self.options()],
            "discovered_count": discovered_count,
            "refresh_providers": self.refresh_providers(),
        }
