"""model_switch（GUI 模型 / 供应商切换 + 刷新模型列表）单元测试。

覆盖五类语义：隐式条目（无 models 目录的向后兼容）、目录与默认项、切换与
持久化（含坏文件 / 未知 id 的降级）、client_factory 注入、刷新（合并去重 /
整个替换发现集 / 失败保留旧发现 / 发现集落盘）。落盘一律走显式 state_path /
discovered_path 的临时目录，不碰 data/ 下的真实状态。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from config import ModelOption, load_config
from model_switch import IMPLICIT_ENTRY_ID, ModelSwitch


def make_config(catalog: list[dict] | None = None, default: str | None = None) -> object:
    """用临时 config.json 造一个 AppConfig（test_config 同款最小写法）。"""
    payload: dict = {
        "llm_provider": "deepseek",
        "llm_model": "deepseek-v4-flash",
    }
    if catalog is not None:
        payload["models"] = {"catalog": catalog, "default": default}
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "config.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return load_config(str(path))


CATALOG = [
    {"id": "flash", "provider": "DeepSeek", "model": "deepseek-v4-flash"},
    {"id": "pro", "provider": "deepseek", "model": "deepseek-v4-pro", "label": "Pro"},
    {
        "id": "muse",
        "provider": "nvidia",
        "model": "meta/muse-glimmer-30b",
        "label": "Muse",
        "description": "NIM 端点",
    },
]


class _StateDirTestCase(unittest.TestCase):
    """给每个用例一个显式清理的临时目录（state_path 落这里面）。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def state_file(self, name: str = "state.json") -> Path:
        return Path(self._tmp.name) / name


class ImplicitEntryTest(_StateDirTestCase):
    """没有 models 段（或目录为空）时的向后兼容语义。"""

    def test_empty_catalog_yields_single_implicit_option(self):
        switch = ModelSwitch(make_config(), state_path=self.state_file())
        options = switch.options()
        self.assertEqual(len(options), 1)
        self.assertEqual(options[0].id, IMPLICIT_ENTRY_ID)
        self.assertEqual(options[0].provider, "deepseek")
        self.assertEqual(options[0].model, "deepseek-v4-flash")
        self.assertEqual(switch.current_id(), IMPLICIT_ENTRY_ID)
        self.assertIn("配置默认", options[0].label)

    def test_empty_catalog_list_is_also_implicit(self):
        switch = ModelSwitch(make_config(catalog=[]), state_path=self.state_file())
        self.assertEqual([o.id for o in switch.options()], [IMPLICIT_ENTRY_ID])


class CatalogAndDefaultTest(_StateDirTestCase):
    def test_options_keep_catalog_order_and_normalize_provider(self):
        switch = ModelSwitch(make_config(CATALOG), state_path=self.state_file())
        options = switch.options()
        self.assertEqual([o.id for o in options], ["flash", "pro", "muse"])
        # provider 不区分大小写（"DeepSeek" → deepseek）。
        self.assertEqual(options[0].provider, "deepseek")
        # label 缺省回落到 id。
        self.assertEqual(options[0].label, "flash")
        self.assertEqual(options[1].label, "Pro")

    def test_default_comes_from_config(self):
        switch = ModelSwitch(
            make_config(CATALOG, default="muse"), state_path=self.state_file()
        )
        self.assertEqual(switch.default_id(), "muse")
        self.assertEqual(switch.current_id(), "muse")

    def test_default_falls_back_to_first_entry(self):
        switch = ModelSwitch(make_config(CATALOG), state_path=self.state_file())
        self.assertEqual(switch.default_id(), "flash")
        self.assertEqual(switch.current_id(), "flash")


class SelectAndPersistTest(_StateDirTestCase):
    def make(self, *, default: str | None = None) -> ModelSwitch:
        return ModelSwitch(
            make_config(CATALOG, default=default), state_path=self.state_file()
        )

    def test_select_switches_and_persists(self):
        state = self.state_file()
        switch = ModelSwitch(make_config(CATALOG), state_path=state)
        option = switch.select("pro")
        self.assertEqual(option.id, "pro")
        self.assertEqual(switch.current_id(), "pro")
        self.assertEqual(
            json.loads(state.read_text(encoding="utf-8")), {"current": "pro"}
        )

    def test_new_instance_restores_persisted_choice(self):
        state = self.state_file()
        first = ModelSwitch(make_config(CATALOG), state_path=state)
        first.select("muse")
        restored = ModelSwitch(make_config(CATALOG), state_path=state)
        self.assertEqual(restored.current_id(), "muse")

    def test_select_same_id_is_idempotent(self):
        switch = self.make(default="pro")
        self.assertEqual(switch.select("pro").id, "pro")
        self.assertEqual(switch.current_id(), "pro")

    def test_select_unknown_raises_keyerror_with_choices(self):
        switch = self.make()
        with self.assertRaises(KeyError) as caught:
            switch.select("gpt-9")
        message = str(caught.exception)
        self.assertIn("gpt-9", message)
        # 可行动：消息里带上全部可选 id。
        for choice in ("flash", "pro", "muse"):
            self.assertIn(choice, message)

    def test_corrupt_state_file_falls_back_to_default(self):
        state = self.state_file()
        state.write_text("{not json", encoding="utf-8")
        switch = ModelSwitch(make_config(CATALOG, default="pro"), state_path=state)
        self.assertEqual(switch.current_id(), "pro")

    def test_unknown_persisted_id_falls_back_to_default(self):
        state = self.state_file()
        state.write_text(json.dumps({"current": "ghost"}), encoding="utf-8")
        switch = ModelSwitch(make_config(CATALOG, default="flash"), state_path=state)
        self.assertEqual(switch.current_id(), "flash")

    def test_snapshot_shape_for_api(self):
        switch = self.make()
        snapshot = switch.snapshot()
        self.assertEqual(snapshot["current"], "flash")
        self.assertEqual(snapshot["default"], "flash")
        self.assertEqual(len(snapshot["options"]), 3)
        self.assertEqual(snapshot["options"][2]["model"], "meta/muse-glimmer-30b")


class ClientFactoryTest(_StateDirTestCase):
    def test_build_client_uses_factory_with_current_option(self):
        seen: list[object] = []

        def factory(option):
            seen.append(option)
            return f"client:{option.id}"

        switch = ModelSwitch(
            make_config(CATALOG, default="pro"),
            state_path=self.state_file(),
            client_factory=factory,
        )
        self.assertEqual(switch.build_client(), "client:pro")
        self.assertEqual(seen[0].id, "pro")

    def test_build_client_without_factory_raises(self):
        switch = ModelSwitch(make_config(CATALOG), state_path=self.state_file())
        with self.assertRaises(RuntimeError):
            switch.build_client()


class RefreshTest(_StateDirTestCase):
    """「刷新模型列表」：合并去重、整个替换、失败保留旧发现、落盘。"""

    def make(self, *, default: str | None = None, query=None) -> ModelSwitch:
        return ModelSwitch(
            make_config(CATALOG, default=default),
            state_path=self.state_file("state.json"),
            discovered_path=self.state_file("discovered.json"),
            query_factory=query,
        )

    @staticmethod
    def _query_map(mapping: dict[str, list[str]]):
        def query(provider: str) -> list[ModelOption]:
            if provider not in mapping:
                raise ValueError(f"不支持的 LLM 供应商：{provider}")
            return [
                ModelOption(id=model, provider=provider, model=model)
                for model in mapping[provider]
            ]

        return query

    def test_default_refresh_providers_come_from_catalog(self):
        switch = self.make()
        # CATALOG 里的 provider 出现顺序：deepseek、deepseek、nvidia。
        self.assertEqual(switch.refresh_providers(), ["deepseek", "nvidia"])

    def test_refresh_merges_and_dedupes(self):
        switch = self.make(
            query=self._query_map(
                {
                    "deepseek": ["deepseek-v4-flash", "deepseek-v4-new"],
                    "nvidia": ["meta/muse-glimmer-30b", "nvidia/llama-4"],
                }
            )
        )
        report = switch.refresh()
        # added/removed 度量「发现集」的增减（不是与 config 的去重——那由下面
        # 的 ids 计数断言覆盖）：首次刷新前发现集为空，两个都算新增。
        self.assertEqual(
            report["deepseek"], {"ok": True, "count": 2, "added": 2, "removed": 0}
        )
        ids = [o.id for o in switch.options()]
        # config 条目全在；同 (provider, model) 的发现项被去重（不再造一条）。
        self.assertEqual(ids, ["flash", "pro", "muse", "deepseek-v4-new", "nvidia/llama-4"])
        # flash（config 手写条目）覆盖模型 deepseek-v4-flash，发现集里那条
        # 同模型条目不重复入列。
        self.assertEqual(
            [o.model for o in switch.options()].count("deepseek-v4-flash"), 1
        )
        # 发现集落盘。
        persisted = json.loads(
            self.state_file("discovered.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            persisted["providers"]["deepseek"],
            ["deepseek-v4-flash", "deepseek-v4-new"],
        )

    def test_refresh_replaces_previous_discovery(self):
        state = self.state_file("discovered.json")
        switch = self.make(
            query=self._query_map({"deepseek": ["m1", "m2"], "nvidia": ["n1"]})
        )
        switch.refresh(["deepseek"])
        self.assertIn("m2", [o.id for o in switch.options()])
        # 同一 provider 再查一次：整个替换（m2 从回应里消失 → 从可选项里消失）。
        switch2 = self.make(
            query=self._query_map({"deepseek": ["m1"], "nvidia": ["n1"]})
        )
        switch2._discovered_path = state
        switch2._discovered = switch2._load_discovered()
        switch2.refresh(["deepseek"])
        ids = [o.id for o in switch2.options()]
        self.assertIn("m1", ids)
        self.assertNotIn("m2", ids)

    def test_failed_provider_keeps_previous_discovery(self):
        switch = self.make(query=self._query_map({"deepseek": ["m1", "m2"]}))
        switch.refresh(["deepseek"])

        def failing(provider: str) -> list[ModelOption]:
            raise RuntimeError("网络不通")

        switch._query_factory = failing
        report = switch.refresh(["deepseek"])
        self.assertFalse(report["deepseek"]["ok"])
        self.assertIn("网络不通", report["deepseek"]["error"])
        self.assertEqual(report["deepseek"]["kept"], 2)
        # 旧发现保留：可选项与盘上文件都不变。
        self.assertIn("m2", [o.id for o in switch.options()])
        persisted = json.loads(
            self.state_file("discovered.json").read_text(encoding="utf-8")
        )
        self.assertEqual(persisted["providers"]["deepseek"], ["m1", "m2"])

    def test_all_failure_does_not_rewrite_file(self):
        discovered = self.state_file("discovered.json")

        def failing(provider: str) -> list[ModelOption]:
            raise RuntimeError("nope")

        switch = self.make(query=failing)
        switch.refresh(["deepseek"])
        self.assertFalse(discovered.exists())

    def test_discoveries_survive_new_instance(self):
        state = self.state_file("discovered.json")
        first = self.make(query=self._query_map({"nvidia": ["n1", "n2"]}))
        first.refresh(["nvidia"])
        second = self.make()
        second._discovered_path = state
        second._discovered = second._load_discovered()
        self.assertIn("n2", [o.id for o in second.options()])

    def test_corrupt_discovered_file_is_ignored(self):
        state = self.state_file("discovered.json")
        state.write_text("{broken", encoding="utf-8")
        switch = self.make()
        switch._discovered_path = state
        switch._discovered = switch._load_discovered()
        self.assertEqual([o.id for o in switch.options()], ["flash", "pro", "muse"])

    def test_refresh_without_factory_raises(self):
        switch = self.make()
        with self.assertRaises(RuntimeError):
            switch.refresh()

    def test_snapshot_reports_discovered_count(self):
        switch = self.make(
            query=self._query_map({"deepseek": ["deepseek-v4-new"]})
        )
        switch.refresh(["deepseek"])
        snapshot = switch.snapshot()
        self.assertEqual(snapshot["discovered_count"], 1)
        self.assertEqual(snapshot["refresh_providers"], ["deepseek", "nvidia"])


if __name__ == "__main__":
    unittest.main()
