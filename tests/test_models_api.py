"""模型切换路由（`/api/models`）的 HTTP 映射测试。

与 test_ws_assistant_delta 同样的守卫：webapp 依赖（fastapi）未安装时整类跳过。
路由处理函数是纯函数形状（request → service），用 SimpleNamespace 假 app 即可，
不需要真起服务（端到端另有人工冒烟：起 uvicorn + urllib 打 /api/models）。
"""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from fastapi import HTTPException

try:
    from webapp.backend.app.main import app
    from webapp.backend.app.models import (
        ModelRefresh,
        ModelSelect,
        list_models,
        refresh_models,
        select_model,
    )

    _API_IMPORTABLE = True
except ImportError:  # fastapi 未安装等环境差异
    _API_IMPORTABLE = False


class StubSwitchService:
    """只实现路由层会碰的方法；未知 id 抛 KeyError（与真服务同契约）。"""

    def __init__(self) -> None:
        self.selected: list[str] = []
        self.refreshed_with: list[list[str] | None] = []
        self.snapshot = {
            "current": "flash",
            "default": "flash",
            "options": [
                {
                    "id": "flash",
                    "label": "Flash",
                    "provider": "deepseek",
                    "model": "m",
                    "description": "",
                }
            ],
        }

    def models_snapshot(self) -> dict:
        return self.snapshot

    def select_model(self, model_id: str) -> dict:
        self.selected.append(model_id)
        if model_id != "flash":
            raise KeyError(f"未知模型 id：{model_id}（可选：flash）")
        return self.snapshot

    def refresh_models(self, providers: list[str] | None = None) -> dict:
        self.refreshed_with.append(providers)
        return {
            "snapshot": self.snapshot,
            "refresh": {"deepseek": {"ok": True, "count": 2, "added": 1, "removed": 0}},
        }


@unittest.skipUnless(_API_IMPORTABLE, "webapp 依赖（fastapi）未安装，跳过")
class ModelsApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = StubSwitchService()
        app.state.agent_service = self.service
        self.request = SimpleNamespace(app=app)

    def test_list_returns_snapshot(self):
        result = asyncio.run(list_models(self.request))
        self.assertEqual(result["current"], "flash")
        self.assertEqual(len(result["options"]), 1)

    def test_select_success_returns_new_snapshot(self):
        result = asyncio.run(
            select_model(ModelSelect(model_id="flash"), self.request)
        )
        self.assertEqual(result["current"], "flash")
        self.assertEqual(self.service.selected, ["flash"])

    def test_select_trims_whitespace(self):
        asyncio.run(select_model(ModelSelect(model_id=" flash "), self.request))
        self.assertEqual(self.service.selected, ["flash"])

    def test_select_unknown_id_maps_to_400(self):
        with self.assertRaises(HTTPException) as caught:
            asyncio.run(select_model(ModelSelect(model_id="ghost"), self.request))
        self.assertEqual(caught.exception.status_code, 400)
        self.assertIn("ghost", caught.exception.detail)

    def test_refresh_passes_providers_and_returns_report(self):
        result = asyncio.run(
            refresh_models(ModelRefresh(providers=["deepseek"]), self.request)
        )
        self.assertEqual(result["refresh"]["deepseek"]["count"], 2)
        self.assertEqual(result["snapshot"]["current"], "flash")
        self.assertEqual(self.service.refreshed_with, [["deepseek"]])

    def test_refresh_without_providers_passes_none(self):
        asyncio.run(refresh_models(ModelRefresh(), self.request))
        self.assertEqual(self.service.refreshed_with, [None])


if __name__ == "__main__":
    unittest.main()
