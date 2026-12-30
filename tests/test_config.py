import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config import (
    RuntimeConfig,
    coerce_config_bool,
    create_llm,
    expand_config_path,
    load_config,
    resolve_python_command,
)


class CoerceConfigBoolTest(unittest.TestCase):
    """`coerce_config_bool`：宽松但**不把显式 false 读成 true**（本仓库最不想读反的方向）。"""

    def test_recognises_common_spellings(self):
        for value in (True, "true", "TRUE", "1", "yes", "on", " On "):
            with self.subTest(value=value):
                self.assertTrue(coerce_config_bool(value, False))
        for value in (False, "false", "False", "0", "no", "off", " OFF "):
            with self.subTest(value=value):
                self.assertFalse(coerce_config_bool(value, True))

    def test_unrecognised_falls_back_to_default(self):
        for value in (None, "", "maybe", 2, [], {}):
            with self.subTest(value=value):
                self.assertTrue(coerce_config_bool(value, True))
                self.assertFalse(coerce_config_bool(value, False))

    def test_string_false_is_not_truthy(self):
        """回归护栏：`bool("false")` 是 True——这正是不能直接套 `bool()` 的原因。"""
        self.assertTrue(bool("false"))
        self.assertFalse(coerce_config_bool("false", True))


class ConfigStringBoolTest(unittest.TestCase):
    """加载期护栏：配置里的布尔统一按 `coerce_config_bool` 解析，不能套 `bool()`。

    回归对象（2026-11 修正）：`runtime.test_mode` / `agent.streaming_enabled` /
    `agent.verification.enabled` / `vision.*` / `voice.enabled` /
    `search.keyless_enabled` 曾直接用 `bool(...)`，而 JSON 里手写成带引号的
    `"false"` 非空即真——其中 `test_mode` 读反会让整条隔离语义（记忆库切换、
    会话 id `-test`、后台记忆维护关闭）**反向生效**。
    """

    def _load(self, overrides: dict):
        base = {
            "llm_provider": "deepseek",
            "llm_model": "deepseek-v4-flash",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps({**base, **overrides}),
                encoding="utf-8",
            )
            return load_config(str(config_path))

    def test_string_false_is_read_as_false(self):
        config = self._load(
            {
                "runtime": {"test_mode": "false"},
                "agent": {
                    "streaming_enabled": "false",
                    "verification": {"enabled": "false"},
                },
                "vision": {"enabled": "false", "use_files_api": "false"},
                "voice": {"enabled": "false"},
                "search": {"keyless_enabled": "false"},
            }
        )
        self.assertIs(config.runtime.test_mode, False)
        self.assertIs(config.agent.streaming_enabled, False)
        self.assertIs(config.verification.enabled, False)
        self.assertIs(config.vision.enabled, False)
        self.assertIs(config.vision.use_files_api, False)
        self.assertIs(config.voice.enabled, False)
        self.assertIs(config.search.keyless_enabled, False)

    def test_string_true_is_read_as_true(self):
        """反向也要成立：默认 False 的字段写 "true" 必须真的打开。"""
        config = self._load(
            {
                "runtime": {"test_mode": "true"},
                "agent": {
                    "streaming_enabled": "true",
                    "verification": {"enabled": "true"},
                },
                "vision": {"use_files_api": "true"},
                "voice": {"enabled": "true"},
            }
        )
        self.assertIs(config.runtime.test_mode, True)
        self.assertIs(config.agent.streaming_enabled, True)
        self.assertIs(config.verification.enabled, True)
        self.assertIs(config.vision.use_files_api, True)
        self.assertIs(config.voice.enabled, True)


class ConfigTest(unittest.TestCase):
    def test_load_config_reads_first_batch_sections(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "llm_provider": "deepseek",
                        "llm_model": "deepseek-v4-pro",
                        "utility_llm_provider": "deepseek",
                        "utility_llm_model": "deepseek-v4-flash",
                        "reasoning": {
                            "mode": "enabled",
                            "effort": "high",
                            "response_postprocess": "content_only",
                        },
                        "agent": {
                            "max_tool_steps": 4,
                            "max_same_tool_calls": 2,
                            "max_tool_result_chars": 9000,
                            "continuation_tool_steps": 3,
                        },
                        "skills": {
                            "roots": ["skills", "more-skills"],
                            "max_selected_skills": 2,
                            "disabled_skills": ["legacy"],
                            "priority": {"create-skill": 5},
                        },
                        "workspace": {
                            "root": ".",
                            "allowed_read_roots": ["."],
                            "allowed_write_roots": ["docs"],
                            "protected_paths": [".env"],
                            "protected_read_paths": [".env", "secrets"],
                            "protected_write_paths": [".env", "config.json"],
                        },
                        "logging": {
                            "trace_enabled": False,
                            "trace_path": "tmp/traces.jsonl",
                            "conversation_enabled": False,
                            "conversation_path": "tmp/conversations.jsonl",
                            "cost_enabled": False,
                            "cost_path": "tmp/costs.jsonl",
                            "progress_enabled": False,
                        },
                        "task": {
                            "state_path": "tmp/task_state.json",
                            "workspace_lock": False,
                        },
                        "runtime": {
                            "test_mode": True,
                            "python_command": "python3",
                        },
                        "memory": {
                            "important_memory_path": "tmp/important.sqlite",
                            "maintenance_enabled": False,
                            "persona_update_enabled": False,
                        },
                        "mediator": {
                            "enabled": True,
                            "preprocess": False,
                            "postprocess": True,
                            "provider": "deepseek",
                            "model": "deepseek-v4-flash",
                            "include_recent_messages": False,
                            "max_recent_messages": 2,
                            "include_persona_context": False,
                            "include_important_memory_context": True,
                            "include_agent_capability_summary": False,
                            "max_context_chars": 1200,
                        },
                        "retry": {
                            "max_json_repair_retries": 2,
                        },
                    }
                ),
                encoding="utf-8",
            )

            config = load_config(str(config_path))

        self.assertEqual(config.agent.max_tool_steps, 4)
        self.assertEqual(config.agent.continuation_tool_steps, 3)
        self.assertEqual(config.skills.roots, ["skills", "more-skills"])
        # 技能选择已下线（2026-09）：config.json 里残留的 max_selected_skills /
        # disabled_skills / priority 被忽略——SkillConfig 只保留 roots。
        self.assertFalse(hasattr(config.skills, "priority"))
        self.assertEqual(config.workspace.allowed_write_roots, ["docs"])
        self.assertEqual(config.workspace.protected_read_paths, [".env", "secrets"])
        self.assertEqual(
            config.workspace.protected_write_paths,
            [".env", "config.json"],
        )
        self.assertFalse(config.logging.trace_enabled)
        self.assertFalse(config.logging.conversation_enabled)
        self.assertEqual(config.logging.conversation_path, "tmp/conversations.jsonl")
        self.assertEqual(config.task.state_path, "tmp/task_state.json")
        # 工作区租约开关（默认 True，这里显式写 false 验证能读到）。
        self.assertFalse(config.task.workspace_lock)
        self.assertTrue(config.runtime.test_mode)
        self.assertEqual(config.runtime.python_command, "python3")
        self.assertEqual(config.memory.important_memory_path, "tmp/important.sqlite")
        self.assertFalse(config.memory.maintenance_enabled)
        self.assertFalse(config.memory.persona_update_enabled)
        # mediator 已废弃（2026-09）：三个开关在解析层**恒定 False**，配置里写 true
        # 也不生效（上面的 fixture 故意写 enabled=true / postprocess=true 来验证这点）；
        # 其余输入预算字段仍照旧解析。
        self.assertFalse(config.mediator.enabled)
        self.assertFalse(config.mediator.preprocess)
        self.assertFalse(config.mediator.postprocess)
        self.assertEqual(config.mediator.provider, "deepseek")
        self.assertEqual(config.mediator.model, "deepseek-v4-flash")
        self.assertFalse(config.mediator.include_recent_messages)
        self.assertEqual(config.mediator.max_recent_messages, 2)
        self.assertFalse(config.mediator.include_persona_context)
        self.assertTrue(config.mediator.include_important_memory_context)
        self.assertFalse(config.mediator.include_agent_capability_summary)
        self.assertEqual(config.mediator.max_context_chars, 1200)
        self.assertEqual(config.retry.max_json_repair_retries, 2)
        self.assertEqual(config.reasoning.mode, "enabled")
        self.assertEqual(config.reasoning.effort, "high")
        self.assertEqual(config.reasoning.response_postprocess, "content_only")

    def test_test_mode_defaults_isolate_memory_and_skip_maintenance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "llm_provider": "deepseek",
                        "llm_model": "deepseek-v4-pro",
                        "runtime": {"test_mode": True},
                    }
                ),
                encoding="utf-8",
            )

            config = load_config(str(config_path))

        self.assertTrue(config.runtime.test_mode)
        self.assertEqual(
            config.memory.important_memory_path,
            "data/test_important_memories.sqlite",
        )
        self.assertFalse(config.memory.maintenance_enabled)
        self.assertFalse(config.memory.persona_update_enabled)
        self.assertEqual(config.reasoning.mode, "disabled")
        self.assertIsNone(config.reasoning.effort)
        self.assertEqual(config.reasoning.response_postprocess, "strip_inline_thinking")

    def test_notes_path_defaults_follow_test_mode(self):
        """notes.path 缺段 = 默认路径；test_mode 默认切隔离库（与重要记忆库同策略）。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"

            config_path.write_text(
                json.dumps(
                    {
                        "llm_provider": "deepseek",
                        "llm_model": "deepseek-v4-pro",
                        "runtime": {"test_mode": True},
                    }
                ),
                encoding="utf-8",
            )
            config = load_config(str(config_path))
            self.assertEqual(config.notes.path, "data/test_notes.sqlite")

            config_path.write_text(
                json.dumps(
                    {
                        "llm_provider": "deepseek",
                        "llm_model": "deepseek-v4-pro",
                        "runtime": {"test_mode": False},
                    }
                ),
                encoding="utf-8",
            )
            config = load_config(str(config_path))
            self.assertEqual(config.notes.path, "data/notes.sqlite")

    def test_notes_path_custom_value_is_expanded(self):
        payload = {
            "llm_provider": "deepseek",
            "llm_model": "m",
            "notes": {"path": "$DSH_TEST_ROOT/notes.sqlite"},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch.dict(os.environ, {"DSH_TEST_ROOT": "E:/root"}, clear=False):
                config = load_config(str(path))

        self.assertEqual(config.notes.path, "E:/root/notes.sqlite")


class CrossPlatformConfigTest(unittest.TestCase):
    """跨平台适配：配置路径展开 + Python 解释器解析（Windows/macOS 共用一份配置）。"""

    def test_expand_config_path_supports_home_and_env(self):
        with patch.dict(os.environ, {"DSH_TEST_PROJ": "D:/proj"}, clear=False):
            self.assertEqual(expand_config_path("$DSH_TEST_PROJ/data"), "D:/proj/data")
            self.assertEqual(expand_config_path("${DSH_TEST_PROJ}/logs"), "D:/proj/logs")
        self.assertEqual(expand_config_path("~/.agent"), os.path.expanduser("~/.agent"))

    def test_expand_config_path_leaves_unknown_and_relative_values_alone(self):
        self.assertEqual(expand_config_path("$DSH_NOT_SET/x"), "$DSH_NOT_SET/x")
        self.assertEqual(expand_config_path("data/sessions"), "data/sessions")
        self.assertEqual(expand_config_path(""), "")

    def test_load_config_expands_paths(self):
        payload = {
            "llm_provider": "deepseek",
            "llm_model": "m",
            "workspace": {"root": "$DSH_TEST_ROOT/proj"},
            "logging": {"session_log_dir": "${DSH_TEST_ROOT}/sessions"},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch.dict(os.environ, {"DSH_TEST_ROOT": "E:/root"}, clear=False):
                config = load_config(str(path))

        self.assertEqual(config.workspace.root, "E:/root/proj")
        self.assertEqual(config.logging.session_log_dir, "E:/root/sessions")

    def test_resolve_python_command_keeps_existing_interpreter(self):
        config = RuntimeConfig(test_mode=False, python_command=sys.executable)

        self.assertEqual(resolve_python_command(config), os.path.abspath(sys.executable))

    def test_resolve_python_command_falls_back_when_unusable(self):
        """配置值不可用（Windows 的 Store 占位符 / 不存在的命令）时回退到可用解释器。"""
        config = RuntimeConfig(test_mode=False, python_command="python3")

        with patch("config.shutil.which", return_value=None):
            resolved = resolve_python_command(config)

        self.assertTrue(Path(resolved).exists())
        self.assertNotIn("windowsapps", resolved.replace("/", "\\").lower())


class ModelsSectionTest(unittest.TestCase):
    """`models` 段：GUI 模型切换的目录解析（见 model_switch.py）。

    契约：解析从紧（id 空 / 重复、provider 未知、default 指向目录外都启动即
    报错），但**整段缺失是合法的**（空目录 = 不提供切换，隐式条目由
    `ModelSwitch` 合成，向后兼容）。
    """

    def _load(self, payload: dict):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "llm_provider": "deepseek",
                        "llm_model": "deepseek-v4-flash",
                        **payload,
                    }
                ),
                encoding="utf-8",
            )
            return load_config(str(path))

    def test_catalog_parsed_with_normalization(self):
        config = self._load(
            {
                "models": {
                    "default": "muse",
                    "catalog": [
                        {"id": "flash", "provider": "DeepSeek", "model": "m-flash"},
                        {
                            "id": "muse",
                            "provider": "nvidia",
                            "model": "meta/muse-glimmer-30b",
                            "label": "Muse",
                            "description": "NIM",
                        },
                    ],
                }
            }
        )
        entries = config.models.catalog
        self.assertEqual([e.id for e in entries], ["flash", "muse"])
        self.assertEqual(config.models.default, "muse")
        # provider 统一小写；label 缺省回落到 id。
        self.assertEqual(entries[0].provider, "deepseek")
        self.assertEqual(entries[0].label, "flash")
        self.assertEqual(entries[1].label, "Muse")
        self.assertEqual(entries[1].description, "NIM")

    def test_missing_section_means_no_catalog(self):
        config = self._load({})
        self.assertEqual(config.models.catalog, [])
        self.assertIsNone(config.models.default)

    def test_duplicate_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self._load(
                {
                    "models": {
                        "catalog": [
                            {"id": "a", "provider": "deepseek", "model": "m1"},
                            {"id": "a", "provider": "deepseek", "model": "m2"},
                        ]
                    }
                }
            )

    def test_unknown_provider_is_rejected(self):
        with self.assertRaises(ValueError):
            self._load(
                {
                    "models": {
                        "catalog": [{"id": "a", "provider": "openai", "model": "m1"}]
                    }
                }
            )

    def test_default_outside_catalog_is_rejected(self):
        with self.assertRaises(ValueError):
            self._load(
                {
                    "models": {
                        "default": "ghost",
                        "catalog": [{"id": "a", "provider": "deepseek", "model": "m1"}],
                    }
                }
            )


class CreateLlmOverrideTest(unittest.TestCase):
    """`create_llm` 的 provider/model 覆盖只对 primary 角色开放（GUI 切换）。"""

    def _config(self) -> object:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "llm_provider": "deepseek",
                        "llm_model": "deepseek-v4-flash",
                        "utility_llm_provider": "deepseek",
                        "utility_llm_model": "deepseek-v4-flash",
                    }
                ),
                encoding="utf-8",
            )
            return load_config(str(path))

    def test_primary_override_switches_client_type(self):
        config = self._config()
        from llm import DeepSeekLLM, NvidiaLLM

        default_client = create_llm(config, role="primary")
        overridden = create_llm(
            config, role="primary", provider="nvidia", model="meta/muse-glimmer-30b"
        )
        self.assertIsInstance(default_client, DeepSeekLLM)
        self.assertIsInstance(overridden, NvidiaLLM)
        self.assertEqual(overridden.model, "meta/muse-glimmer-30b")

    def test_non_primary_role_rejects_overrides(self):
        config = self._config()
        with self.assertRaises(ValueError):
            create_llm(config, role="utility", provider="nvidia")
        with self.assertRaises(ValueError):
            create_llm(config, role="vision", model="other")


if __name__ == "__main__":
    unittest.main()
