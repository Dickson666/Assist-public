"""公开默认配置与死配置守卫测试：模板 / 回退 / 文档一致性 / 可读失败。

公开整理前的自查指出：
受跟踪的 `config.json` 其实是**本机工作配置**（`test_mode=true`、私有 provider、
指向已删除语音批处理的路径），陌生人克隆后第一步就撞上这些。修法固化成下面几条
可执行的守卫：

1. **公开模板是唯一可预期来源**：`config.example.json` 必须能被 `load_config`
   直接吃下，且是**正式模式**（`test_mode=false`）、语音默认关闭、provider 是
   公开可得的 deepseek；
2. **`config.json` 缺失 → 自动回退到模板**（新克隆里没有 `config.json`），
   两个都缺时抛 `ConfigFileNotFoundError` 并给出"复制模板"这一步；
3. **配置项文档覆盖模板**：模板的每个顶层键都必须在 `docs/config-reference.md`
   里有逐项说明，漏写会被 `ConfigDocCoverageTest` 拦住；README 只负责指向模板与参考文档；
4. **缺 key 可读**：缺凭据时 `chat.py` 退出码 1 + 一行说明（不是请求期堆栈），
   `missing_credentials` / `credential_hint` 是这条行为的单一实现；
5. **`tools/preflight.py` 能在一张表里说清状态**（模板 / 凭据 / test_mode / 语音）；
6. **配置里点名的工具必须真的注册着**：`DeadToolNameTest` 把"看不见的死键"
   （曾出现 `require_confirmation_tools: ["command_danger"]`，指向一个已合并掉的工具，
   写了不生效也没有任何提示）钉在测试里——`tool_policy` 的三个名单、每个 agent 模式的
   同名名单、以及 `agent.verification.tool_names`，都必须是真实注册表的子集
   （验收用例名 `test_config_no_dead_tool_names`，另含一条"注入假名字必须被抓"的自检）。

注意：本文件里凡是"跑真实入口"的用例都用**临时目录 + 显式清空环境变量**，
不依赖本机 `.env`，也不花真钱（`network=False`，不会调用模型）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from config import (
    EXAMPLE_CONFIG_FILENAME,
    ConfigFileNotFoundError,
    credential_hint,
    load_config,
    missing_credentials,
    provider_api_key_env,
    resolve_config_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = REPO_ROOT / EXAMPLE_CONFIG_FILENAME
README_PATH = REPO_ROOT / "README.md"
# 配置项的逐项说明只写在这一份文档里（README 只放指路，不重复配置表）。
CONFIG_DOC_PATH = REPO_ROOT / "docs" / "config-reference.md"

# 环境里所有 provider 的 key：跨环境变量名统一清掉，避免用例依赖本机 .env。
_KEY_ENVS = ("DEEPSEEK_API_KEY", "NVIDIA_API_KEY", "OPENAI_API_KEY")


def _clean_env() -> dict[str, str]:
    """去掉所有 provider key 的环境拷贝（给子进程与 in-process 用）。"""
    return {k: v for k, v in os.environ.items() if k not in _KEY_ENVS}


def _write_example(temp_dir: str) -> Path:
    """把仓库的公开模板复制进临时目录（模拟"全新克隆只有模板"）。"""
    target = Path(temp_dir) / EXAMPLE_CONFIG_FILENAME
    target.write_text(EXAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return target


class ExampleConfigTest(unittest.TestCase):
    """公开模板本身必须是"陌生人能直接用"的那份配置。"""

    def setUp(self):
        self.config = load_config(str(EXAMPLE_PATH))

    def test_template_is_formal_mode_not_test_mode(self):
        """验收点之一：会话 id 不带 -test、/memory add 可写 ⇒ test_mode=false。"""
        self.assertFalse(self.config.runtime.test_mode)
        # test_mode=false 的第二重含义：记忆与备忘用正式库而不是隔离库。
        self.assertEqual(
            self.config.memory.important_memory_path,
            "data/important_memories.sqlite",
        )
        self.assertEqual(self.config.notes.path, "data/notes.sqlite")

    def test_template_enables_memory_maintenance_by_default(self):
        """记忆维护与人格更新默认开（刻意关闭须在 README 写明原因，这里就是那条守卫）。"""
        self.assertTrue(self.config.memory.maintenance_enabled)
        self.assertTrue(self.config.memory.persona_update_enabled)

    def test_template_voice_is_off(self):
        """语音运行时（SenseVoice / Kokoro）不随仓库发布 ⇒ 模板默认关闭。"""
        self.assertFalse(self.config.voice.enabled)

    def test_template_defaults_to_publicly_obtainable_provider(self):
        """默认 provider 必须是"公开申请一个 key 就能用"的那家（deepseek）。"""
        self.assertEqual(self.config.llm_provider, "deepseek")
        self.assertEqual(self.config.utility_llm_provider, "deepseek")
        self.assertTrue(self.config.llm_model)
        self.assertEqual(self.config.utility_llm_model, self.config.llm_model)

    def test_template_keeps_conservative_permission_defaults(self):
        """auto_allow_permissions 不含 destructive（破坏性动作一律要人工确认）。"""
        self.assertNotIn(
            "destructive", self.config.tool_policy.auto_allow_permissions
        )

    def test_template_has_no_dead_top_level_sections(self):
        """模板里不留已经没有实现对应的段（mediator 已废弃）。"""
        data = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        self.assertNotIn("mediator", data)
        self.assertNotIn(
            "require_confirmation_tools", data.get("tool_policy", {})
        )

    def test_reasoning_defaults_do_not_force_a_long_first_turn(self):
        """reasoning 用 provider_default（不强制开思考），避免首轮长等。"""
        self.assertEqual(self.config.reasoning.mode, "provider_default")
        self.assertIsNone(self.config.reasoning.effort)

    def test_model_catalog_default_points_at_a_catalog_entry(self):
        """`models.default` 必须是目录里存在的 id（否则 GUI 一启动就退回/报错）。"""
        catalog_ids = [option.id for option in self.config.models.catalog]
        self.assertTrue(catalog_ids, "公开模板的 models.catalog 不该是空的")
        self.assertIn(self.config.models.default, catalog_ids)

    def test_model_catalog_providers_are_supported(self):
        """目录条目的 provider 必须是 `create_llm` 支持的那三个之一。"""
        for option in self.config.models.catalog:
            self.assertIn(option.provider.lower(), {"deepseek", "chatgpt", "nvidia"})
            self.assertTrue(option.model.strip())

    def test_model_catalog_has_no_known_dead_ids(self):
        """2026-11-27 实测已不可用的 id 不许回到公开模板（只留公开可调用的）。

        - `meta/muse-glimmer-30b`：NIM 返回 HTTP 410，EOL 于 2026-11-24；
        - `nvidia/nemotron-3-super-120b-a12b`、`meta/llama-3.3-70b-instruct`、
          `qwen/qwen2.5-coder-32b-instruct`：都不在 NIM `/models` 在列列表里。
        """
        models = {option.model for option in self.config.models.catalog}
        for dead in (
            "meta/muse-glimmer-30b",
            "nvidia/nemotron-3-super-120b-a12b",
            "meta/llama-3.3-70b-instruct",
            "qwen/qwen2.5-coder-32b-instruct",
        ):
            self.assertNotIn(dead, models)
        # 顶层默认模型也必须不是那个 EOL 的
        self.assertNotEqual(self.config.llm_model, "meta/muse-glimmer-30b")


# tool_policy 里"点名工具"的三个名单；`auto_allow_permissions` 按档位（不是工具名）配。
_TOOL_POLICY_NAME_KEYS = (
    "auto_allow_tools",
    "auto_deny_tools",
    "require_confirmation_tools",
)

# `auto_allow_permissions` 的合法档位（`agent/permissions.py` 的三态分级 + `destructive`）。
_PERMISSION_LEVELS = ("read_only", "local_write", "external_call", "destructive")


def _registered_tool_names() -> set[str]:
    """真实注册表：`build_default_registry()` + 入口统一追加的备忘 / 记忆工具。

    store 用 `:memory:` —— 这里只校验工具名，不碰任何磁盘库，也不产生临时文件
    （受限沙箱里临时文件的清理本来就会报 `PermissionError`，没必要自找麻烦）。
    """
    from agent_tools import (
        build_default_registry,
        register_memory_tools,
        register_note_tools,
    )
    from memory import ImportantMemoryStore
    from memory.notes import NoteStore

    registry = build_default_registry()
    register_note_tools(registry, NoteStore(":memory:"))
    register_memory_tools(registry, ImportantMemoryStore(":memory:"))
    return {str(tool.name) for tool in registry.list()}


def _config_tool_name_references(data: dict) -> list[tuple[str, str]]:
    """配置里所有"点名工具"的位置 → `[(位置, 工具名)]`，供死键断言逐条比对。"""
    references: list[tuple[str, str]] = []

    def collect(prefix: str, policy: object) -> None:
        if not isinstance(policy, dict):
            return
        for key in _TOOL_POLICY_NAME_KEYS:
            for name in policy.get(key) or []:
                references.append((f"{prefix}.{key}", str(name)))

    collect("tool_policy", data.get("tool_policy"))
    for mode_name, mode in ((data.get("agent_modes") or {}).get("modes") or {}).items():
        if not isinstance(mode, dict):
            continue
        for name in mode.get("tool_names") or []:
            references.append(
                (f"agent_modes.modes.{mode_name}.tool_names", str(name))
            )
        collect(f"agent_modes.modes.{mode_name}.tool_policy", mode.get("tool_policy"))
    for name in ((data.get("agent") or {}).get("verification") or {}).get(
        "tool_names"
    ) or []:
        references.append(("agent.verification.tool_names", str(name)))
    return references


class DeadToolNameTest(unittest.TestCase):
    """死键防线：配置里点名的工具必须真的注册着。

    公开整理前的自查坐实过一条"看不见的死键"：`require_confirmation_tools` 里写着
    `command_danger`，而该工具早已与 `command_run` 等合并成单一 `command`
    （`agent_tools/command_tools.py`）——写了不生效，也没有任何提示。破坏性确认
    本来就不靠这份名单（走 `agent/permissions.py::permission_for` 的分级触发），
    所以当时没有安全后果，但"死键"本身会让读配置的人得出错误结论。
    """

    @classmethod
    def setUpClass(cls):
        cls.known = _registered_tool_names()
        cls.example = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        cls.local_path = REPO_ROOT / "config.json"

    def _assert_no_dead_names(self, data: dict, label: str) -> None:
        dead = [
            f"{where} → {name}"
            for where, name in _config_tool_name_references(data)
            if name not in self.known
        ]
        self.assertEqual(
            dead,
            [],
            f"{label} 里点名的工具不在注册表里（写了不生效的死键）：{dead}",
        )

    def test_config_no_dead_tool_names(self):
        """验收点：公开模板点名的工具全部存在于真实注册表。"""
        self._assert_no_dead_names(self.example, "config.example.json")

    def test_merged_away_command_tools_are_not_named(self):
        """`command_read / command_write / command_run / command_danger` 已合并为 `command`。"""
        names = {name for _, name in _config_tool_name_references(self.example)}
        for dead in (
            "command_read",
            "command_write",
            "command_run",
            "command_danger",
        ):
            self.assertNotIn(dead, names)

    def test_example_config_permission_levels_are_valid(self):
        """`auto_allow_permissions` 只能写四个档位（写错档位名同样是死配置）。"""
        policies = [self.example.get("tool_policy")]
        for mode in ((self.example.get("agent_modes") or {}).get("modes") or {}).values():
            if isinstance(mode, dict):
                policies.append(mode.get("tool_policy"))
        for policy in policies:
            if not isinstance(policy, dict):
                continue
            for level in policy.get("auto_allow_permissions") or []:
                self.assertIn(level, _PERMISSION_LEVELS)

    def test_guard_catches_an_injected_dead_name(self):
        """守卫自身的有效性：塞一个不存在的工具名必须被抓住（否则上面几条是空转）。"""
        data = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        data.setdefault("tool_policy", {})["require_confirmation_tools"] = [
            "no_such_tool"
        ]
        with self.assertRaises(AssertionError):
            self._assert_no_dead_names(data, "注入的死键")

    def test_local_config_has_no_dead_tool_names(self):
        """本机 `config.json`（不进库）同样不许点死键——它仍是可被抄走的样例。"""
        if not self.local_path.exists():
            self.skipTest("本机没有 config.json（新克隆只有模板，属正常）")
        data = json.loads(self.local_path.read_text(encoding="utf-8"))
        self._assert_no_dead_names(data, "config.json")


class ConfigFallbackTest(unittest.TestCase):
    """`config.json` 不进库之后的回退链（新克隆只有模板）。"""

    def test_falls_back_to_example_when_config_json_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            example = _write_example(temp_dir)
            missing_config = str(Path(temp_dir) / "config.json")
            # 回退链本身
            self.assertEqual(resolve_config_path(missing_config), str(example))
            # 并且真的能吃下：读到的就是模板那份正式配置
            config = load_config(missing_config)
            self.assertEqual(Path(config.config_path), example)
            self.assertFalse(config.runtime.test_mode)

    def test_local_config_wins_over_example_when_present(self):
        """本机有 config.json 时不许被模板抢占（否则本机改动全部失效）。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            _write_example(temp_dir)
            local = Path(temp_dir) / "config.json"
            local.write_text(
                json.dumps(
                    {
                        "llm_provider": "deepseek",
                        "llm_model": "local-model",
                        "runtime": {"test_mode": True},
                    }
                ),
                encoding="utf-8",
            )
            config = load_config(str(local))
            self.assertEqual(str(local), config.config_path)
            self.assertEqual(config.llm_model, "local-model")

    def test_missing_config_and_example_raises_readable_error(self):
        """两个都缺：报错必须写清"复制模板"这一步，而不是裸的 FileNotFoundError。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            target = str(Path(temp_dir) / "config.json")
            with self.assertRaises(ConfigFileNotFoundError) as ctx:
                load_config(target)
            message = str(ctx.exception)
            self.assertIn(EXAMPLE_CONFIG_FILENAME, message)
            self.assertIn("config.json", message)
            self.assertIn("preflight", message)
            # 仍然是 FileNotFoundError 的子类：旧的捕获方不会被破坏。
            self.assertIsInstance(ctx.exception, FileNotFoundError)


class CredentialHintTest(unittest.TestCase):
    """缺 key 的可读失败（可读报错而非堆栈）。"""

    def setUp(self):
        self.config = load_config(str(EXAMPLE_PATH))

    def test_provider_key_env_mapping(self):
        self.assertEqual(provider_api_key_env("deepseek"), "DEEPSEEK_API_KEY")
        self.assertEqual(provider_api_key_env("NVIDIA"), "NVIDIA_API_KEY")
        self.assertEqual(provider_api_key_env("chatgpt"), "OPENAI_API_KEY")
        # 未知 provider 交给 create_llm 报错，这里只返回 None（不抛）。
        self.assertIsNone(provider_api_key_env("no-such-provider"))

    def test_missing_credentials_lists_env_names_when_absent(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                missing_credentials(self.config), ["DEEPSEEK_API_KEY"]
            )

    def test_missing_credentials_treats_blank_as_missing(self):
        """`.env` 里写了 `DEEPSEEK_API_KEY=` 也算没配。"""
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "   "}, clear=True):
            self.assertEqual(
                missing_credentials(self.config), ["DEEPSEEK_API_KEY"]
            )

    def test_missing_credentials_empty_when_key_present(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "x"}, clear=True):
            self.assertEqual(missing_credentials(self.config), [])

    def test_missing_credentials_dedupes_primary_and_utility(self):
        """primary 与 utility 用同一家 provider 时只报一次。"""
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(len(missing_credentials(self.config)), 1)

    def test_hint_names_the_env_var_and_how_to_set_it(self):
        hint = credential_hint(self.config, ["DEEPSEEK_API_KEY"])
        self.assertIn("DEEPSEEK_API_KEY", hint)
        self.assertIn(".env", hint)
        self.assertIn("preflight", hint)
        # 用模板时不额外唠叨复制的事（config_path 是模板才提示）。
        self.assertIn(EXAMPLE_CONFIG_FILENAME, hint)


class ChatStartupReadableFailureTest(unittest.TestCase):
    """`python chat.py` 在缺 key / 缺配置时给一行提示并退出码 1。"""

    def _run_chat(self, temp_dir: str, env: dict[str, str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(REPO_ROOT / "chat.py")],
            cwd=temp_dir,
            input="/quit\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            env=env,
            check=False,
        )

    def test_missing_key_prints_hint_and_exits_one(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _write_example(temp_dir)
            completed = self._run_chat(temp_dir, _clean_env())
            self.assertEqual(completed.returncode, 1, completed.stderr)
            self.assertIn("DEEPSEEK_API_KEY", completed.stderr)
            # 关键：不是请求期堆栈
            self.assertNotIn("Traceback", completed.stderr)

    def test_missing_config_and_template_prints_hint_and_exits_one(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            completed = self._run_chat(temp_dir, _clean_env())
            self.assertEqual(completed.returncode, 1, completed.stderr)
            self.assertIn(EXAMPLE_CONFIG_FILENAME, completed.stderr)
            self.assertNotIn("Traceback", completed.stderr)


class ConfigDocCoverageTest(unittest.TestCase):
    """配置项的逐项说明只有一份（`docs/config-reference.md`），模板的每个顶层键都要在它里面。"""

    @classmethod
    def setUpClass(cls):
        cls.config_doc = CONFIG_DOC_PATH.read_text(encoding="utf-8")
        cls.readme = README_PATH.read_text(encoding="utf-8")
        cls.template_keys = [
            key
            for key in json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
            # 下划线开头的是说明性键（`_comment`）：load_config 忽略它，文档也不列。
            if not key.startswith("_")
        ]

    def test_every_template_key_is_documented(self):
        missing = [
            key for key in self.template_keys if f"`{key}`" not in self.config_doc
        ]
        self.assertEqual(
            [],
            missing,
            "config.example.json 的顶层键在 docs/config-reference.md 里没有说明："
            f"{missing}",
        )

    def test_readme_points_at_config_sources(self):
        """README 负责指路：模板名、配置参考文档与自检入口都要出现。"""
        self.assertIn(EXAMPLE_CONFIG_FILENAME, self.readme)
        self.assertIn("docs/config-reference.md", self.readme)
        self.assertIn("tools/preflight.py", self.readme)

    def test_readme_does_not_duplicate_the_config_table(self):
        """配置表不该在 README 里再写一遍（两份表格必然漂移），只在配置参考里维护。"""
        self.assertNotIn("<!-- config-table", self.readme)
        self.assertNotIn("| `llm_provider` |", self.readme)


class PreflightTest(unittest.TestCase):
    """`tools/preflight.py`：一张表说清配置 / 凭据 / test_mode / 语音。"""

    def _run(self, temp_dir: str, env: dict[str, str]) -> tuple[int, list[str]]:
        """在给定环境里跑自检，返回 (退出码, 打印出的行)。

        `run_checks` 读 `os.environ` 并把 `.env` 灌进去，因此清干净环境后
        它只看得到本用例显式给的那几个变量。
        """
        from tools.preflight import run_checks

        lines: list[str] = []
        with mock.patch.dict(os.environ, env, clear=True):
            code = run_checks(
                network=False,
                printer=lines.append,
                config_path=str(Path(temp_dir) / "config.json"),
                project_root=Path(temp_dir),
            )
        return code, lines

    def test_template_without_key_reports_failure_and_hint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _write_example(temp_dir)
            code, lines = self._run(temp_dir, {})
            output = "\n".join(lines)
            self.assertEqual(code, 1)
            self.assertIn("FAIL", output)
            self.assertIn("DEEPSEEK_API_KEY", output)
            # 用的是模板 → 提醒复制一份
            self.assertIn(EXAMPLE_CONFIG_FILENAME, output)
            # 模板的 test_mode 是关的：表里应显示"关（正式模式）"而不是那条 WARN
            self.assertIn("关（正式模式）", output)

    def test_template_with_key_passes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _write_example(temp_dir)
            code, lines = self._run(temp_dir, {"DEEPSEEK_API_KEY": "test-key"})
            output = "\n".join(lines)
            self.assertEqual(code, 0, output)
            self.assertIn("DEEPSEEK_API_KEY", output)
            # 只有跳过模型调用那一条 WARN（--no-network 等价），没有 FAIL
            self.assertNotIn("FAIL", output)

    def test_missing_config_reports_readable_row(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            code, lines = self._run(temp_dir, {})
            output = "\n".join(lines)
            self.assertEqual(code, 1)
            self.assertIn(EXAMPLE_CONFIG_FILENAME, output)
            self.assertNotIn("Traceback", output)

    def test_table_has_expected_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _write_example(temp_dir)
            _, lines = self._run(temp_dir, {"DEEPSEEK_API_KEY": "test-key"})
            output = "\n".join(lines)
            for expected in (
                "Python 解释器",
                ".env",
                "配置文件",
                "模型凭据",
                "默认模型",
                "runtime.test_mode",
                "语音通道",
            ):
                self.assertIn(expected, output)

    def test_secret_values_are_never_printed(self):
        """自检会看到 key，但绝不能把它打在表里（贴 issue 时不留证据）。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            _write_example(temp_dir)
            secret = "sk-this-must-not-be-printed-1234567890"
            _, lines = self._run(temp_dir, {"DEEPSEEK_API_KEY": secret})
            output = "\n".join(lines)
            self.assertNotIn(secret, output)


if __name__ == "__main__":
    unittest.main()
