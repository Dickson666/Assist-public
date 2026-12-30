"""agent 模式机制（M1/M2）测试。

覆盖 AGENTS.md M1/M2 的验收面：
- config：`agent_modes` 段解析、缺段回退单模式、枚举与 default_mode 校验、
  模式级覆盖项（None = 继承）与 tool_policy 整段替换；
- 定义：模板路径解析（相对路径按仓库根）与缺省回退、仓库模式模板可加载
  （守住 config.json 与 prompt/ 模式模板、tool_names 与注册表之间的引用不漂移）、
  入口注入的工具协议适配器对所有模式统一生效；
- 工具子集：空名单 = 全量、子集筛选、未知工具名启动期报错；
- 边界包装：无模式边界逐字节透传人格边界；有则显式追加段；风格约定
  （`style_text`）空值透传人格正文、非空追加带标题段，且与边界互不串段；
- 前缀快照：按模式固化、冻结序列化跨构建稳定；
- 运行时产物（M2）：循环/权限/预算覆盖与继承语义、ModeRouter 切换与校验；
- harness：`HarnessSession(prompt_mode=...)` 透传到 PromptParts.mode（缺省保持
  "tool_call"），以及 `mode_name` 合并进 trace.config。
"""

import json
import tempfile
import unittest
from pathlib import Path

from agent_modes import (
    ModePersona,
    ModeRouter,
    build_mode_prefix_profile,
    build_mode_runtimes,
    build_mode_tool_specs,
    load_mode_definitions,
    mode_has_local_execution_tools,
)
from agent_tools import (
    build_default_registry,
    register_memory_tools,
    register_note_tools,
)
from config import (
    AgentModesConfig,
    ModeConfig,
    ToolPolicyConfig,
    load_config,
    resolve_config_path,
)
from harness.runner import AgentRunConfig
from harness.session import HarnessSession, TurnRequest
from llm import BaseLLM, LLMResponse
from memory import ImportantMemoryStore
from memory.notes import NoteStore
from persona import PersonaProfile
from prompt.loader import load_system_prompt, load_tool_use_prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
# 仓库受跟踪的配置：本机有 config.json（不进库）就用它，否则回退到公开模板
# config.example.json（见 config.resolve_config_path）。
REPO_CONFIG_PATH = Path(resolve_config_path(str(REPO_ROOT / "config.json")))


def _write_config(temp_dir: str, payload: dict) -> str:
    """把配置 dict 写进临时目录并返回路径（load_config 要求文件形态）。"""
    config_path = Path(temp_dir) / "config.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    return str(config_path)


def _minimal_config(extra: dict | None = None) -> dict:
    payload = {
        "llm_provider": "deepseek",
        "llm_model": "deepseek-v4-flash",
    }
    if extra:
        payload.update(extra)
    return payload


class AgentModesConfigTest(unittest.TestCase):
    """config.py 里 agent_modes 段的解析与校验。"""

    def test_missing_section_falls_back_to_single_default_mode(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_config(_write_config(temp_dir, _minimal_config()))
        self.assertEqual(config.agent_modes.default_mode, "default")
        self.assertEqual(list(config.agent_modes.modes), ["default"])
        # 空定义的每个覆盖项都是"继承"语义。
        default_mode = config.agent_modes.modes["default"]
        self.assertEqual(default_mode.system_prompt_path, "")
        self.assertIsNone(default_mode.tool_policy)
        self.assertEqual(default_mode.tool_names, [])
        self.assertEqual(default_mode.style_text, "")

    def test_modes_are_parsed_with_overrides(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_config(
                _write_config(
                    temp_dir,
                    _minimal_config(
                        {
                            "agent_modes": {
                                "default_mode": "custom",
                                "modes": {
                                    "default": {},
                                    "custom": {
                                        "system_prompt_path": "prompt/mode_custom_system.prompt",
                                        "boundary_text": "模式边界",
                                        "style_text": "回答不超过三句话",
                                        "tool_names": ["echo", "file_read"],
                                        "max_tool_steps": 3,
                                        "tool_policy": {
                                            "auto_allow_permissions": ["read_only"],
                                            "auto_allow_tools": ["echo"],
                                            "auto_deny_tools": ["command"],
                                            "require_confirmation_tools": ["file_write"],
                                        },
                                    },
                                },
                            }
                        }
                    ),
                )
            )
        modes = config.agent_modes.modes
        self.assertEqual(config.agent_modes.default_mode, "custom")
        # 插入序保持 config 里的书写顺序。
        self.assertEqual(list(modes), ["default", "custom"])
        custom = modes["custom"]
        self.assertEqual(custom.system_prompt_path, "prompt/mode_custom_system.prompt")
        self.assertEqual(custom.boundary_text, "模式边界")
        self.assertEqual(custom.style_text, "回答不超过三句话")
        self.assertEqual(custom.tool_names, ["echo", "file_read"])
        self.assertEqual(custom.max_tool_steps, 3)
        # tool_policy 是整段替换：四张名单都来自覆盖段，且全局默认不被合并进来。
        self.assertEqual(custom.tool_policy.auto_allow_permissions, ["read_only"])
        self.assertEqual(custom.tool_policy.auto_allow_tools, ["echo"])
        self.assertEqual(custom.tool_policy.auto_deny_tools, ["command"])
        self.assertEqual(
            custom.tool_policy.require_confirmation_tools, ["file_write"]
        )
        # 未覆盖的循环项保持"继承"（None）。
        self.assertIsNone(custom.max_same_tool_calls)
        self.assertIsNone(custom.max_prompt_characters)

    def test_invalid_builder_mode_fails_fast(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps(
                    _minimal_config(
                        {
                            "agent_modes": {
                                "modes": {
                                    "default": {"builder_mode": "full"},
                                }
                            }
                        }
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                load_config(str(config_path))
            self.assertIn("builder_mode", str(ctx.exception))

    def test_voice_builder_mode_is_accepted(self):
        """`builder_mode: "voice"` 是合法取值（复用 tool_call 骨架、不注入技能段）。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_config(
                _write_config(
                    temp_dir,
                    _minimal_config(
                        {
                            "agent_modes": {
                                "modes": {
                                    "default": {"builder_mode": "voice"},
                                }
                            }
                        }
                    ),
                )
            )
        self.assertEqual(config.agent_modes.modes["default"].builder_mode, "voice")

    def test_default_mode_must_be_defined(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps(
                    _minimal_config(
                        {
                            "agent_modes": {
                                "default_mode": "missing",
                                "modes": {"default": {}},
                            }
                        }
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                load_config(str(config_path))
            self.assertIn("default_mode", str(ctx.exception))

    def test_repo_config_mode_is_parseable(self):
        """守住仓库 config.json 与 prompt/ 模式模板之间的引用不漂移。"""
        config = load_config(str(REPO_CONFIG_PATH))
        self.assertIn("voice", config.agent_modes.modes)
        voice = config.agent_modes.modes["voice"]
        self.assertTrue(voice.system_prompt_path)
        self.assertTrue(voice.tool_use_prompt_path)
        # 模式 tool_names 必须是真实注册表的子集（与启动期 fail fast 同一取向）。
        # "真实注册表" = build_default_registry() + 各入口统一追加的 store 类工具
        # （记忆 / 备忘），与 chat.py / web/server.py / webapp service.py 的装配序
        # 一致；store 用临时路径，本测试不碰任何真实库。
        registry = build_default_registry()
        with tempfile.TemporaryDirectory() as temp_dir:
            register_note_tools(
                registry, NoteStore(str(Path(temp_dir) / "notes.sqlite"))
            )
            # 记忆工具同注册（注释里"记忆 / 备忘"的另一半）：voice 的 tool_names
            # 已包含 important_memory_list / important_memory_add，注册表缺了
            # 这条子集校验就会失败——校验目的正是盯住这种漂移。
            register_memory_tools(
                registry,
                ImportantMemoryStore(str(Path(temp_dir) / "important.sqlite")),
            )
            known = {str(tool.name) for tool in registry.list()}
        unknown = [name for name in voice.tool_names if name not in known]
        self.assertEqual(unknown, [])


class ModeDefinitionTest(unittest.TestCase):
    """模板读取与路径解析。"""

    def test_load_definitions_reads_custom_templates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            system_path = Path(temp_dir) / "mode_system.prompt"
            tool_use_path = Path(temp_dir) / "mode_tool_use.prompt"
            system_path.write_text("模式系统提示词。\n", encoding="utf-8")
            tool_use_path.write_text("模式工具协议。\n", encoding="utf-8")
            definitions = load_mode_definitions(
                AgentModesConfig(
                    default_mode="default",
                    modes={
                        "default": ModeConfig(),
                        "custom": ModeConfig(
                            system_prompt_path=str(system_path),
                            tool_use_prompt_path=str(tool_use_path),
                            boundary_text="模式边界",
                            style_text="回答不超过三句话",
                            tool_names=["echo"],
                        ),
                    },
                )
            )
            self.assertEqual(definitions["default"].system_prompt, load_system_prompt())
            self.assertEqual(definitions["custom"].system_prompt, "模式系统提示词。")
            self.assertEqual(definitions["custom"].tool_use_prompt, "模式工具协议。")
            self.assertEqual(definitions["custom"].tool_names, ("echo",))
            self.assertEqual(definitions["custom"].boundary_text, "模式边界")
            self.assertEqual(definitions["custom"].style_text, "回答不超过三句话")

    def test_repo_mode_templates_load(self):
        """仓库模式模板能通过真实 config.json 走完整个定义加载链路。"""
        config = load_config(str(REPO_CONFIG_PATH))
        definitions = load_mode_definitions(config.agent_modes)
        voice = definitions["voice"]
        self.assertTrue(voice.system_prompt.strip())
        self.assertTrue(voice.tool_use_prompt.strip())
        # voice 的边界与风格已迁入系统提示词（2026-10，config.json 的 voice 段
        # 不再携带 boundary_text / style_text），守住 prompt 文件里的两段不漂移。
        self.assertIn("【模式边界】", voice.system_prompt)
        self.assertIn("【说话风格】", voice.system_prompt)
        # 守住"占位已替换"：正式内容里不应再出现占位标记。
        self.assertNotIn("占位", voice.system_prompt)
        self.assertNotIn("占位", voice.tool_use_prompt)
        # default 模式空定义回退到现状模板。
        self.assertEqual(definitions["default"].system_prompt, load_system_prompt())


class ModeToolSpecsTest(unittest.TestCase):
    """工具子集筛选与启动期校验。"""

    def setUp(self):
        self.registry = build_default_registry()
        self.all_names = {str(tool.name) for tool in self.registry.list()}

    def test_empty_names_mean_full_registry(self):
        specs = build_mode_tool_specs(
            self.registry,
            load_mode_definitions(
                AgentModesConfig(modes={"default": ModeConfig()})
            )["default"],
        )
        self.assertEqual({spec["name"] for spec in specs}, self.all_names)

    def test_subset_selection(self):
        definitions = load_mode_definitions(
            AgentModesConfig(
                modes={
                    "custom": ModeConfig(tool_names=["echo", "file_read"]),
                }
            )
        )
        specs = build_mode_tool_specs(self.registry, definitions["custom"])
        self.assertEqual({spec["name"] for spec in specs}, {"echo", "file_read"})

    def test_unknown_tool_name_fails_fast(self):
        definitions = load_mode_definitions(
            AgentModesConfig(
                modes={"custom": ModeConfig(tool_names=["echo", "no_such_tool"])}
            )
        )
        with self.assertRaises(ValueError) as ctx:
            build_mode_tool_specs(self.registry, definitions["custom"])
        self.assertIn("no_such_tool", str(ctx.exception))


class ModePersonaTest(unittest.TestCase):
    """模式级边界包装的合成规则。"""

    class _BasePersona:
        full_persona = "基础人格"
        safety_boundary = "基础安全边界"

    def test_empty_boundary_passthrough(self):
        persona = ModePersona(self._BasePersona(), "")
        self.assertEqual(persona.full_persona, "基础人格")
        self.assertEqual(persona.safety_boundary, "基础安全边界")

    def test_empty_style_passthrough_byte_for_byte(self):
        """style_text 为空：人格正文逐字节透传（default / 未配置模式的现状不变）。"""
        persona = ModePersona(self._BasePersona(), "", "")
        self.assertEqual(persona.full_persona, "基础人格")
        self.assertEqual(persona.safety_boundary, "基础安全边界")

    def test_style_text_appended_to_full_persona(self):
        """style_text 非空：人格正文之后追加带标题的风格段；安全边界不受影响。"""
        persona = ModePersona(self._BasePersona(), "", "回答不超过三句话")
        composed = persona.full_persona
        self.assertTrue(composed.startswith("基础人格"))
        self.assertIn("回答不超过三句话", composed)
        # 追加段必须带显式标题（与 safety_boundary 的模式追加段同一格式取向），
        # 便于区分约束来源（人格 vs 模式配置）。
        self.assertIn("本模式的说话风格约定", composed)
        # 风格只进人格段，不混进安全边界。
        self.assertEqual(persona.safety_boundary, "基础安全边界")

    def test_boundary_and_style_go_to_different_sections(self):
        """边界与风格各进各的段：safety 追加边界、persona 追加风格，互不串段。"""
        persona = ModePersona(self._BasePersona(), "模式专属边界", "回答不超过三句话")
        self.assertIn("本模式追加的硬性边界", persona.safety_boundary)
        self.assertIn("模式专属边界", persona.safety_boundary)
        self.assertNotIn("回答不超过三句话", persona.safety_boundary)
        self.assertIn("本模式的说话风格约定", persona.full_persona)
        self.assertIn("回答不超过三句话", persona.full_persona)
        self.assertNotIn("模式专属边界", persona.full_persona)

    def test_mode_boundary_appended(self):
        persona = ModePersona(self._BasePersona(), "模式专属边界")
        composed = persona.safety_boundary
        self.assertTrue(composed.startswith("基础安全边界"))
        self.assertIn("模式专属边界", composed)
        # 追加段必须带显式标题，便于区分约束来源（人格 vs 模式配置）。
        self.assertIn("本模式追加的硬性边界", composed)


class ModePrefixProfileTest(unittest.TestCase):
    """按模式固化前缀快照。"""

    def test_prefix_profile_frozen_per_mode(self):
        registry = build_default_registry()
        base_persona = ModePersonaTest._BasePersona()
        definitions = load_mode_definitions(
            AgentModesConfig(
                modes={
                    "default": ModeConfig(),
                    "custom": ModeConfig(
                        boundary_text="模式专属边界",
                        style_text="回答不超过三句话",
                        tool_names=["echo", "file_read"],
                    ),
                }
            )
        )
        default_profile, default_persona = build_mode_prefix_profile(
            registry, definitions["default"], base_persona=base_persona
        )
        custom_profile, custom_persona = build_mode_prefix_profile(
            registry, definitions["custom"], base_persona=base_persona
        )
        # default：全量 schema；custom：子集。
        default_names = {spec["name"] for spec in default_profile.tool_specs}
        custom_names = {spec["name"] for spec in custom_profile.tool_specs}
        self.assertEqual(len(default_names), len(registry.list()))
        self.assertEqual(custom_names, {"echo", "file_read"})
        # default 模式边界逐字节透传；custom 模式边界含追加段。
        self.assertEqual(default_persona.safety_boundary, "基础安全边界")
        self.assertIn("模式专属边界", custom_persona.safety_boundary)
        # 风格约定经 build_mode_prefix_profile 带进 persona（full_persona 通路），
        # 且不占 PrefixProfile 字段——persona 的静态性由"启动期建一次"保证。
        self.assertIn("本模式的说话风格约定", custom_persona.full_persona)
        self.assertIn("回答不超过三句话", custom_persona.full_persona)
        self.assertNotIn("回答不超过三句话", custom_profile.safety_boundary)
        self.assertNotEqual(default_profile.prefix_bytes(), custom_profile.prefix_bytes())
        # 冻结序列化：两次构建同一模式得到相同诊断字节。
        again_profile, _ = build_mode_prefix_profile(
            registry, definitions["custom"], base_persona=base_persona
        )
        self.assertEqual(custom_profile.prefix_bytes(), again_profile.prefix_bytes())


class ModeRuntimeTest(unittest.TestCase):
    """build_mode_runtimes：覆盖应用与继承语义。"""

    def setUp(self):
        self.registry = build_default_registry()
        self.persona = PersonaProfile(
            base_persona="基础人格",
            safety_boundary="基础安全边界",
        )
        self.base_config = AgentRunConfig(
            max_tool_steps=10,
            max_same_tool_calls=1,
            max_tool_result_chars=4000,
            continuation_tool_steps=2,
        )

    def _build(self, *, base_max_prompt_characters: int = 0):
        return build_mode_runtimes(
            self.registry,
            self.persona,
            AgentModesConfig(
                default_mode="default",
                modes={
                    "default": ModeConfig(),
                    "custom": ModeConfig(
                        boundary_text="模式边界",
                        tool_names=["echo"],
                        max_tool_steps=3,
                        max_prompt_characters=1000,
                        tool_policy=ToolPolicyConfig(
                            auto_allow_permissions=["read_only"],
                            auto_allow_tools=["echo"],
                            auto_deny_tools=[],
                            require_confirmation_tools=[],
                        ),
                    ),
                },
            ),
            base_agent_run_config=self.base_config,
            base_max_prompt_characters=base_max_prompt_characters,
        )

    def test_default_runtime_inherits_base(self):
        runtimes = self._build()
        default = runtimes["default"]
        # 无覆盖时直接复用基准配置实例（不复制）。
        self.assertIs(default.agent_run_config, self.base_config)
        self.assertIsNone(default.permission_policy)
        self.assertEqual(default.tool_count, len(self.registry.list()))
        # base 0 = 不限制 → None。
        self.assertIsNone(default.max_prompt_characters)
        self.assertEqual(default.persona.safety_boundary, "基础安全边界")

    def test_custom_runtime_applies_overrides(self):
        runtimes = self._build(base_max_prompt_characters=5000)
        custom = runtimes["custom"]
        self.assertEqual(custom.agent_run_config.max_tool_steps, 3)
        # 未覆盖字段继承基准。
        self.assertEqual(custom.agent_run_config.max_same_tool_calls, 1)
        self.assertEqual(custom.agent_run_config.continuation_tool_steps, 2)
        # 模式级预算覆盖全局预算。
        self.assertEqual(custom.max_prompt_characters, 1000)
        # 权限覆盖 → 新策略实例；边界 → 模式人格合成。
        self.assertIsNotNone(custom.permission_policy)
        self.assertIn("模式边界", custom.persona.safety_boundary)
        self.assertEqual(custom.tool_count, 1)

    def test_mode_definitions_keep_config_order(self):
        runtimes = self._build()
        self.assertEqual(list(runtimes), ["default", "custom"])


class ModeRouterTest(unittest.TestCase):
    """ModeRouter：注册表 + 当前指针。"""

    def setUp(self):
        self.registry = build_default_registry()
        self.persona = PersonaProfile(base_persona="P", safety_boundary="S")
        self.runtimes = build_mode_runtimes(
            self.registry,
            self.persona,
            AgentModesConfig(
                modes={"default": ModeConfig(), "custom": ModeConfig()}
            ),
            base_agent_run_config=AgentRunConfig(),
        )

    def test_switch_changes_current(self):
        router = ModeRouter(self.runtimes, "default")
        self.assertEqual(router.current_name, "default")
        self.assertIs(router.current, self.runtimes["default"])
        switched = router.switch("custom")
        self.assertIs(switched, self.runtimes["custom"])
        self.assertEqual(router.current_name, "custom")

    def test_switch_unknown_name_raises(self):
        router = ModeRouter(self.runtimes, "default")
        with self.assertRaises(ValueError) as ctx:
            router.switch("nope")
        self.assertIn("nope", str(ctx.exception))
        # 切换失败不改当前指针。
        self.assertEqual(router.current_name, "default")

    def test_invalid_construction(self):
        with self.assertRaises(ValueError):
            ModeRouter({}, "default")
        with self.assertRaises(ValueError):
            ModeRouter(self.runtimes, "missing")

    def test_names_and_runtime_accessor(self):
        router = ModeRouter(self.runtimes, "default")
        self.assertEqual(router.names(), ["default", "custom"])
        self.assertIs(router.runtime("custom"), self.runtimes["custom"])


class ToolUsePromptAdapterTest(unittest.TestCase):
    """入口注入的运行时适配对所有模式统一生效。"""

    def test_adapter_applies_to_every_mode(self):
        """适配器收到的首参是模式名，且对每个模式都生效。"""
        seen: list[str] = []

        def adapter(mode_name: str, text: str) -> str:
            seen.append(mode_name)
            return f"{text}\n适配行"

        definitions = load_mode_definitions(
            AgentModesConfig(
                modes={"default": ModeConfig(), "custom": ModeConfig()}
            ),
            tool_use_prompt_adapter=adapter,
        )
        self.assertEqual(seen, ["default", "custom"])
        for definition in definitions.values():
            self.assertTrue(definition.tool_use_prompt.endswith("适配行"))

    def test_mode_has_local_execution_tools(self):
        """本地执行类工具判定：空名单 = 全量注册表（有）；纯 web 名单 = 无。"""
        self.assertTrue(mode_has_local_execution_tools([]))
        self.assertTrue(mode_has_local_execution_tools(["echo", "file_read"]))
        self.assertTrue(mode_has_local_execution_tools(["command_exec"]))
        self.assertTrue(mode_has_local_execution_tools(["python_run"]))
        self.assertTrue(mode_has_local_execution_tools(["git_status"]))
        self.assertFalse(mode_has_local_execution_tools(["web_search", "web_fetch"]))

    def test_no_adapter_keeps_template_text(self):
        definitions = load_mode_definitions(
            AgentModesConfig(modes={"default": ModeConfig()})
        )
        self.assertEqual(
            definitions["default"].tool_use_prompt,
            load_tool_use_prompt(),
        )


class _RecordingLLM(BaseLLM):
    """只回一份 final_response 的假模型：够 run_turn 走完一轮。"""

    def __init__(self, content: str) -> None:
        self._content = content

    def chat(self, messages: list[dict]) -> str:
        return self._content

    def chat_with_metadata(self, messages):
        return LLMResponse(content=self._content)

    def chat_with_tools(self, messages, tools):
        return LLMResponse(content=self._content)


class _RecordingAssembler:
    """捕获 PromptParts 的假装配器（与 tests/test_harness_session.py 同型）。"""

    def __init__(self) -> None:
        self.calls: list = []

    def assemble(self, parts) -> list[dict]:
        self.calls.append(parts)
        return [
            {"role": "system", "content": f"system:{parts.system_prompt}"},
            {"role": "user", "content": parts.user_message},
        ]


class HarnessSessionPromptModeTest(unittest.TestCase):
    """prompt_mode 构造参数透传到 PromptParts.mode；缺省保持 tool_call。"""

    def _final_response(self) -> str:
        return json.dumps(
            {"type": "final_response", "content": "完成"},
            ensure_ascii=False,
        )

    def _run(self, *, prompt_mode):
        assembler = _RecordingAssembler()
        kwargs = {}
        if prompt_mode is not None:
            kwargs["prompt_mode"] = prompt_mode
        session = HarnessSession(
            llm_client=_RecordingLLM(self._final_response()),
            tool_registry=build_default_registry(),
            prompt_assembler=assembler,
            **kwargs,
        )
        session.run_turn(TurnRequest(message="测试消息"))
        return assembler.calls[0]

    def test_default_prompt_mode_is_tool_call(self):
        parts = self._run(prompt_mode=None)
        self.assertEqual(parts.mode, "tool_call")

    def test_custom_prompt_mode_passthrough(self):
        parts = self._run(prompt_mode="custom_mode")
        self.assertEqual(parts.mode, "custom_mode")


class HarnessSessionModeNameTest(unittest.TestCase):
    """mode_name 仅作 trace.config 的 "mode" 标记；缺省不出现该键。"""

    def _session(self, *, mode_name=None, agent_run_config=None):
        kwargs = {}
        if mode_name is not None:
            kwargs["mode_name"] = mode_name
        if agent_run_config is not None:
            kwargs["agent_run_config"] = agent_run_config
        return HarnessSession(
            llm_client=None,
            tool_registry=build_default_registry(),
            prompt_assembler=_RecordingAssembler(),
            **kwargs,
        )

    def test_mode_name_merges_into_trace_config(self):
        session = self._session(
            mode_name="custom",
            agent_run_config=AgentRunConfig(max_tool_steps=3),
        )
        config = session._trace_config(TurnRequest(message="m"))
        self.assertEqual(config["mode"], "custom")
        # 运行配置仍然完整保留（mode 是合并而非替换）。
        self.assertEqual(config["max_tool_steps"], 3)

    def test_default_session_has_no_mode_label(self):
        session = self._session()
        config = session._trace_config(TurnRequest(message="m"))
        self.assertNotIn("mode", config)


if __name__ == "__main__":
    unittest.main()
