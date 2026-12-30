"""提示词预览工具：把「将要发给 LLM 的 messages」在本机打印出来，不调模型。

用途是调试提示词工程：改了 `prompt/*.prompt`、人格、工具 schema 或预算后，
先在这里看一遍各段的实际文本、字符数与估算 token，再决定是否值得真跑一次
（每次真跑都是真实费用，见 AGENTS.md 第四节）。

核心实现与线上同源：直接用 `PromptContextBuilder.build`，也就是
`prompt/assembler.py::TemplatePromptAssembler` 内部调用的那一个，因此**各段的
渲染文本与裁剪规则一致**。但预览与线上仍有两处已知差异，读输出时要有数：

- **段序不同**：本工具没有传 `mode` 时，`PromptBuildInput.mode` 取默认值 `"full"`；
  而三个真实入口都由 `HarnessSession` 固定传 `mode="tool_call"`，走的是
  `_build_tool_call_sections` 的另一套段序（system → safety → 全量工具 schema
  → 记忆/约束/技能 → user）。所以预览适合核对内容与预算，不适合当作线上前缀的
  字节视图；传 `--mode <名>`（agent 模式，见 AGENTS.md）时则
  使用该模式的 `builder_mode` 段序，与该模式线上前缀同构；
- **没有会话历史**：线上历史由 `harness.context.insert_history_before_current_turn`
  从 `ConversationLog` 注入，本工具用 `--recent` 手工模拟（且只模拟
  `ConversationMemory` 的最近消息字段，不模拟记录层的翻译结果）。

用法示例：
  python tools/preview_prompt.py "帮我看下这个报错" --summary "在调 CLI 入口"
  python tools/preview_prompt.py "帮我查资料" --mode voice
"""

import argparse
import json
import sys
from pathlib import Path


# 允许从任意工作目录调用：把仓库根插到 sys.path 首位，下面的 prompt.* 才能 import。
# 这也解释了 import 写在文件中部——必须在 sys.path 调整之后。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from memory import ConversationMemory
from persona import PersonaProfile
from prompt import (
    load_base_persona_prompt,
    load_safety_boundary_prompt,
    load_system_prompt,
    load_tool_use_prompt,
    PromptBudget,
    PromptBuildInput,
    PromptContextBuilder,
)
from agent_modes import build_mode_prefix_profile, load_mode_definitions
from agent_tools import (
    build_default_registry,
    register_memory_tools,
    register_note_tools,
)
from config import load_config
from memory import ImportantMemoryStore, NoteStore


def parse_recent_message(value: str) -> dict[str, str]:
    """`--recent` 的取值解析：只接受 `user:内容` / `assistant:内容`。

    用 `partition(":")` 而不是 `split(":")`：消息正文里本来就可能带冒号
    （时间、URL 都有），只能按**第一个**冒号切。
    """
    role, separator, content = value.partition(":")
    if not separator or role not in {"user", "assistant"}:
        raise argparse.ArgumentTypeError("recent message must be user:内容 or assistant:内容")

    return {"role": role, "content": content}


def build_parser() -> argparse.ArgumentParser:
    """命令行定义：位置参数是当轮用户消息，其余开关都在模拟「已有的会话状态」。"""
    parser = argparse.ArgumentParser(
        description="Preview the full messages that would be submitted to the LLM."
    )
    parser.add_argument("message", help="当前用户消息")
    parser.add_argument("--summary", default="", help="模拟已有对话摘要")
    parser.add_argument("--evolving-persona", default="", help="模拟已沉淀的人格变化")
    parser.add_argument("--important-memory", default="", help="模拟重要记忆上下文")
    # recent / tool-spec 用 action="append"：会话里这些段天然是多条，重复传参比
    # 让用户自己拼分隔符更好用（也避免正文里出现分隔符就出错）。
    # 【2026-09】`--skill-context` 已随技能选择下线删除：prompt 不再有技能段。
    parser.add_argument(
        "--recent",
        action="append",
        default=[],
        type=parse_recent_message,
        help="模拟最近消息，格式为 user:内容 或 assistant:内容，可重复传入",
    )
    parser.add_argument(
        "--tool-spec",
        action="append",
        default=[],
        help="模拟已选中工具 schema，传入 JSON 对象，可重复传入",
    )
    parser.add_argument(
        "--max-characters",
        type=int,
        default=None,
        help="可选 prompt 字符预算，用于预览裁剪结果",
    )
    parser.add_argument(
        "--max-estimated-tokens",
        type=int,
        default=None,
        help="可选 prompt 粗略 token 预算，用于预览裁剪结果",
    )
    parser.add_argument(
        "--mode",
        default="",
        help=(
            "按 agent_modes 配置里定义的 agent 模式预览（如 voice）：使用该模式的"
            "提示词 / 边界 / 工具子集 / builder 段序。缺省 = 现状预览（full 段序、"
            "全量手传 --tool-spec）。"
        ),
    )
    return parser


def main() -> None:
    """装配一次并打印：总览 → 各段摘要 → 逐条消息全文。"""
    args = build_parser().parse_args()
    # tool-spec 是 JSON 文本，逐条解析并早失败：`SystemExit` 而不是抛栈，
    # 因为这是使用者的输入错误，不需要 traceback。
    selected_tool_specs = []
    for raw_tool_spec in args.tool_spec:
        try:
            tool_spec = json.loads(raw_tool_spec)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--tool-spec 不是合法 JSON：{exc}") from exc
        if not isinstance(tool_spec, dict):
            raise SystemExit("--tool-spec JSON 顶层必须是对象")
        selected_tool_specs.append(tool_spec)

    # 人格/记忆都就地构造一个"假对象"来喂装配器：不读真实会话状态，
    # 各字段直接对应上面的开关，便于做单点对照实验。
    persona_profile = PersonaProfile(
        base_persona=load_base_persona_prompt(),
        safety_boundary=load_safety_boundary_prompt(),
    )
    persona_profile.evolving_persona = args.evolving_persona

    memory = ConversationMemory()
    memory.conversation_summary = args.summary
    memory.recent_messages = args.recent

    # --mode 分支：按 agent_modes 配置装配指定 agent 模式的输入（提示词 / 边界 /
    # 工具子集 / builder 段序），其余开关与默认路径共用。schema 取自**与真实入口
    # 同一张注册表**的子集：build_default_registry() + 各入口统一追加的 store 类
    # 工具（备忘 note_add / note_list；记忆 important_memory_*，与 chat.py 的
    # 装配序一致）。少注册都会让模式名单的子集校验在这里 fail fast——这本身就是
    # 预期行为。
    # 先按现状路径取默认值，--mode 命中时逐项覆盖：保证缺省行为与从前逐字节一致。
    persona_for_build = persona_profile
    system_prompt = load_system_prompt()
    tool_use_prompt = load_tool_use_prompt() if selected_tool_specs else ""
    build_mode = "full"
    mode_label = ""
    if args.mode:
        app_config = load_config("config.json")
        definitions = load_mode_definitions(app_config.agent_modes)
        if args.mode not in definitions:
            raise SystemExit(f"未知模式：{args.mode}。可用：{', '.join(definitions)}")
        definition = definitions[args.mode]
        notes_path = (
            "data/test_notes.sqlite"
            if app_config.runtime.test_mode
            else app_config.notes.path
        )
        important_memory_path = (
            "data/test_important_memories.sqlite"
            if app_config.runtime.test_mode
            else app_config.memory.important_memory_path
        )
        registry = build_default_registry()
        register_note_tools(registry, NoteStore(notes_path))
        register_memory_tools(registry, ImportantMemoryStore(important_memory_path))
        prefix_profile, mode_persona = build_mode_prefix_profile(
            registry, definition, base_persona=persona_profile
        )
        selected_tool_specs = prefix_profile.tool_specs
        persona_for_build = mode_persona
        system_prompt = definition.system_prompt
        tool_use_prompt = definition.tool_use_prompt if selected_tool_specs else ""
        build_mode = definition.builder_mode
        mode_label = (
            f"mode={args.mode} builder_mode={definition.builder_mode} "
            f"tools={','.join(sorted(str(spec['name']) for spec in selected_tool_specs))}"
        )

    prompt_result = PromptContextBuilder().build(
        PromptBuildInput(
            persona_profile=persona_for_build,
            system_prompt=system_prompt,
            user_message=args.message,
            important_memory_context=args.important_memory,
            conversation_summary=memory.conversation_summary,
            recent_messages=memory.recent_messages,
            tool_use_prompt=tool_use_prompt,
            selected_tool_specs=selected_tool_specs,
            mode=build_mode,
            # 两个预算都为 None 时不传 budget（= 不裁剪）；只给其一也构造 budget，
            # 由 `_apply_budget` 各自判断。
            budget=PromptBudget(
                max_characters=args.max_characters,
                max_estimated_tokens=args.max_estimated_tokens,
            )
            if args.max_characters is not None or args.max_estimated_tokens is not None
            else None,
        )
    )
    messages = prompt_result.messages

    # 字符数按各段 content 拼接后统计（不含 role 等结构开销），仅用于看量级。
    joined_content = "\n".join(message["content"] for message in messages)

    print("Prompt Preview")
    if mode_label:
        print(mode_label)
    print(f"messages: {len(messages)}")
    print(f"characters: {len(joined_content)}")
    print(f"estimated_tokens: {prompt_result.estimated_tokens}")
    print()
    # 段摘要先看：一眼能看出哪一段吃掉了预算、哪些段根本没出现。
    print("Sections")
    for section in prompt_result.section_summaries():
        print(
            f"- {section['name']} role={section['role']} "
            f"chars={section['characters']} "
            f"estimated_tokens={section['estimated_tokens']} "
            f"source={section['source']}"
        )
    print()

    # 再打全文：段摘要看不到具体措辞，而提示词调试通常正是在改措辞。
    for index, message in enumerate(messages):
        content = message["content"]
        print(f"--- message {index} | role={message['role']} | chars={len(content)} ---")
        print(content)
        print()


if __name__ == "__main__":
    main()
