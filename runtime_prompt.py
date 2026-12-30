"""运行时 prompt 适配：把**本机事实**并进工具使用 prompt（三个入口共用）。

为什么它是独立模块而不是住在 `chat.py`：两个服务端入口
（`web/server.py` 的内置单页 GUI 与 `webapp/backend/app/service.py`）都要用它，
而它们此前是 `from chat import build_runtime_tool_use_prompt` —— 等于让可并发
多会话的服务端为了一个纯函数把整个 CLI 入口的依赖图（mediator / voice_host /
skills / memory / persona / post_turn / agent_tools.task_tools …）拖进来。
这条反向依赖是本文件存在的原因（2026-11 拆出）。

为什么放在仓库根而不是 `prompt/`：本模块依赖 `agent_tools.command_tools` 的
`describe_shell_environment`，而 `prompt/` 目前**完全不依赖** `agent_tools`；
把这条依赖塞进 prompt 包会让任何 `import prompt` 都连带拉起整包工具注册链
（`agent_tools/__init__.py` 的说明第 5 点记录了同类的循环导入前科）。根目录的
`time_context.py` 是同一类"产品层 → 模型可见文本"的既有先例。

不变量：输出只取决于入参（同机同输入 → 同字节），因为这段文字属于**静态前缀**，
会被会话级 `PrefixProfile` 固化，字节一变前缀缓存就失效。
"""

from __future__ import annotations

from agent_tools import describe_shell_environment


def build_runtime_tool_use_prompt(
    base_prompt: str,
    *,
    python_command: str,
    test_mode: bool,
    include_shell_env: bool = True,
) -> str:
    """把本机运行环境声明并进工具使用 prompt（跨平台"声明式适配"，Plan B）。

    模型默认按 POSIX 习惯写命令（pwd/ls/cat/touch、`;`、/dev/null），而 cmd 上这些
    不存在；与其做不可靠的命令翻译层，不如把本机事实（OS/shell/命令白名单/解释器）
    直接告诉它，配合工具失败时的明确报错让它自行改写法。这段文字属于静态前缀，
    随会话固化，因此同机同输入必得同输出（前缀缓存不受影响）。

    `include_shell_env=False` 供"看不到任何本地执行类工具"的模式使用（如只有
    web 工具的 voice 模式）：跳过 shell 环境块——它建议使用的 file_read /
    python_run 等工具该模式根本看不见；test_mode 提示与模式无关，仍统一追加。
    判定见 `agent_modes.mode_has_local_execution_tools`。
    """
    lines = [base_prompt.rstrip()]
    if include_shell_env:
        lines.extend(describe_shell_environment(python_command))
    if test_mode:
        lines.append("- 当前处于测试模式：避免写入长期记忆或依赖历史个性化状态。")
    return "\n".join(lines)
