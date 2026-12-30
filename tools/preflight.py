"""首次运行自检：把「陌生人克隆后能不能跑起来」拆成一张可读的表。

它替代了早期的 `run_check.bat` / `run_test.py`（两个零散的一次性脚本），
按固定顺序检查并打印一张表：

1. **Python 解释器**：版本是否 ≥ 3.10（主路径只用标准库，不需要 pip install）；
2. **配置文件**：这次实际读的是 `config.json` 还是公开模板 `config.example.json`
   （用模板会给一条 WARN——能跑，但本机改动会落在模板上，建议先复制一份）；
3. **`.env`**：文件是否存在（缺失只是 WARN：也可以直接用真实环境变量）；
4. **模型凭据**：当前 provider 需要的 key 环境变量是否已设置（**不打印 key 的值**）；
5. **默认模型连通性**：真的调一次最小请求（`--no-network` 跳过，省钱 / 离线时用）；
6. **`runtime.test_mode`**：开着时重要记忆不写入、会话 id 带 `-test`（WARN）；
7. **语音通道**：`voice.enabled` 为真时检查 ASR / TTS 的本地路径是否真的存在。

退出码：有 FAIL 项 → 1，否则 0（WARN 不影响退出码，只提示）。

用法
----
    python tools/preflight.py                # 全量（含一次真实模型调用，花费极小）
    python tools/preflight.py --no-network    # 不调模型：只检查解释器 / 配置 / 凭据

只用标准库，与项目「CLI 与 harness 只用标准库」的约定一致。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许 `python tools/preflight.py` 直接跑（脚本目录不是仓库根时要补 sys.path，
# 否则 `import config` 会以 tools/ 为根失败）。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402  （必须在 sys.path 调整之后导入）
    EXAMPLE_CONFIG_FILENAME,
    ConfigFileNotFoundError,
    credential_hint,
    load_config,
    load_env,
    missing_credentials,
    provider_api_key_env,
    resolve_python_command,
)

# 表里的状态词：顺序即"越靠右越严重"，退出码只看 FAIL。
OK = "OK"
WARN = "WARN"
FAIL = "FAIL"


def _row(name: str, status: str, detail: str) -> tuple[str, str, str]:
    """一行检查结果（名字 / 状态 / 说明）。"""
    return (name, status, detail)


def _check_interpreter() -> tuple[str, str, str]:
    version = ".".join(str(part) for part in sys.version_info[:3])
    if sys.version_info >= (3, 10):
        return _row("Python 解释器", OK, f"{version}（{sys.executable}）")
    return _row("Python 解释器", FAIL, f"{version} 过低，需要 3.10+（{sys.executable}）")


def _check_env_file(project_root: Path) -> tuple[str, str, str]:
    env_path = project_root / ".env"
    if env_path.is_file():
        return _row(".env", OK, f"存在：{env_path.name}")
    return _row(
        ".env",
        WARN,
        "不存在（可以只用真实环境变量；要写 key 就建一个，它已在 .gitignore 中）",
    )


def _check_voice(app_config, project_root: Path) -> tuple[str, str, str]:
    """语音通道：未启用时不算问题，启用时逐个查本地路径是否真的在。"""
    voice = app_config.voice
    if not voice.enabled:
        return _row("语音通道", OK, "未启用（voice.enabled=false）")
    missing: list[str] = []
    for label, raw in (
        ("asr_launcher", voice.asr_launcher),
        ("tts_python", voice.tts_python),
        ("tts_config", voice.tts_config),
    ):
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = project_root / path
        if not path.exists():
            missing.append(f"{label}={raw}")
    if missing:
        return _row(
            "语音通道",
            WARN,
            "voice.enabled=true 但本地文件不存在：" + "、".join(missing),
        )
    return _row("语音通道", OK, "已启用，ASR / TTS 路径都在")


def _check_model(app_config, *, network: bool) -> tuple[str, str, str, bool]:
    """默认模型连通性。返回 (行, 是否已确认可调通)。"""
    if not network:
        return (
            _row("默认模型", WARN, "已跳过（--no-network）；要验证请去掉该参数"),
            False,
        )
    from config import create_llm

    if missing_credentials(app_config):
        return _row("默认模型", FAIL, "缺 API key，无法尝试调用"), False
    try:
        client = create_llm(app_config, role="primary")
        reply = client.chat([{"role": "user", "content": "ping"}])
    except Exception as exc:  # noqa: BLE001 —— 自检要把任何失败都转成一行说明
        return (
            _row(
                "默认模型",
                FAIL,
                f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            ),
            False,
        )
    text = " ".join(str(reply or "").split())[:40]
    return (
        _row(
            "默认模型",
            OK,
            f"{app_config.llm_provider}/{app_config.llm_model} 已应答：{text!r}",
        ),
        True,
    )


def run_checks(
    *,
    network: bool = True,
    printer=print,
    config_path: str | None = None,
    project_root: Path | None = None,
) -> int:
    """执行全部自检并打印表格；返回进程退出码（有 FAIL → 1）。

    `config_path` / `project_root` 默认指向本仓库（脚本所在仓库的根），
    显式传入是为了让测试能在临时目录里跑一整套检查而不碰本机配置。
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    # `.env` 必须先灌进 os.environ：凭据检查与模型调用都只看 os.environ
    # （与 chat.py::main 的装配顺序一致）。
    load_env(str(root / ".env"))

    rows: list[tuple[str, str, str]] = []
    rows.append(_check_interpreter())
    rows.append(_check_env_file(root))

    app_config = None
    try:
        app_config = load_config(config_path or "config.json")
    except ConfigFileNotFoundError as exc:
        rows.append(_row("配置文件", FAIL, str(exc)))
    except Exception as exc:  # noqa: BLE001 —— 配置写坏也要给一行可读说明
        rows.append(
            _row("配置文件", FAIL, f"{type(exc).__name__}: {str(exc)[:200]}")
        )

    if app_config is not None:
        used_template = app_config.config_path.endswith(EXAMPLE_CONFIG_FILENAME)
        rows.append(
            _row(
                "配置文件",
                WARN if used_template else OK,
                f"{app_config.config_path}"
                + (
                    f"（公开模板；建议复制为 config.json 后再改）"
                    if used_template
                    else ""
                ),
            )
        )
        # 凭据：只报环境变量名与"有没有"，绝不打印值。
        missing = missing_credentials(app_config)
        wanted = [
            provider_api_key_env(provider)
            for provider in (app_config.llm_provider, app_config.utility_llm_provider)
        ]
        wanted_names = [name for name in wanted if name]
        if missing:
            rows.append(
                _row(
                    "模型凭据",
                    FAIL,
                    "缺少环境变量：" + "、".join(missing),
                )
            )
        else:
            rows.append(
                _row(
                    "模型凭据",
                    OK,
                    "已设置：" + "、".join(sorted(set(wanted_names))),
                )
            )
        model_row, _ = _check_model(app_config, network=network)
        rows.append(model_row)
        # test_mode：开着不是错误，但陌生人会看到"/memory add 不写入"这类现象。
        if app_config.runtime.test_mode:
            rows.append(
                _row(
                    "runtime.test_mode",
                    WARN,
                    "开：独立记忆库、记忆维护与人格更新关闭、CLI 会话 id 带 -test",
                )
            )
        else:
            rows.append(_row("runtime.test_mode", OK, "关（正式模式）"))
        rows.append(
            _row(
                "记忆维护",
                OK if app_config.memory.maintenance_enabled else WARN,
                "memory.maintenance_enabled="
                f"{app_config.memory.maintenance_enabled}、"
                "persona_update_enabled="
                f"{app_config.memory.persona_update_enabled}",
            )
        )
        rows.append(_check_voice(app_config, root))
        try:
            rows.append(
                _row(
                    "python_command",
                    OK,
                    f"配置值 {app_config.runtime.python_command!r} → 解析为 "
                    f"{resolve_python_command(app_config.runtime)}",
                )
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                _row(
                    "python_command",
                    WARN,
                    f"解析失败：{type(exc).__name__}: {str(exc)[:120]}",
                )
            )

    _print_table(rows, printer=printer)
    if app_config is not None and missing_credentials(app_config):
        # 缺 key 时把"怎么补"的指引也打出来（与 chat.py 启动时的文案同源）。
        printer("")
        printer(credential_hint(app_config, missing_credentials(app_config)))
    failures = [name for name, status, _ in rows if status == FAIL]
    warnings = [name for name, status, _ in rows if status == WARN]
    printer("")
    printer(f"汇总：{len(rows)} 项检查，失败 {len(failures)}、提醒 {len(warnings)}。")
    return 1 if failures else 0


def _display_width(text: str) -> int:
    """终端显示宽度：CJK 字符占两列（表对齐用，避免中英混排歪掉）。"""
    width = 0
    for char in text:
        width += 2 if ord(char) > 0x2E80 else 1
    return width


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _print_table(rows: list[tuple[str, str, str]], *, printer=print) -> None:
    """打印三列表格：项 / 状态 / 说明。"""
    headers = ("项", "状态", "说明")
    all_rows = [headers, *rows]
    widths = [
        max(_display_width(row[index]) for row in all_rows)
        for index in range(2)
    ]
    printer(f"{_pad(headers[0], widths[0])}  {_pad(headers[1], widths[1])}  {headers[2]}")
    printer(f"{'-' * widths[0]}  {'-' * widths[1]}  {'-' * 40}")
    for name, status, detail in rows:
        printer(f"{_pad(name, widths[0])}  {_pad(status, widths[1])}  {detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="首次运行自检：配置 / 凭据 / 模型连通性 / 语音可用性。"
    )
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="不调用模型（离线或不想产生费用时用）。",
    )
    args = parser.parse_args(argv)
    return run_checks(network=not args.no_network)


if __name__ == "__main__":
    raise SystemExit(main())
