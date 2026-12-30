# 上游主服务对接指南（Assist harness ↔ tts_service）

> 读者：上游主服务（主仓库 `harness/` / `agent_tools/`）的集成方。
> 进程内契约（`TtsPlugin` 四类接口 / 流式 / 日志）见 [`SERVICE.md`](../SERVICE.md)；
> 本文档只讲**跨进程对接**——上游「主路径零依赖」约束下的落地形态。
>
> 状态：**已验收**（2026-09-24，宿主视角 18 项一致性断言全绿，验证器见 §8）。

---

## 0. 结论

上游验收标准（内部评估结论 1）：
**「TTS 依赖（torch、transformers 等）不得进入主路径」**，主路径只用标准库。
tts_service 满足该约束的对接条件：

| 条件 | 现状 |
| --- | --- |
| 依赖隔离 | torch / kokoro / qwen_tts 全在 `voice-output/.venv`，主路径零接触 |
| 进程边界对接 | CLI 子进程：一次性（`say`）/ 状态（`status`）/ 常驻交互（`interactive`） |
| 机器可读契约 | stdout 纯净（路径或 JSON）、退出码 7 档、stderr 观测行 |
| 播放 | 同机播放由服务侧承担（`play` / 交互自动播放），宿主不实现音频 |
| 已验收 | A say / B status / C play / D 配置错误 / E 交互协议，18 项断言全绿 |
| **已知缺口** | HTTP API 未实现（§9）；远端宿主暂不支持（音频是本机文件路径） |

---

## 1. 集成形态：为什么是进程边界

```
上游主服务（stdlib-only）                voice-output（独立 venv，GPU）
┌──────────────────────────┐            ┌───────────────────────────────┐
│ agent_tools.BaseTool      │  子进程     │ python -m tts_service.cli     │
│  └─ subprocess ───────────┼───────────►│   say / status / play / repl  │
│     stdout: 路径 / JSON   │◄───────────┤   stdout 契约 + 退出码         │
│     stderr: [tts:…] 观测  │◄───────────┤   stderr 观测行 + JSONL 日志   │
│  （产物 wav 在同机磁盘）   │            │   outputs/…/*.wav             │
└──────────────────────────┘            └───────────────────────────────┘
```

- **不走 in-process import**：`TtsPlugin` 需要 voice-output 的 venv 与 CUDA torch；
  上游解释器一旦 import 就把整条推理依赖链拉进主路径，直接违反硬约束。
  `TtsPlugin` 形态留给「与 tts_service 同解释器」的宿主（见 SERVICE.md §0）。
- **同机假设**：宿主拿到的产物是**本机绝对路径**。同机集成（当前形态）直接读盘；
  远端宿主需要 §9 的 HTTP 路线，当前不支持。

## 2. 路径 A：一次性合成（推荐起步）

```text
<venv-python> -m tts_service.cli --config <cfg> say <文本...> -o <宿主可写路径.wav>
```

| 契约项 | 内容 |
| --- | --- |
| 退出码 | `0` 成功；`1` 生成失败（空文本/非法音色等 `SynthesisError`） |
| stdout | **只有一行**：产物 wav 的绝对路径（可 `Path(stdout)` 直接用） |
| stderr | `[tts:LEVEL] event message` 观测行（`model.loading` / `model.ready` / `job.done`…） |
| 产物 | 24 kHz 单声道 16-bit PCM wav |
| 超时建议 | **≥180s**（实测含加载共 26s，但冷加载受 GPU 占用波动大，见 §7） |

**宿主必须注意的两点**：

1. `-o` 必须指向**宿主自己可写**的目录，否则会得到 `SynthesisError: Error opening …`。
2. 管道读写必须显式 `encoding="utf-8"`，否则中文会因默认编码变乱码。

## 3. 路径 B：常驻交互（多轮合成的低开销形态）

一次性路径每条都要重付模型加载；多轮场景用交互协议摊平：

```text
<venv-python> -m tts_service.cli --config <cfg> interactive
```

**行协议**（已按宿主视角实测）：

| 步骤 | 宿主动作 | 服务侧输出 |
| --- | --- | --- |
| 握手 | 启动后逐行读 stdout，等含 **`服务已就绪`** 的行（后续还有音色/语言/播放设备/提示行，均可忽略） | 模型加载完成后输出 |
| 合成 | 写一行文本 + `\n` + flush | 回执行：`→ <绝对路径>` |
| 解析 | 用正则 `→\s*(\S+\.wav)` 提取路径——**行首可能粘着 `tts> ` 提示符**（`input()` 提示无换行，回执与提示符同 arriving block） | — |
| 退出 | 写 `:q\n` | 进程退出，退出码 `0` |

- 会话内可用的 `:speaker` / `:lang` / `:volume` / `:play` 等命令见 SERVICE.md §6
  （宿主通常不需要——参数在启动时用 CLI 全局参数固定即可）。
- 加载一次后每轮合成只付生成时间；失败只提示不崩（未知命令/非法音色回显错误行）。

## 4. 路径 C：播放与回放（宿主不实现音频）

```text
<venv-python> -m tts_service.cli play <wav...>          # 顺序播放，播完退出
<venv-python> -m tts_service.cli say --stream <文本>    # 边生成边播（不出文件）
```

- 已验证错误契约：`play 不存在的文件` → 退出码 `1`，stderr 含 `播放失败`。
- 交互模式可加 `--play` 让每轮合成自动出声；设备策略（默认系统输出设备 /
  `--device` 指定）见 SERVICE.md §9.2。
  **参数顺序（2026-09 集成实测）**：`--play` 是主解析器全局参数，必须写在
  子命令**之前**（`tts --play interactive`）；写成 `interactive --play` 会被子
  解析器拒收（`unrecognized arguments: --play`，exit 2）。

## 5. 退出码映射（宿主 ToolResult 语义）

CLI 全部模式统一退出码（SERVICE.md §6），宿主侧建议映射：

| 退出码 | 含义 | 宿主侧处理 |
| --- | --- | --- |
| `0` | 成功 | 取 stdout（路径/JSON），ToolResult 成功 |
| `1` | 生成/播放失败（`SynthesisError` / `PlaybackError` 等） | 失败返回模型；**检查入参**（空文本/非法音色/非 wav），不盲目重试 |
| `2` | 配置错误（`ConfigError`） | 失败返回；**修配置**，重试无意义 |
| `3` | 繁忙（队列满 `BusyError`） | **稍后重试或降级**（文本转写兜底） |
| `4` | 超时（`JobTimeoutError`） | 可重试一次 |
| `5` | 已取消 | 忽略 |
| `130` | 中断（Ctrl+C） | 视作失败；不要重试 |

## 6. 观测

- **stderr 实时行**：`[tts:INFO] model.ready 模型就绪，耗时 …`——宿主可透传到自己的 trace；
- **JSONL 落盘**：`logs/tts_service.jsonl`（qwen3）/ `logs/tts_service_kokoro.jsonl`，
  逐行合法 JSON、追加写，事件清单见 SERVICE.md §4（隐私：只有文本长度与 60 字前缀）；
- `status` 模式输出 JSON 状态（`ready` / `backend` / `queue_depth` / 显存），可用于宿主健康检查。

## 7. 平台与容量注意（全部实测踩过）

1. **编码**：宿主读写管道一律显式 utf-8；`tts.bat` 已内置 `chcp 65001`，直调
   `python -m tts_service.cli` 时靠 `PYTHONIOENCODING=utf-8` 或解码契约保证。
2. **模型加载波动大**：kokoro 冷加载实测 **38.3s**（首含 jieba 词典缓存构建）、
   随后实测 **26s / 23s** 量级；qwen3 加载 13~21s。宿主超时按 §2 建议 ≥180s，
   不要按最好情况给。
3. **显存门槛**：qwen3 需空闲 3500 MiB、kokoro 800 MiB，不足直接
   `ModelLoadError`（exit 1）；GPU 被其他推理占用时宿主会观察到加载变慢或失败。
4. **串行**：同一 GPU 的合成是串行队列。**宿主侧应保证同一时刻只跑一个服务
   实例做合成**（两个实例不会排队互相等待，而是各自加载、抢显存）。
5. **路径**：服务按 `--base-dir`（默认 voice-output）解析相对路径；
   宿主传 `-o` 用绝对路径最稳。

## 8. 验收与回归（宿主侧可随时重跑）

```powershell
# 宿主视角一致性验证（stdlib-only，不 import tts_service；18 项断言）
.venv\Scripts\python.exe tools\verify_host_integration.py
#   --skip-interactive     跳过交互协议（省一次模型加载）
#   --python / --config    指定服务解释器与配置

# 服务侧自有回归（与宿主无关，作为上游健康基线）
.venv\Scripts\python.exe tools\test_service.py        # 假模型，秒级
.venv\Scripts\python.exe tools\verify_cli.py          # CLI 交互与一次性（真实模型）
.venv\Scripts\python.exe tools\verify_backend.py --config config/service-kokoro.json
```

2026-09-24 验收记录（kokoro 配置）：say 含加载 26s（stdout 单行路径 + RIFF 头 +
stderr 观测行）、status JSON 契约、play 0/1 退出码、配置错误 exit 2、
交互握手 → `→ path` 回执 → `:q` exit 0，共 **18 项断言全绿**。

## 9. 已知缺口与路线图

| 缺口 | 影响 | 路线 |
| --- | --- | --- |
| **HTTP API 未实现** | 宿主只能走子进程；远端宿主不可用 | 上游调研报告的终态是独立 HTTP 服务（OpenAI 兼容 `/v1/audio/speech`）；落地后宿主切换只需换传输层，退出码/观测语义平移 |
| 交互协议是文本行 | 够用但脆（靠 `→` 前缀与提示符约定） | HTTP 落地后建议宿主切 JSON；文本协议保留给开发调试 |
| 音频字节不出进程 | 宿主拿不到 wav 字节流（只有本机路径） | 同机集成不需要；远端需求随 HTTP 一并解决 |

## 10. 宿主侧工具注册建议（`agent_tools` 骨架）

上游按 `BaseTool` 模式包一层即可（stdlib `subprocess`，与 `command_tools` 同款）：

```python
from agent_tools.base import BaseTool, ToolPermission, ToolResult

class TtsSayTool(BaseTool):
    name = "tts_say"
    description = "把文本合成为本地 wav 并返回文件路径（本地 TTS 服务，GPU 串行）"
    permission = ToolPermission.LOCAL_WRITE   # 写本机产物目录，无网络外发
    parameters_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "待合成文本（≤2000 字）"},
            "speaker": {"type": "string", "description": "音色，缺省用配置默认"},
        },
        "required": ["text"],
        "additionalProperties": False,
    }

    def run(self, arguments, context=None):
        import subprocess
        proc = subprocess.run(
            [VENV_PY, "-m", "tts_service.cli", "--config", CFG,
             "say", arguments["text"], "-o", OUT_WAV],
            capture_output=True, text=True, encoding="utf-8",   # §2 要点 2
            timeout=180.0,                                       # §2 超时建议
        )
        if proc.returncode == 0:
            return ToolResult.ok({"wav": proc.stdout.strip()})
        if proc.returncode == 3:
            return ToolResult.fail("TTS 繁忙，请稍后重试")        # §5 语义表
        return ToolResult.fail(f"TTS 失败(rc={proc.returncode}): {proc.stderr.strip()[-200:]}")
```

多轮高频场景把 `run()` 换成持有常驻 `interactive` 子进程的实现（§3 行协议），
加载成本从每轮一次摊平为进程生命周期一次。
