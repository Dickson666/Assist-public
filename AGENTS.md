# AGENTS.md

面向在本仓库工作的编码 agent。**本文件只写必须事先知道的硬约束**；架构与配置事实
以 `README.md`、`docs/development-progress.md` 与 `docs/config-reference.md` 为准。

## 一、项目定位

本地运行的 coding agent：模型在受控工具调用循环里决定下一步，harness 把每一步落成
消息流、trace 与成本记录；仓库内置文件 / 命令 / Git / GitHub / Web / 视觉 / 记忆 /
计算 / 任务编排等工具，以及记忆、人格、Skill、多模式、CLI 与两种 Web 入口。

主路径（`chat.py`、`harness/`、`agent/`、`agent_tools/`、`llm/`、`memory/`、`prompt/`、
`persona/`、`skills/`、`voice/` 的宿主侧）**只用 Python 标准库**；`webapp/` 的
FastAPI + Vite 是唯一例外，不要把它的依赖引到主路径。

## 二、关键入口

- `chat.py`：CLI 入口与 `/` 命令路由。
- `harness/`：运行循环（`LoopEngine` / `HarnessSession` / `HarnessRunner` / `runner` /
  `pending` / `resume` / `translation` / `events`）。
- `agent/`：协议、权限、trace、错误、任务编排（`task_*.py`）与工作区安全。
- `agent_tools/`：工具框架与内置工具；`agent_tools/web_search/` 是搜索实现包
  （`foundation` / `providers` / `routing` / `ranking`），`web_tools.py` 是工具壳与兼容导出。
- `prompt/`、`persona/`、`skills/`、`memory/`：提示词资源、人格与记忆。
- `cost/`：价格表、费用计算与汇总。
- `web/`：标准库单页 GUI（无需 Node）；`webapp/`：主推的 Web UI（FastAPI + Vite，
  `tools/start_gui.py` / `start_gui.sh` / `start_gui.bat` 启动）。
- `voice/voice-input/`、`voice/voice-output/`：可选 ASR / TTS 子项目；外部运行时与模型权重
  不随仓库发布。
- `tools/`、`tests/`、`level3_tasks/`：开发脚本、单元测试与 Level 3 任务集。
- `runtime_assembly.py` / `runtime_prompt.py` / `time_context.py`：三个入口共用的运行时装配与
  prompt 适配；它们放在根目录是为了避免服务端入口反向 import CLI 入口。

## 三、硬约束

- **不提交机器绝对路径**：路径字段支持 `~` 与 `$VAR` / `${VAR}`（`config.py` 的
  `expand_config_path`），Windows / macOS 共用一份配置。文档示例用 `<仓库根>`、`<你的 Python>`
  这类占位符。
- 文件工具输出统一 POSIX 分隔符，保证两平台模型可见输出一致。
- `.env` 与 `config.json` 属受保护路径（`workspace.protected_write_paths`），不要擅自改动。
- **`.env` / `config.json` 永不提交**；公开默认配置是受跟踪的 `config.example.json`。
  `config.json` 缺失时 `load_config` 会回退读模板。
- 平台相关用例用 `skipIf` 显式跳过，不要让它失败（如 Windows 符号链接权限）。
- 不要写死 API Key；缺 key 时启动即失败并给出可读提示。

## 四、运行与验证

- 全量测试：`python -m unittest discover -s tests -v`
  - 期望零 failures / 零 errors，允许少量按设计跳过的用例。
  - 真实 LLM 冒烟由 `RUN_LLM_TESTS=1` 门控，默认整类跳过（打开会调用真实 API 并产生
    费用）。真实语音烟测由 `RUN_VOICE_TESTS=1` 门控。
  - 文档里不写用例数；需要基线就自己跑一次。
- 本地自检：`python tools/preflight.py --no-network`（不联网、不花钱）；去掉 `--no-network`
  会做一次最小模型连通性检查。
- 受限沙箱里运行测试可能出现大量 `tempfile` 清理的 `PermissionError`，那是环境限制而非回归。
- `python` / `python3` 在某些 Windows 环境可能是 Store 占位符；使用可用解释器（如 `.venv`）。

## 五、配置与搜索链

- 公开配置模板是 `config.example.json`；每个顶层键都必须在 `docs/config-reference.md`
  里有逐项说明（`tests/test_public_config.py` 的 `ConfigDocCoverageTest` 守卫）。
  README 只放指路，不要再写配置表。
- `search` 段控制搜索链，`agent_tools/web_search/routing.py::create_search_engine()` 消费：
  - 默认免 Key 链是 `bing` / `sogou` / `so360`；**`bing_rss` 不在默认链**（条款限个人非商业用途）。
  - `search.providers` 的缺省（`null`）与 `[]` 语义不同：前者用内置默认顺序，后者表示
    不要任何带 Key 主源。
  - `search.throttle_seconds` 是基准间隔，搜狗 / 360 按倍率缩放；写错的 provider 名在构造期报错。
  - 没有任何带 Key 主源时 `web_search` 返回 `keyless_only=true` 并明确提示未配置搜索 Key。
- 模板没有 `mediator` 段；不要根据旧文档把它加回去。

## 六、安全边界

- 本仓库**不内置操作系统级沙箱**：路径守卫是应用层词法校验，命令风险分级是字符串解析，
  子进程内部不受守卫覆盖。
- `command` 按内容动态分级；判不准会判 `destructive`，破坏性动作需人工 `/confirm`。
- 模型驱动的子进程会剔除 `*_KEY` / `*_TOKEN` / `*_SECRET` / `*_PASSWORD` / `*_CREDENTIAL`
  环境变量，但不会阻止子进程读取磁盘上的文件。
- 完整边界与已知限制见 `README.md`「安全边界与已知限制」。

## 七、文档约定

- 公开文档只有：
  - `README.md`（入口）
  - `AGENTS.md`（本文件）
  - `docs/development-progress.md`（开发进度与已完成能力，只写现状）
  - `docs/config-reference.md`（配置项参考）
- 不要在公开仓库里新增内部报告、路线图或历史工作记录；需要时更新
  `docs/development-progress.md` 的现状描述。
- 文档里的行号、§ 编号容易漂移；用符号名检索（如 `LoopEngine`、`load_config`）。
- 配置项的逐项说明只写在 `docs/config-reference.md`（由 `tests/test_public_config.py`
  与 `config.example.json` 对齐），改模板必须同步改那份文档。
