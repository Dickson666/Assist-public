# Agent Assist

本地运行的 coding agent：模型在受控的工具调用循环里自己决定下一步，harness 把每一步落成可复盘的
消息流与 trace，并内置文件 / 命令 / Git / GitHub / 搜索 / 视觉 / 记忆 / 技能 / 任务编排等工具。

主路径（CLI、harness、工具层）只用 Python 标准库；`webapp/` 的 FastAPI + Vite 是唯一例外。

> **先看边界**：本仓库不内置操作系统级沙箱，护栏都在应用层。要隔离就放进容器里跑，见
> 「[安全边界与已知限制](#安全边界与已知限制)」。

## 特性

- **可复盘的循环**：`harness/loop.py` 的 `LoopEngine` 把每一步落成消息流 + trace + 成本；会话记录
  是消息流（工具往返逐字节回放、不截断），每一步都能逐行查证。
- **工具内置、schema 进静态前缀**：文件、命令、Git、GitHub、`web_search` / `web_fetch`、视觉、
  备忘、计算、记忆、Trace、`task` 编排。不做逐轮工具选择——前缀稳定，跨轮前缀缓存才有效。
- **权限四档 + 破坏性确认**：`read_only` / `local_write` / `external_call` / `destructive`；`command`
  按内容动态判级（判不准就判 `destructive`），破坏性动作挂起等 `/confirm`，可跨进程恢复。
- **记忆 / 人格 / Skill / 多模式**：重要记忆库、会话结束后的人格更新、6 个内置 Skill
  （`coding-tdd` / `debug-failing-test` / `inspect-codebase` / `update-docs` / `create-skill` /
  `frontend-design`）；`agent_modes` 定义每套模式的提示词、工具与权限。
- **两种界面**：`webapp/`（主推的 Web UI，FastAPI + Vite，`tools/start_gui` 启动，带工具卡片 /
  模型与 provider 切换 / 管理后台）与 `chat.py`（终端对话）；另带一个标准库单页 GUI
  `web/server.py`（无需 npm）。
- **语音（可选，默认关闭）**：`voice/voice-input/`（ASR）与 `voice/voice-output/`（TTS）经
  `voice_host.py` 以子进程协议接入；运行时与模型权重需自备。

## 快速开始

需要 Python 3.10+；终端对话与工具层不需要 `pip install`。

### 1. 配置

```bash
cp config.example.json config.json   # 也可以不复制：config.json 缺失时自动回退读模板
```

把 provider 的 key 写进 `.env`（`.env` 与 `config.json` 都在 `.gitignore` 里；变量名与占位值见
[`.env.example`](.env.example)）：

```dotenv
DEEPSEEK_API_KEY=sk-...   # 默认 provider=deepseek；nvidia 用 NVIDIA_API_KEY，chatgpt 用 OPENAI_API_KEY
# GITHUB_TOKEN=...        # 可选，只有 github 工具需要
```

```bash
python tools/preflight.py --no-network   # 自检：解释器 / 配置 / 凭据 / 语音，不联网、不花钱
```

缺 key 时启动会在第一步停下并说明缺哪个环境变量（退出码 1），不会等到第一次请求才抛堆栈。

### 2. 终端对话

```bash
python chat.py     # CLI，带工具调用；/trace、/cost、/task、/confirm 等命令
```

### 3. Web UI

主推的图形界面是 `webapp/`（FastAPI 后端 + Vite 前端）。首次准备一次即可：

```bash
uv sync                                          # 根 .venv：装 webapp 后端依赖（fastapi / uvicorn 等）
cd webapp/frontend && npm install && cd ../..    # 前端依赖（需要 Node/npm）
```

启动（同时起后端 8877 与前端 5173，Ctrl-C 一并退出）：

```bash
tools\start_gui.bat         # Windows
tools/start_gui.sh          # macOS / Linux（用根 .venv 的解释器）
python tools/start_gui.py   # 或跨平台用当前解释器（需要已装 uvicorn 与 npm）
```

打开 <http://127.0.0.1:5173>。端口可用 `GUI_BACKEND_PORT` / `GUI_FRONTEND_PORT` 覆盖。
没有 npm 时会只起后端，并有降级提示。

不想装 Node 时可以用标准库单页 GUI：

```bash
python web/server.py       # http://127.0.0.1:8765（可用 GUI_HOST / GUI_PORT 覆盖）
```

### 容器内运行

容器是当前最省事的一层隔离：`.dockerignore` 把 `.env`、`.venv/`、`data/`、`logs/` 排除在构建
上下文之外，密钥不进镜像、只在运行时注入。

```bash
docker compose run --rm assist    # 以项目目录为工作区（/app，可写）起 CLI 对话
```

容器隔离的是宿主机上这个目录**以外**的一切。要更紧的边界就把源码挂只读、另挂一个可写卷，
并把 `config.json` 的 `workspace.root` / `allowed_write_roots` 指向那个卷。

## 配置

公开默认是 [`config.example.json`](config.example.json)（正式模式、语音默认关闭、默认 provider 为
deepseek）。**每个配置项的含义、取值范围与默认值见 [`docs/config-reference.md`](docs/config-reference.md)。**

`config.json` 只放本机改动（已在 `.gitignore` 里），模型 key 放 `.env`。

## 安全边界与已知限制

**已做到**：路径词法守卫（`..` 与符号链接消解、读写各有允许根、`.env` / `config.json` 受保护）；
命令按内容动态分级、判不准就判 `destructive`；破坏性动作必到人工 `/confirm`（非交互会停在确认处）；
模型驱动的子进程拿不到 `*_KEY` / `*_TOKEN` / `*_SECRET` / `*_PASSWORD` / `*_CREDENTIAL` 环境变量；
命令超时 60s、输出按上限截断；每步都有 trace 与成本可查。

**已知限制**：

1. 护栏只作用于工具参数与命令的起始 cwd，**子进程内部不受覆盖**（`cd ..`、`shutil.rmtree` 都过得去）。
2. 出网不受限制，也没有域名白名单。
3. `python` 前导的命令归 `local_write` 并自动放行：模型写的 python 代码可以自动执行。
4. 凭证清洗只看环境变量名，挡不住子进程读磁盘上的 `.env` 等文件。
5. 验证回路默认关闭（`agent.verification.enabled=false`）。
6. 没有 MCP 与浏览器工具，能力就是仓库内置这些。
7. 编排串行、同一时刻只允许一次，递归默认 `task.max_depth=1`；`max_cost_usd` 只注记不强制；
   `/task` 路径不读 `agent.max_tool_result_chars`。
8. 语音通道可选，需自备 SenseVoice / Kokoro 与模型权重；没有 VAD 与 barge-in。
9. 免 Key 搜索是网页抓取，对方改版或风控就会失效（见下节）；配一个带 Key 主源才稳定。
10. 评测规模很小：`level3_tasks/` 只有 5 个任务，只做过单批次实测（2026-09-16，Windows，
    `deepseek-v4-flash`：5 个任务 `completed`，其中 4 个 TDD 任务验收通过；
    `read_only_summary` 的期望文件与验收命令都为空，空跑即过）。样本只有这一批。

## 许可

[MIT](LICENSE)。本仓库的 MIT 许可只覆盖自身代码，不覆盖下节的第三方服务、数据源与模型权重。

## 第三方条款

主路径只用标准库；`webapp/` 的 FastAPI 与 Vite 为 MIT。

- **`skills/frontend-design/SKILL.md`** 改编自
  [anthropics/skills 的 frontend-design](https://github.com/anthropics/skills/tree/main/skills/frontend-design)
  （Apache-2.0，见同目录 `LICENSE.txt` / `NOTICE.txt`）。
- **语音运行时与模型权重**（SenseVoice / Kokoro）需自备；测试样例用
  [OpenAI Whisper 的测试固件](https://github.com/openai/whisper/blob/main/tests/jfk.flac)
  （MIT，Copyright (c) 2022 OpenAI；录音为 1961 年肯尼迪就职演说，美国政府作品/公有领域）。
- **Web 搜索**：带 Key 主源按各家条款与计费规则使用。免 Key 兜底链 `bing` / `sogou` / `so360`
  是网页抓取，需遵守站点条款与 `robots`，仓库按源限速（`search.throttle_seconds`）。`bing_rss`
  的版权声明限定「个人非商业用途、在 RSS 聚合器中呈现必应结果」，其他用途需微软书面许可，因此
  不在默认链——要用的部署自己写进 `search.keyless_providers` 并确认合规。没配搜索 Key 时结果里
  会写明 `未配置搜索 API Key`（`keyless_only=true`）。
- **模型服务**：只调用你自备 key 的公开 API（DeepSeek、NVIDIA NIM），按其条款使用与计费。

## 文档入口

| 想看什么 | 看这里 |
| --- | --- |
| 能力与验证现状 | [`docs/development-progress.md`](docs/development-progress.md) |
| 配置项逐项参考 | [`docs/config-reference.md`](docs/config-reference.md) |
| 跑测试、开发与 agent 约定 | [`AGENTS.md`](AGENTS.md) |
| 版本与变更 | [`CHANGELOG.md`](CHANGELOG.md)、`VERSION` |
| 安全与漏洞报告 | [`SECURITY.md`](SECURITY.md) |
