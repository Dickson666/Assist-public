# 更新日志（CHANGELOG）

本文件记录公开版本的变更，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 `VERSION` 里的语义化版本号（主版本.次版本.修订号）。

## [0.1.0] - 2026-12-31

首个公开版本（单条初始提交）。此前没有公开版本，因此以下内容全部记为 Added。

### Added

- **主路径（只用 Python 标准库）**
  - `chat.py`：CLI 入口与 `/` 命令路由。
  - `harness/`：运行循环、会话与消息流、挂起与恢复、流式与翻译适配。
  - `agent/`：协议、权限分级、trace、错误、工作区安全与任务编排（`task_*.py`）。
  - `agent_tools/`：工具框架与内置工具（文件、命令、Git、GitHub、Web、视觉、记忆、
    备忘、计算等）；搜索实现拆为 `agent_tools/web_search/` 包（`foundation` /
    `providers` / `routing` / `ranking`）。
  - `prompt/`、`persona/`、`skills/`、`memory/`：提示词资源、人格、Skill 与记忆。
  - `cost/`：价格表、费用计算与汇总。
  - `web/`：内置单页 GUI（标准库 HTTP 服务）。
  - `runtime_assembly.py` / `runtime_prompt.py` / `time_context.py`：入口共用的运行时装配。
- **前端与 Web 后端（唯一的第三方依赖例外）**
  - `webapp/backend/`：FastAPI 服务；`webapp/frontend/`：Vite + React 界面。
- **语音（可选，默认关闭）**
  - `voice/voice-input/`：ASR 侧脚本、`asr_service` 插件包与管线模块。
  - `voice/voice-output/`：TTS 服务与工具脚本。
  - 外部运行时（FunASR / SenseVoice / Kokoro）与模型权重需自备；
    测试用语音样例由 `voice/voice-input/download_audio.py` 本地按需取回，
    派生夹具在运行时合成。
- **配置与仓库元文件**
  - `config.example.json`：公开默认配置（正式模式、语音默认关闭、默认 provider 为
    deepseek）；`config.json` 与 `.env` 不入库，缺失时自动回退读模板。
  - `.env.example`：环境变量模板（只有占位值，与代码实际读取的变量名对齐）。
  - `VERSION`：版本号单一来源（`pyproject.toml` 从它读取）。
  - `LICENSE`（MIT）、`SECURITY.md`、本文件。
- **公开文档**
  - `README.md`（入口）、`AGENTS.md`（开发与 agent 约定）、
    `docs/development-progress.md`（能力现状）、`docs/config-reference.md`（配置项参考），
    以及 `voice/` 子项目下的现状说明与使用文档。
- **开发脚本、测试与任务集**
  - `tools/`（自检 `preflight.py`、无绝对路径/个人标识守卫 `check_no_abs_paths.py`、
    Level 3 回归驱动等）、`tests/`（`python -m unittest discover -s tests`）、
    `level3_tasks/`。
  - 真实 LLM 冒烟由 `RUN_LLM_TESTS=1` 门控、真实语音烟测由 `RUN_VOICE_TESTS=1` 门控，
    默认跳过且不产生费用。

### 第三方许可与条款

- 本仓库自身代码采用 MIT License（见 `LICENSE`）。
- `skills/frontend-design/SKILL.md` 改编自 anthropics/skills 的 frontend-design
  （Apache-2.0），许可与修改声明见同目录的 `LICENSE.txt`、`NOTICE.txt`。
- `webapp/` 依赖 FastAPI、Vite（均为 MIT）；`requirements.txt`、`constraints.txt`、
  `uv.lock`、`package-lock.json` 只列依赖版本，不随仓库分发其源码。
- Web 搜索主源（`baidu_qianfan` / `doubao` / `bocha` / `tavily` / `brave` / `serper` / `exa`）
  与免 Key 兜底链（网页抓取）各自的条款见 `README.md`「第三方条款」；
  `bing_rss` 因条款限定个人非商业用途，不在默认链上。
- 测试用语音样例（OpenAI Whisper 的 `jfk.flac`，Whisper 项目 MIT License）与语音模型权重
  均**不随仓库分发**。
