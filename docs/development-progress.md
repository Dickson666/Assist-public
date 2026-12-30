# 开发进度与已完成能力

本文件记录当前版本具备的能力与已知限制。当前版本见 `VERSION`（`0.1.0`）。

## 一、当前能力

### 运行循环与工具

- CLI 入口 `chat.py`；Web UI 主推 `webapp/`（FastAPI + Vite，`tools/start_gui` 启动），
  另带标准库单页 GUI `web/server.py`（无需 Node）。
- `harness/` 的 `LoopEngine` / `HarnessSession` / `HarnessRunner`：工具调用循环、静态前缀、
  消息流会话记录、trace、成本归因、挂起与恢复。
- 内置工具：文件、命令、Git、GitHub、Web 搜索/抓取、视觉、备忘、计算、重要记忆、
  Trace、任务编排（统一 `task` 工具）。
- 权限策略：`read_only` / `local_write` / `external_call` / `destructive`；
  命令按内容动态分级，破坏性动作需要人工确认。

### 搜索

- 搜索实现已拆为 `agent_tools/web_search/` 包（基础契约、provider、路由/限速/缓存、排序）。
- 搜索链可通过 `config.example.json` 的 `search` 段配置：
  - 带 Key 主源：`baidu_qianfan` / `doubao` / `tavily`（缺 Key 自动跳过）。
  - 免 Key 链：`bing` / `sogou` / `so360`；`bing_rss` 因条款限制**不在默认链**。
  - 没有任何带 Key 主源时，结果会明确标记 `keyless_only=true` 并提示未配置搜索 Key。

### 编排、记忆与多模式

- `/task`、`/run-file` 与 `task` 工具提供单轮任务编排；支持后台运行、进度分片落盘、
  跨进程互斥与安全点恢复。
- 重要记忆、会话记忆、人格、Skill 与多模式（模板自带 `default` / `voice`）。
- 会话记录已是消息流 schema：工具往返逐字节回放，不做截断。

### 语音（可选）

- `voice/voice-input/`（ASR）与 `voice/voice-output/`（TTS）提供可选语音通道，
  由 `voice_host.py` 以子进程 + 文本行协议消费。
- 外部运行时（SenseVoice / Kokoro 与模型权重）不随仓库发布，默认关闭。

### 可观测性与运行环境

- trace、完整对话、成本三类落盘；`/trace`、`/cost` 查询。
- 容器运行入口（`Dockerfile` / `docker-compose.yml`）：凭证只在运行时注入，
  `.env` 不进入镜像。
- 主路径只用 Python 标准库；`webapp/` 例外。

## 二、模块架构（现状）

- **入口层**：`chat.py`（CLI）、`web/server.py`（内置单页 GUI）、
  `webapp/`（FastAPI 后端 + Vite 前端）。
- **三入口共用装配**：`runtime_assembly.py`（运行时/注册表/模式/收尾钩子组装）、
  `runtime_prompt.py`（本机事实并入工具使用 prompt）、`time_context.py`（当轮时间戳）。
- **运行循环**：`harness/`（`LoopEngine`、`HarnessContext`、`HarnessSession`、
  `HarnessRunner`、挂起与恢复、事件、协议、会话记录翻译）。
- **执行与安全**：`agent/`（工具协议、权限策略、trace、错误、任务编排、工作区监测），
  `agent_tools/`（工具注册表与内置工具）。
- **搜索**：`agent_tools/web_search/`（contract/HTTP/DOM 基础、provider、路由与限速缓存、
  去重排序与引用编号）；`web_tools.py` 只保留工具壳与兼容导出。
- **记忆 / 人格 / Skill**：`memory/`、`persona/`、`skills/`、`prompt/`。
- **Web 端**：`webapp/backend/app/`（服务、会话、管理后台、WebSocket）、
  `webapp/frontend/src/`（React 组件与聊天状态）。
- **成本与观测**：`cost/`（价格表、计算、累计、汇总）、trace/对话/成本 JSONL 落盘。
- **语音（可选）**：`voice_host.py` 以子进程协议接入 `voice/voice-input/` 与
  `voice/voice-output/`；推理运行时与模型权重不随仓库发布。

## 三、公开版本的约定与边界

仓库对外呈现的状态，按主题列在这里（写现状，不按时间排序）：

- **版本**：`VERSION` 是版本号唯一来源（`pyproject.toml` 从它读取），当前 `0.1.0`。
- **配置**：公开默认是 `config.example.json`（正式模式、语音默认关闭、默认 provider 为
  deepseek）；`config.json` 与 `.env` 不入库，缺失时自动回退读模板；环境变量模板是 `.env.example`。
- **搜索**：搜索链由 `search` 段配置；`bing_rss` 不在默认链；没有任何带 Key 主源时显式提示。
- **凭证**：模型驱动的子进程不继承 `*_KEY` / `*_TOKEN` / `*_SECRET` / `*_PASSWORD` /
  `*_CREDENTIAL` 环境变量。
- **文档**：公开文档只有 `README.md`、`AGENTS.md`、本文件与 `docs/config-reference.md`；
  许可为 MIT（`LICENSE`）。
- **测试守卫**：绝对路径与个人标识扫描（`tools/check_no_abs_paths.py` +
  `tests/test_public_hygiene.py`）、发布元文件守卫（`tests/test_release_meta.py`）、
  模板 / 配置文档 / 死键一致性守卫（`tests/test_public_config.py`）。
- **代码结构**：搜索实现在 `agent_tools/web_search/` 包；三个入口共用
  `runtime_assembly.py` / `runtime_prompt.py`；挂起恢复在 `harness/resume.py`，成本汇总在
  `cost/aggregate.py`。

## 四、验证现状

- 全量单元测试入口：`python -m unittest discover -s tests -v`。
  - 公开整理时全量通过；真实 LLM 冒烟（`RUN_LLM_TESTS=1`）与真实语音烟测
    （`RUN_VOICE_TESTS=1`）按设计默认跳过。
  - 用例数量随开发变化，不在文档中写死数字。
- 本地自检：`python tools/preflight.py --no-network`（不联网、不花钱）。

**Level 3 评测只做过一批实测**：

- `level3_tasks/` 共 5 个任务，单批次（2026-09-16，Windows，`deepseek-v4-flash`，批次 run6）
  5 个任务全部 `status=completed`；
- 其中 `read_only_summary` 的期望文件与验收命令为空，空跑即过，因此它的 completed
  不代表模型做了实际工作；
- 该批次 59 次模型调用，加权缓存命中率 0.944；这是单次实测，不是多批次均值。
- 未做连续多批回归、通过率/方差聚合、LLM judge 软性指标；编排路径没有真实 LLM 长任务回归。

## 五、已知限制（摘要）

- **不内置操作系统级沙箱**：路径守卫与命令分级都在应用层；子进程内部不受守卫覆盖。
- **出网无限制**：没有网络出口限制或域名白名单。
- **`python` 前导命令归 `local_write` 并自动放行**：模型写的 Python 代码可以自动执行。
- **凭证清洗只看环境变量名**：不能阻止子进程读磁盘上的 `.env` 等文件。
- **验证回路默认关闭**（`agent.verification.enabled=false`）。
- **无 MCP / 浏览器工具**；任务编排串行、同一时刻只允许一次、递归默认 `max_depth=1`。
- **语音通道需自备运行时**；没有 VAD 与 barge-in。
- **编排 `max_cost_usd` 只注记、不强制**。
- **免 Key 搜索是网页抓取**，可能因对方改版/风控失效；稳定性依赖带 Key 主源。

完整安全边界与限制以 `README.md`「安全边界与已知限制」为准。
