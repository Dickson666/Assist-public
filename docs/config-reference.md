# Config 配置说明

本文档解释 `config.json` 中每个配置项的含义、类型、默认值和建议取值范围。

> **配置文件从哪来（2026-11）**：`config.json` 是**本机工作配置**，
> 已进 `.gitignore`、**不再受 git 跟踪**；受跟踪的公开默认值是
> [`config.example.json`](../config.example.json)。`config.json` 缺失时
> `load_config` 会自动回退读模板（`config.resolve_config_path`），所以新克隆
> 不复制也能跑；两个文件都不存在时抛 `ConfigFileNotFoundError`，文案直接写着
> "复制模板"这一步。
>
> 本文说的**默认值**指"解析层缺键时的兜底"（`config.py` 里的 `get(...)`），
> 与模板里写的值**不一定相同**——模板是一份推荐配置，不是兜底值。
> 首次运行自检：`python tools/preflight.py`（只报环境变量名，不打印 key 值）。
>
> 配置项的逐项说明只写在本文件里（README 只放指路）。模板的每个顶层键都必须在本文件
> 有对应说明，由 `tests/test_public_config.py` 的 `ConfigDocCoverageTest` 断言：
> 改模板时同步补这里。

## 顶层模型配置

### `llm_provider`

- 类型：`string`
- 必填：是
- 当前可用值：`deepseek`、`chatgpt`、`nvidia`
- 含义：主模型供应商。
- 使用位置：`create_llm(config, role="primary")`
- 建议：普通开发阶段使用当前已有配置即可。

### `llm_model`

- 类型：`string`
- 必填：是
- 可用值：取决于 `llm_provider` 支持的模型名。
- 含义：主模型名称，用于普通回复、工具调用决策、工具结果整合和强制最终回复。
- 示例：`deepseek-v4-pro`

### `utility_llm_provider`

- 类型：`string`
- 必填：否
- 默认值：回退到 `llm_provider`
- 当前可用值：`deepseek`、`chatgpt`、`nvidia`
- 含义：后台工具模型供应商。
- 使用场景：记忆整理、人格更新等不直接面向用户的任务。

### `utility_llm_model`

- 类型：`string`
- 必填：否
- 默认值：回退到 `llm_model`
- 可用值：取决于 `utility_llm_provider` 支持的模型名。
- 含义：后台工具模型名称。
- 示例：`deepseek-v4-flash`

## `models`

GUI 顶栏的**模型 / 供应商切换器**目录（`webapp` 入口；CLI 不参与，仍用顶层
`llm_provider` / `llm_model`）。整段可省略——省略时 GUI 只展示一条隐式条目
（当前配置的模型），不提供切换，行为与没有该段时一致。

### `models.default`

- 类型：`string`
- 必填：否
- 默认值：`catalog` 第一条
- 含义：目录里的默认项 id（启动时、以及持久化选择失效时的当前项）。
- 校验：指向目录外 id 会在**启动时**报错（`load_config` 抛 ValueError）。

### `models.catalog`

- 类型：`array`
- 必填：否
- 默认值：`[]`
- 含义：可选主模型条目，GUI 下拉框按数组顺序渲染。
- 条目字段：

| 字段 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `id` | string | 是 | 条目标识（持久化与接口都用它）；**不可重复**，空值/重复启动即报错 |
| `provider` | string | 是 | 供应商：`deepseek` / `chatgpt` / `nvidia`（不区分大小写）；其余值启动即报错 |
| `model` | string | 是 | 模型名，直接透给对应客户端 |
| `label` | string | 否 | 下拉框显示名；缺省回落到 `id` |
| `description` | string | 否 | 备注（当前仅在数据结构里，GUI 未展示） |

- 切换语义（三件事）：
  ① **只换 primary**（对话与工具决策）；utility / vision / mediator 仍只读各自
  配置段——后台模型刻意不随前台切换（`create_llm` 对非 primary 角色的覆盖直接
  抛错，见 `config.py:create_llm`）；
  ② 切换**热生效**：替换 `AgentService.primary_llm`，只影响后续 turn（进行中的
  轮次已持有自己的会话，不受影响）；
  ③ 选择**持久化**在 `data/model_switch.json`（`runtime.test_mode` 下切
  `data/test_model_switch.json`），重启后仍记得；文件损坏 / id 不在目录里时
  静默退回默认项，启动不被打败。
- **刷新模型列表**（`POST /api/models/refresh`）：供应商的模型集会变（新上架 /
  下架），手写目录会过期，因此 GUI 顶栏提供「刷新」按钮——按 provider 查
  OpenAI 兼容 `GET {base_url}/models`（实现
  `llm/base.py:OpenAICompatibleLLM.list_models`，只用标准库；入口
  `llm/catalog.py`），结果**合并**进下拉：
  - 发现条目与手写条目按 (provider, model) 与 id 双重去重（config 条目优先）；
  - 一次成功的查询**整个替换**该 provider 的发现集（下架的模型随之消失）；
    某个 provider 失败（缺 Key / 网络 / 结构异常）**保留它上次的发现**，
    报告 `ok: False` 带上原因——一次失败的刷新不会擦掉已有列表；
  - 发现集落盘 `data/discovered_models.json`（测试模式切
    `data/test_discovered_models.json`），损坏视为空；删掉即回到手写目录；
  - 默认查询目录里出现过的 provider，请求体可显式指定。
  注意 DeepSeek 的 `/models` 回传的是**服务端别名**（如 `deepseek-flash`），与请求名
  （`deepseek-v4-flash`）不同；选它发起请求可用，记账侧 `cost/pricing.py` 的别名表已覆盖。
- **`config.example.json` 的目录只保留实测可调用的条目**；供应商的模型集会变，
  要加自己的模型请先在 GUI 顶栏刷新一次 `/models`，确认它真能应答。
- 实现落点：`model_switch.py`（目录 / 当前项 / 持久化 / 刷新合并）、
  `llm/catalog.py`（供应商查询）、`webapp/backend/app/models.py`
  （`GET /api/models`、`POST /api/models/select`、`POST /api/models/refresh`）、
  `webapp/frontend/src/components/ModelPicker.tsx`（选择器 + 刷新按钮）。
- 示例（与 `config.example.json` 一致）：

```json
"models": {
  "default": "deepseek-flash",
  "catalog": [
    {"id": "deepseek-flash", "label": "DeepSeek V4 Flash", "provider": "deepseek", "model": "deepseek-v4-flash"},
    {"id": "deepseek-pro", "label": "DeepSeek V4 Pro", "provider": "deepseek", "model": "deepseek-v4-pro"},
    {"id": "nvidia-nemotron-3-5-lightning", "label": "Nemotron 3.5 Lightning 30B-A3B", "provider": "nvidia", "model": "nvidia/nemotron-3.5-lightning-30b-a3b"},
    {"id": "nvidia-nemotron-3-ultra", "label": "Nemotron 3 Ultra 550B-A55B", "provider": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b"}
  ]
}
```

## `reasoning`

控制模型推理模式和响应后处理。当前主要用于 DeepSeek；其他供应商暂不读取该段配置。

DeepSeek 官方 Chat Completions 文档使用 `thinking: {"type": "enabled|disabled"}` 控制 thinking mode，并用 `reasoning_effort` 调整推理强度。Thinking mode 下推理内容位于响应的 `message.reasoning_content`，最终答案仍位于 `message.content`。

实现约定：

- 主流程只使用后处理后的 `message.content`；`reasoning_content` 不参与工具 JSON 解析、最终回复生成或 mediator 协议解析。
- 当供应商返回 `reasoning_content` 时，`CostTrackingLLM` 会把它作为独立字段写入 cost JSONL。
- Agent 工具决策 trace 会把 `reasoning_content` 写入对应 `llm_decisions` 条目，便于排查模型推理和工具协议问题。
- 工具调用 JSON 始终要求 `intent` 字段，用于展示给用户看的工具调用意图。`intent` 不使用 `reasoning_content` 回填，避免隐藏思考进入用户可见文本。
- 当 `reasoning.mode = enabled` 时，工具调用 prompt 不再要求模型在 `tool_call` JSON 中生成 `reason`；trace 和 `tool_calls.reason` 使用 `reasoning_content`。当 reasoning 未启用时，模型仍需要在 `tool_call` JSON 中生成简短 `reason`。
- 如果模型把 `<think>...</think>` 混入 `message.content`，`strip_inline_thinking` 会在主流程使用前移除这部分内容。

### `reasoning.mode`

- 类型：`string`
- 默认值：`disabled`
- 可用值：`disabled`、`enabled`、`provider_default`
- 含义：
  - `disabled`：请求 DeepSeek 使用非 thinking 模式。当前 Agent 默认使用该值，以提高 JSON 工具协议稳定性。
  - `enabled`：请求 DeepSeek 使用 thinking 模式。
  - `provider_default`：不在请求中发送 `thinking` 字段，使用供应商默认行为。

### `reasoning.effort`

- 类型：`string | null`
- 默认值：`null`
- 可用值：`low`、`high`、`max`、`null`
- 含义：传给 DeepSeek 的 `reasoning_effort`。仅当 `reasoning.mode` 不是 `disabled` 且该值非空时发送。
- 当前建议：工具调用协议稳定性优先时保持 `null`。

### `reasoning.response_postprocess`

- 类型：`string`
- 默认值：`strip_inline_thinking`
- 可用值：`content_only`、`strip_inline_thinking`
- 含义：
  - `content_only`：只使用响应中的 `message.content`，忽略 `reasoning_content`。
  - `strip_inline_thinking`：在 `content_only` 基础上，额外移除 `<think>...</think>` 形式的 inline thinking 内容。
- 当前建议：Agent 工具调用场景使用 `strip_inline_thinking`，避免 thinking 内容污染 JSON 协议。

## `agent`

控制单轮 Agent 运行时的工具调用策略。

### `agent.max_tool_steps`

- 类型：`integer`
- 默认值：`10`
- 建议范围：`1` 到 `20`
- 含义：单轮用户输入中最多允许执行多少步工具循环。
- 影响：
  - 值越大，Agent 越能完成多步任务，但成本、延迟和失控风险也更高。
- 当前建议：一般使用保持 `10`；如果希望严格控制成本，可降到 `3` 到 `5`。

### `agent.max_same_tool_calls`

- 类型：`integer`
- 默认值：`1`
- 建议范围：`1` 到 `3`
- 含义：同一个工具使用相同参数在单轮输入中最多可被调用多少次。
- 影响：用于阻断完全重复的工具调用循环；同一工具使用不同参数仍可连续调用，例如连续写入两个不同文件。
- 当前建议：保持 `1`，除非后续支持更强的任务计划和工具调用去重。

### `agent.max_tool_result_chars`

- 类型：`integer`
- 默认值：`4000`
- 建议范围：`1000` 到 `12000`
- 含义：工具观测回填进上下文前的最大字符数；该值由 harness 在把工具观测写入
  上下文之前统一截断，而不是由调用方各自截断。
- 影响：
  - 值太小可能截断关键信息。
  - 值太大会明显增加 token 消耗。
  - **跨轮历史已不再截断（2026-10，schema v3）**：本配置只管**轮内观测**截断——写进消息流的
    就是截断后的 wire 版本，被截掉的完整输出进 `raw` 旁路（永不回放、只审计）。此前跨轮历史
    另有一套独立预算（工具结果缺省 `4000` / 参数缺省 `2000`，`harness/conversation.py`），
    随记录层改为**消息流**已全部删除：回放必须逐字节一致。
  - **另一处相邻口径**：`/task` 任务路径的轮内截断走 `TaskSession` / `TaskOrchestrator`
    的缺省 `4000`（真实装配点 `agent/task_service.py::build_orchestrator` **未透传本配置**；
    `chat.py` 的 `orchestrator_factory` 现只是测试注入口）。也就是说本配置目前
    只影响**主聊天循环与 Web 两入口**的轮内观测截断；要对齐需显式透传。
- 当前建议：`3000` 到 `6000`。

### `agent.continuation_tool_steps`

- 类型：`integer`
- 默认值：`2`
- 建议范围：`1` 到 `5`
- 含义：当工具调用达到 `max_tool_steps` 上限并由用户确认继续后，最多额外允许多少次工具执行。
- 影响：
  - 值越大，确认继续后 Agent 能完成更多后续步骤。
  - 值太大可能导致成本和等待时间不可控。
- 当前建议：`1` 到 `2`。

### `agent.compaction_max_tokens`

- 类型：`integer`
- 默认值：`0`
- 建议范围：`0`（用默认 256k）或 `96000` 到 `512000`
- 含义：会话记录（`ConversationLog`）里"尚未被摘要替代的原文"的估算 token 数达到
  该值时就触发一次跨轮压缩（`post_turn._needs_compaction`）。`0` = 用翻译层默认
  `DEFAULT_MAX_TOKENS`（256k）。
- 影响：
  - 2026-10 起工具往返（参数 + 结果）进入跨轮历史，`kept_tokens` 判据一并计入
    （否则加了工具历史后预算永远算不满、压不动）；
  - 压缩判定已与 `memory.maintenance_enabled` **解耦**：有会话记录时按本阈值照常
    触发（test_mode 下也生效），否则历史只增不减、迟早撞模型窗口；
  - 阈值与模型上下文窗口脱钩：实测 deepseek-v4-flash 上下文 1M token，256k 偏
    保守；调大让压缩更晚触发（省摘要费用、费缓存），调小则相反。
- 当前建议：保持 `0`（256k）；观察 `kept_tokens` 与真实窗口后按需调整。

### `agent.streaming_enabled`

- 类型：`boolean`
- 默认值：`false`
- 含义：LLM 流式增量事件开关（GUI 会消费这些增量）。开启后 LoopEngine
  走 `respond_streaming` 流式路径，把模型输出增量经 `event_sink` 以 `llm_delta`
  事件实时外发（sink-only，不进事件表），并经 `ProgressBackfill` 转成
  `assistant_delta` 阶段的 `ProgressEvent`。
- 影响：
  - `false`（默认）时行为与从前逐字节一致：仍走非流式 `respond`，事件流无增量。
  - 开启后聚合出的 `LLMResponse` 与非流式同构，决策 / 门禁 / 回灌 / 记账不受影响；
    流式请求体多 `stream_options.include_usage`（usage 随流末 chunk 下发，供应方
    未回时成本层按既有估算兜底）。
  - 回撤契约（失败重试与决策回撤）：只要本轮已流出的增量不是给用户看的
    终答（invalid 修复重试、native 工具轮的 content、mixed 决策、invalid 终局），
    就在 `decision` 之后补发一条 `reset` 增量，消费端据此清空半截文本。
  - 当前消费端状态：GUI 后端 `ws.py` 的 `QueueProgressSink` 已把该阶段升格为独立
    事件 `assistant_delta`，发送循环还会把成批到达的增量合并成一帧（合流节流，
    实测网络节奏下是空操作），前端 `useChat` 已消费（流式气泡 + `done` 权威替换 +
    `reset` / `stopped` / `error` 撤泡），并把 `kind="reasoning"` 的思考流单独成块
    展示（生成中展开、完成后折叠，不混进正文，且不随历史持久化）。CLI 侧已注入
    同一开关但**不消费增量**：`CliProgressSink` 会跳过没有 message 的进度事件
    （否则逐 token 增量会把 stderr 刷成空行），打字机效果经评审**决定不做**
    （理由：终端无法撤回文本，而 reset 契约与输出端改写都需要撤回能力），
    因此开启后 CLI 的可见输出与从前一致，只是底层改走 `respond_streaming` 请求路径。
- 使用位置：`config.py:AgentConfig.streaming_enabled` → `HarnessSession` →
  `HarnessRunner` → `LoopEngine`（构造参数链路，刻意**不进 LoopConfig**，避开
  `loop_config_from_dict` 持久化契约）。
- 当前建议：默认 `false`；需要 GUI 打字机时在 `config.json` 自行开启（实测值以
  `config.json` 为准）。

### `agent.verification.enabled`

- 类型：`boolean`
- 默认值：`false`
- 含义：是否开启“工具执行后的验证回路”。
- 影响：
  - 未启用时验证额度按 `0` 处理（即使 `agent.verification.max_retries` 配成非 0 也不会生效），等价于关闭。
  - 开启后，被验证工具执行失败时会把失败原因作为 system 消息回灌给模型，由模型在下一轮自行修复。
- 使用位置：`config.py:VerificationConfig.effective_max_retries()`，三个入口据此构造 `agent/verification.py:CommandFailureVerificationPolicy` 并注入 `HarnessSession`。
- 当前建议：默认 `false`；需要“命令报错不许声称完成”的约束时开启。

### `agent.verification.tool_names`

- 类型：`array[string]`
- 默认值：`["python_run"]`
- 含义：需要参与验证的工具名白名单。
- 影响：
  - 只有命中名单的工具观测会被验证，其它工具一律视为通过。
  - 当前产品实现读 `ToolObservation.data["exit_code"]`，非 `0` 即判定失败。
- 说明：验证策略只读工具观测、**不自己执行工具**（自己执行会形成嵌套循环，并绕过权限门禁与去重），真正的修复由模型在下一轮完成。
- 使用位置：构造 `CommandFailureVerificationPolicy(tool_names=...)`。

### `agent.verification.max_retries`

- 类型：`integer`
- 默认值：`1`
- 建议范围：`0` 到 `3`
- 含义：一次 turn 内验证不通过时最多回灌几次修复提示；映射为 `LoopConfig.max_verification_retries`。
- 影响：
  - `0` 表示关闭验证回路（与 `agent.verification.enabled = false` 等价）。
  - 每次不通过都会发出 `verification` 事件；额度用完后不再回灌提示，也不因此中断循环。
- 使用位置：`harness/loop.py` 的验证分支。
- 当前建议：`1` 到 `2`，避免模型在同一个失败命令上反复打转。

## `prompt`

控制 prompt 组装时的字符预算。

### `prompt.max_prompt_characters`

- 类型：`integer`
- 默认值：`0`
- 建议范围：`0`（不限制）或 `12000` 到 `40000`
- 含义：单次请求组装出的 messages 总字符上限，映射为 `PromptBudget.max_characters`。
- 影响：
  - `0` 表示不限制。
  - 裁剪只移除动态 section（`conversation_summary` / `important_memory` / `recent_message_*`），system / safety / 全量 tool schema 三段静态前缀不受影响，因此不破坏前缀缓存。（2026-09：`selected_skills` 已随技能选择下线，不再是可裁剪 section。）
  - 会话历史由 `HarnessSession` 在装配**之后**注入（见 `harness/context.py:insert_history_before_current_turn`），不属于 `prompt/builder.py` 的 section，因此**不受本预算裁剪**；历史为全量注入，不做窗口裁剪（裁剪会让窗口滑动、破坏前缀缓存）。
- 使用位置：三个入口通过 `TurnRequest.max_prompt_characters` 传入 `HarnessSession`，再由 `prompt/assembler.py:TemplatePromptAssembler` → `prompt/builder.py:PromptContextBuilder._apply_budget` 生效（WP4）。
- 当前建议：默认保持 `0`；需要控制 token 成本时从 `12000` 起调。

## `skills`

控制 Skill 文本的发现位置。

> **技能不参与自动选择**：`skills` 段只有 `roots` 有效——`max_selected_skills` /
> `disabled_skills` / `priority` 三个键若仍写在 `config.json` 里会被**忽略**
> （`config.py` 不读取它们，也不报错）。技能文本在 `skills/<名称>/SKILL.md`。

### `skills.roots`

- 类型：`array[string]`
- 默认值：`["skills"]`
- 含义：Skill 搜索根目录列表。
- 路径规则：
  - 相对路径按当前工作目录解析。
  - 每个 Skill 应位于 `<root>/<skill-name>/SKILL.md`。
- 影响：决定 CLI `/skills` 与 webapp 管理后台能看到哪些技能文本；**不再影响 prompt**。
- 示例：`["skills", "private-skills"]`

### ~~`skills.max_selected_skills`~~ / ~~`skills.disabled_skills`~~ / ~~`skills.priority`~~

- 这三个字段已从 `SkillConfig` 移除，`config.json` 里的残留键会被忽略。
- 想调整"技能行为"只能改技能文本本身（或改 `skills.roots`）。

## `workspace`

控制文件工具的安全边界。当前主要被 `file_list`、`file_read`、`file_search`、`file_write` 使用。

### `workspace.root`

- 类型：`string`
- 默认值：`.`
- 含义：工作区根目录。
- 路径规则：
  - 相对路径按程序启动目录解析。
  - 文件工具默认不允许访问该根目录之外的路径。
  - **跨平台**：所有路径字段都支持 `~`（用户目录）与 `$VAR` / `${VAR}`（环境变量，未设置时保持原样），因此 Windows 与 macOS 可以共用同一份 `config.json`，不需要按机器改代码（实现见 `config.py:expand_config_path`）。
- 当前建议：保持 `.`（提交的配置不要写某台机器的绝对路径）。

### `workspace.allowed_read_roots`

- 类型：`array[string]`
- 默认值：`["."]`
- 含义：允许读取的根目录列表。
- 路径规则：相对路径按 `workspace.root` 解析。
- 使用场景：限制 Agent 只能读项目内部分目录。
- 示例：

```json
["docs", "agent", "agent_tools"]
```

### `workspace.allowed_write_roots`

- 类型：`array[string]`
- 默认值：`["."]`
- 含义：允许写入的根目录列表。
- 路径规则：相对路径按 `workspace.root` 解析。
- 使用场景：限制 Agent 只能写入指定目录。
- 更安全的示例：

```json
["docs", "tests"]
```

### `workspace.protected_paths`

- 类型：`array[string]`
- 默认值：`[".env", "config.json"]`
- 含义：旧兼容字段，作为默认写保护敏感路径。
- 路径规则：相对路径按 `workspace.root` 解析。
- 影响：如果没有设置 `protected_write_paths`，该字段会作为写保护路径使用。

### `workspace.protected_read_paths`

- 类型：`array[string]`
- 默认值：`[".env"]`
- 含义：禁止读取的敏感路径。
- 路径规则：相对路径按 `workspace.root` 解析。
- 影响：即使某个路径位于 `allowed_read_roots` 内，只要命中 read protected path，读取也会被阻断。

### `workspace.protected_write_paths`

- 类型：`array[string]`
- 默认值：回退到 `workspace.protected_paths`，默认等价于 `[".env", "config.json"]`
- 含义：禁止写入的敏感路径。
- 路径规则：相对路径按 `workspace.root` 解析。
- 影响：即使某个路径位于 `allowed_write_roots` 内，只要命中 write protected path，写入也会被阻断。
- 建议包含：
  - `.env`
  - token / key 文件
  - 生产配置文件
  - 数据库文件

## `logging`

控制 trace、cost 和前台 progress 输出。

### `logging.trace_enabled`

- 类型：`boolean`
- 默认值：`true`
- 含义：是否写入 Agent trace 日志。
- 影响：关闭后不会写 `agent_traces.jsonl`，但运行结果仍正常返回。
- 当前建议：开发阶段保持 `true`。

### `logging.trace_path`

- 类型：`string`
- 默认值：`logs/agent_traces.jsonl`
- 含义：Agent trace JSONL 文件路径。
- 建议：放在 `logs/` 下，且 `logs/` 不进入 git。

### `logging.conversation_enabled`

- 类型：`boolean`
- 默认值：`true`
- 含义：是否写入完整 LLM 对话日志。
- 影响：开启后，每次 LLM 请求都会记录完整 `messages`、模型回复、reasoning 内容、usage、raw response 或错误信息。
- 当前建议：开发和测试阶段保持 `true`；生产或敏感环境可关闭。

### `logging.conversation_path`

- 类型：`string`
- 默认值：`logs/llm_conversations.jsonl`
- 含义：完整 LLM 对话 JSONL 文件路径。
- 建议：放在 `logs/` 下，且 `logs/` 不进入 git。

### `logging.cost_enabled`

- 类型：`boolean`
- 默认值：`true`
- 含义：是否写入 LLM cost 日志。
- 影响：关闭后仍会在当前进程内统计 cost event，但不会写入 JSONL 文件。
- 当前建议：开发阶段保持 `true`。

### `logging.cost_path`

- 类型：`string`
- 默认值：`logs/costs.jsonl`
- 含义：LLM cost JSONL 文件路径。
- 建议：放在 `logs/` 下，且 `logs/` 不进入 git。

### `logging.progress_enabled`

- 类型：`boolean`
- 默认值：`true`
- 含义：是否在 CLI 中显示前台进度事件。
- 影响：
  - `true`：使用 `CliProgressSink`，进度写入 `stderr`。
  - `false`：CLI 不显示进度。
  - 该开关对**任务编排路径同样生效**（2026-10 接线）：`/task`、`/run-file` 把同一个
    sink 经 `TaskOrchestrator(progress_sink=…)` 传下去——编排阶段行（规划 / 派发 / 把控 /
    结局，`stage="task"`）与工具循环行（`llm` / `tool` 等，`harness.events.ProgressBackfill`
    转出的 `LoopEvent`）都走这个出口；关掉它只影响显示，编排行为不变。
  - 编排的**跨进程进度**走 `task.state_path` 落盘文件，与显示开关无关，见该字段条目。
- 当前建议：CLI 开发阶段保持 `true`。

### `logging.session_log_dir`

- 类型：`string`
- 默认值：`data/sessions`
- 含义：**会话记录**（`harness.conversation.ConversationLog`）的落盘目录，一个会话一个文件 `<session_id>.jsonl`。
- 影响：
  - 该文件是 agent 在会话内的上下文来源：每轮把翻译后的历史（见下）注入到当前轮用户输入之前。
  - 也是可被外部采集的对话日志：一行一条**记录**，`type` 为 `session` / `message` / `turn` / `compact` / `retract`（缺省视为 `message`）；**schema v3 = 消息流**——`message` 一行一条消息（`seq / ts / session_id / turn / branch / message`，`message` 是下发给模型的 wire 原样，可带 `raw` 旁路原文），`turn` 是轮标记（`turn / status / stop_reason / trace_id`，同时是该轮的**闭合标记**）；append-only，坏行会被跳过。旧 v2 文件（一轮一条 `turn` 记录）在**解析时**就地展开成消息，历史文件不改写。
  - `raw`（**2026-10 新增**）：**永不回放**的旁路原文，当前落三类东西——被 `agent.max_tool_result_chars` 截掉的工具**完整**输出、模型 thinking 文本（reasoning）、以及用户原话的 `display`（wire 里的 user 消息带时间戳，`raw.display` 才是无戳原话）。它只服务审计，以及将来调整注入策略时不必重写历史。
  - **压缩不改写历史**：产品侧摘要成功后只追加一条 `compact` 记录（`up_to_seq` + `summary`，语义为"`seq <= up_to_seq` 的**消息**已被该摘要替代"，按 message seq 计），被压缩的原文仍然留在文件里；`retract` 记录同理，只标记排除（当前只服务 regenerate 的尾部一轮）。
  - **压缩触发**：记录层里还没被摘要替代、因而会全量进 prompt 的原文（`ConversationLog.kept_tokens()`，**2026-10 起把工具往返的参数与结果一并计入**——否则加了工具历史后判据系统性偏低、永远压不动）超过阈值才压一次，不是每轮都压；阈值默认 `DEFAULT_MAX_TOKENS`（`harness/translation.py`，256k），可用 `agent.compaction_max_tokens` 覆盖。**有会话记录时该判定与 `memory.maintenance_enabled` 解耦**（2026-10）：`test_mode = true` 下照常按阈值触发并调用 utility LLM；只有**没有**会话记录时才退回产品记忆的消息条数门槛（`memory.max_recent_messages`，默认 8 条 = 4 轮），且随维护开关一起关。
  - 进 prompt 的消息由翻译层 `harness/translation.py` 从记录派生（`select_messages(records, *, branch, include_summary)`）：**选分支 → 取最大压缩前沿 → 减去撤回集合**，**kept 全量注入（没有窗口裁剪）**，摘要固定在历史最前；因此同一份记录可以用不同摘要重新压缩，历史文件只增不改，且除压缩那一刻外历史区字节是 append-only 的（前缀缓存友好）。**消息逐字节原样回放——不重新渲染（`tool_call_id` 不再生成，就是当初下发的那个）、不截断**，所以"历史里的第 N 轮"与"当时模型看到的第 N 轮"逐字节相同。进程重启时产品记忆由 `post_turn.restore_memory_from_log()` 从该文件回灌（摘要 + 最近消息），保证摘要覆盖范围与压缩前沿一致。
  - 会话 id 来源：CLI 固定 `cli`（测试模式为 `cli-test`）、Web 固定 `web`、webapp 使用 `conversation_id`。同一 id 重启后继续同一会话；不同 id 之间完全隔离（互不注入）。
  - 目录不存在会自动创建；`data/` 已在 `.gitignore` 中。
- 使用位置：三个入口构造 `ConversationLog(directory=app_config.logging.session_log_dir, session_id=...)` 并注入 `HarnessSession`。
- 当前建议：保持默认。需要区分环境时改成 `data/sessions-dev` 之类的独立目录即可（同一 id 的旧记录不会被读到）。

## `task`

控制任务编排（M3）的落盘路径、执行参数与**模型可调入口**（`task` 工具）。

### `task.state_path`

- 类型：`string`
- 默认值：`data/task_state.json`
- 含义：**编排进度的索引文件**，当前 `task` 编排子系统用它记录各次编排的进度（多编排布局）。
- **进度按编排分片存放**（为什么不塞进一个文件：分片后写放大有界——`task_results` 里含
  验收命令输出，体量随历史增长；损坏隔离——一个分片坏掉只毁一次编排；列表 O(1)——
  索引里就有摘要，不必解析全部分片）：
  - 索引：就是 `task.state_path` 这个文件，条目 =
    `{orchestration_id, goal, mode, created_at, updated_at, planned_count, accepted_count, state_file}`；
  - 分片：同目录下 `<stem>.d/<orchestration_id>.json`（默认即 `data/task_state.d/orch-….json`），
    存单次编排的全量进度（plan + 逐任务记录）；
  - 编排 id 形如 `orch-<UTC 紧凑时间戳>-<4 hex>`（时间戳在前 → 字典序即创建序，
    "最近一次"不需要额外字段）。
- 生效方式：`chat.py` / `task` 工具都经 `agent/task_service.py::TaskOrchestrationService`
  把它交给 `agent/task_state.py::OrchestrationStateStore`。编排按**安全点**落盘：
  ① 计划定案后一次；② 每个任务产出一条结果记录后一次。**写序是"先分片、后索引"**，
  因此索引永不指向不存在的分片；两处都是原子写（`<name>.<pid>.<rand>.tmp` →
  `os.replace`）——**临时名带 pid + 随机后缀，不是固定的 `<name>.tmp`**（2026-10 三补）：
  两个进程写同一目标时，固定名会让它们撞同一个临时文件（半截 JSON，或一方 `os.replace`
  时 tmp 已被对方搬走）。
- 恢复入口：`/task --resume`（CLI）或 `task(action="resume")`（模型）或
  `TaskOrchestrator.run(goal, resume=True)`（库）——读取进度的**某一编排**，
  **复用已被把控接受的任务**（不重跑、产物不重做），只派发未完成的部分；恢复不重新规划，
  目标取进度里的原文。未给 id 时取**最近一次可续跑**的编排（全部已接受的那些不算，
  否则敲 `--resume` 只会得到一句幂等完成）；给了 id 就用指定的那一次（含幂等返回 completed）。
- 语义边界（2026-10 二轮补全后）：索引**可容纳多条**编排，索引损坏 / 缺项时按分片
  **自愈**（索引缺项 → 从分片补入；分片缺失 → 剔除该条，都只记告警、不写盘）；
  旧版单槽文件（`format=task_orchestration_state`）**不会被读**——索引的 format 是
  `task_orchestration_index`，不符即当没有索引。
- **同一时刻只允许一次编排在跑（含后台）——该不变量现在有三层**（2026-10 三补，
  `agent/task_service.py`；**此前只有"进程内"那一层**）：
  - **进程内**：`_busy_reason` + `RLock`（同一实例的并发调用，文案最完整）；
  - **跨进程 / 同进程多实例**：`agent/process_lock.py::ProcessFileLock`（POSIX `fcntl.flock` /
    Windows `msvcrt.locking`；2026-10 起原语从 `task_state.py` 拆出、机制层为
    `agent/task_slots.py::TaskSlotManager`，`task_state.py` 仍重导出锁名），三把锁按固定顺序**非阻塞**获取——① **进度索引槽位**
    `<索引文件>.lock`；② **本次编排专属锁** `<stem>.d/<编排 id>.lock`；③ **工作区租约**
    `<workspace.root>/data/task_workspace.lock`（由 `task.workspace_lock` 控制，默认开，
    见该条目）。持锁进程退出或崩溃后锁由**内核**释放，所以**不需要 pid 存活探测，
    也没有时间戳陈旧判定**——这正是这套锁相对"锁文件里写 pid + 阈值"的要点。
  - **为什么必须有进程外那层**：`chat.py` 的 `/task` 入口与 `task` 工具**各自 `new` 一个**
    `TaskOrchestrationService`，进程内那把标志各算各的，"模型先起一个后台编排、用户随后敲
    `/task`"就会真的并跑；两个 CLI 会话（两个进程）同理。
  - **拒绝文案分两套**（都说清了"本次没启动任何编排、没改动任何东西、立刻重试同样会被拒"，
    也都报出占用者 = 主机 + pid + 起始时间 + 编排 id 与目标）：**索引侧**确实能在
    `task action=status` 里看到占用者，就引导去查它；**工作区侧**明确说
    "占用者不在本会话进度里、`task action=status` 看不到它"，并劝阻"那我改在主会话里直接
    编辑这批文件"这条绕路。
  - **降级**：无锁原语，或锁文件根本建不出来（目录只读 / 权限不足）→ 只保留进程内互斥，
    **不阻断编排**（口径与"落盘失败不打断编排"一致）。
  前述工作区租约与外部改动检测分别见 `task.workspace_lock` / `task.workspace_watch` 条目。
  离开入口直接调库时 `state_path` 缺省为 `None` = 不落盘（测试与库调用不会往仓库写文件）。
- 建议：放在 `data/` 下，且 `data/` 不进入 git（`.gitignore` 已含 `data/`）。
- 备注：路径支持 `~` / `$VAR` / `${VAR}` 展开；相对路径按启动目录解析。产物与交接物
  **文件**落在 `task.artifacts_dir/<编排 id>/` 下（见该字段），与进度索引是两回事。

### `task.artifacts_dir`

- 类型：`string`
- 默认值：`artifacts`
- 含义：任务编排（M3）的产物落盘**根目录**（`/task`、`task` 工具构造时传入）。
- **按编排命名空间**（2026-10 二轮补全）：实际路径是
  `artifacts/<orchestration_id>/<task_id>.handoff.json` 与 `.brief.json`。
  理由：`task_id` 只在**单个计划内**唯一，平铺时两次编排里同名的阶段（比如都叫 `backend`）
  会互相覆盖交接物，而下游注入与 `action=detail` 正是按该路径读回。
  规则定义在 `agent/task_handoff.py::artifacts_base`（会话落盘、交接生成、编排器的公式回退
  三处共用同一份，避免"写到 A 却从 B 读"）。**命名空间为空 = 旧版平铺布局**
  （`TaskSession` / `HandoffGenerator` 直接构造、不经编排器时的口径，库调用与既有测试不变）。
- 备注：路径支持 `~` / `$VAR` / `${VAR}` 展开（与 `task.state_path` 同一机制）；相对路径按启动目录解析。

### `task.planner_max_repair_rounds`

- 类型：`int`
- 默认值：`1`
- 含义：宏观 Planner 的计划校验失败后允许的修复轮上限（`0` 关闭修复轮，校验失败直接失败）。

### `task.max_repair_rounds`

- 类型：`int`
- 默认值：`2`
- 含义：单个任务内确定性验收不通过后的任务内修复轮上限（透传 `TaskSession`；`0` 关闭）。

### `task.resume_max_context_chars`

- 类型：`int`
- 默认值：`30000`
- 含义：返工重派时"续跑修复 / 接力重派"的分流阈值——待注入上下文超过该字符数时改走接力重派。

### `task.command_timeout_seconds`

- 类型：`float`
- 默认值：`120.0`
- 含义：任务执行阶段命令类工具的超时秒数。
- 备注：已接线——`/task` / `/run-file` 入口（`chat.py`）从本字段取值传给 `TaskOrchestrator`，再经默认会话工厂传入每任务会话 `TaskSession`，由其透传验收器 `task_verify`（2026-10 补齐入口段：此前入口未传，`/task` 实际固定用下游默认 120.0）。

### `task.max_depth`

- 类型：`int`
- 默认值：`1`
- 含义：**`task` 工具的嵌套深度上限**（模型可调入口的递归护栏）。`1` = 主对话层可派发、
  实践层任务会话内部不可再派发；`0` = 该工具全层关闭。
- 生效方式：`chat.py` 在构造 `agent/task_service.py::TaskOrchestrationService` 时读取
  （`service.max_depth`），由 `agent_tools/task_tools.py::TaskTool` 在 `run()` **第一行**比对
  `agent/task_depth.py::current_task_depth()`：深度 ≥ 上限时四个 action 一律返回失败观测并
  说明原因（"你已在任务执行层，请在本任务内用现有工具直接完成"）。深度由
  `TaskSession.run()` / `resume()` 经 `task_depth_scope()` 递增——那是所有入口共用的会话
  边界（CLI `/task`、`task` 工具、测试注入的 `session_factory` 都经它）。
- **调到 ≥2 之前必须先放开"同一时刻只跑一次"**：多编排索引与产物命名空间化**已经做了**
  （见 `task.state_path` / `task.artifacts_dir`），但编排层仍刻意串行，且该不变量自
  **2026-10 三补起进程外也生效**（见 `task.state_path` 的三层实现：进程内标志 + 三把
  `ProcessFileLock`，其中第三把就是**工作区租约**）——所以把 `max_depth` 调成 2 时，
  **内层编排会在第一次 `action=run` 就被拒**（外层占着索引槽位，同工作区时还占着租约），
  递归依然不可达；**调到 2 本身不会让递归变得可用**。
  真要让递归可用，得先放开那条不变量。那张清单里"两个编排同时写同一工作区的冲突处理"
  已**部分**落地：工作区租约把"同一工作区同时两次编排"挡住了（`task.workspace_lock`），
  但"**编排 vs 主会话**"仍只靠提示词层的写入契约 + 未归因改动检测（`task.workspace_watch`）
  ——那是"提示 + 反馈"，**不是"不可能发生"**；索引 upsert 互斥、进度行区分与成本归属
  则仍待做。结论不变：**仅调 `max_depth` 是不够的，那是另一次改造。**
- 落盘 / 库调用口径：字段缺省即 1，无需写进 `config.json`。（2026-10 新增。）

### `task.max_orchestrations`

- 类型：`int`
- 默认值：`20`
- 含义：**编排历史保留上限**（`0` = 不限）。超过后按创建时间**淘汰最旧**：
  删掉该编排的进度分片与索引项，产物目录保留（不主动删工作区里的文件）。
- 生效时机：一次编排走到**终态**时（`TaskOrchestrator._finalize` → `_prune_old`），
  并**保护本次的 id**——上限因此是**软**上限（正在跑的编排不会删）。
  淘汰失败（分片被占用 / 权限）只降级为一条告警，不打断编排。
- 为什么需要它：多编排后索引与分片都会随历史增长，而单条分片里含验收命令输出，
  没有上限就是无界增长。
- 生效方式：`TaskOrchestrationService.max_orchestrations` → `TaskOrchestrator(max_orchestrations=…)`
  → `OrchestrationStateStore.prune(max_entries, protect=[当前 id])`。
- 备注：字段缺省即 20，无需写进 `config.json`。（2026-10 二轮补全新增。）

### `task.workspace_lock`

- 类型：`bool`
- 默认值：`true`
- 含义：**工作区租约**。为 `true` 时，一次编排除了占用"进度索引"槽位，还会占用
  `<workspace.root>/data/task_workspace.lock`，于是**同一个工作区**在同一时刻只允许
  一次编排——**即使两次编排的 `state_path` 不同**。
- 为什么需要它：`task.state_path` 与 `workspace.root` 是**两个独立配置键**，两个会话
  完全可能"账本不同、工作区相同"（相对 `state_path` 按各进程 cwd 解析，或两份配置指向
  同一棵树）。只按 `state_path` 串行等于没串行，而真正会被写坏的是**工作区里的源码树**：
  两次编排同时改同一批文件会让**双方的验收都失真**——别人的改动可能让本次验收侥幸通过
  （假绿，会被写进可续跑的安全点并被 `--resume` 复用），别人的半成品也可能让本次误判成
  "验收条件不可满足"。
- 生效方式：`TaskOrchestrationService.workspace_lease_path`（`task.workspace_lock` 为
  false 时返回 `None`）→ 作为第三把锁与"索引槽位 / 本次编排 id"一起非阻塞获取
  （顺序：槽位 → 本次 id → 工作区租约）。锁文件固定名、放在工作区内的 `data/` 下，
  **刻意不带 `state_path` 的 stem**，否则又退回按账本串行的耦合。
- 置 `false` 的效果：退回"只按 `state_path` 串行"——那时两棵树共享一个工作区是使用者
  的显式选择。**该开关只约束编排**：主聊天循环的写工具不经过编排服务、也不拿租约，
  所以"后台编排与主会话同时改工作区"不由它管辖；那一半靠**提示词层的写入契约**
  （`task` 工具后台启动文案）与 `task.workspace_watch` 的检测来兜。
- 备注：字段缺省即 `true`，无需写进 `config.json`；布尔解析只认 `true/false` 等常见写法，
  无法识别的值回落默认（**刻意不套 `bool()`**——非空字符串恒真，会把显式 `"false"` 读成
  "打开"）。（2026-10 三补新增。）

### `task.workspace_watch`

- 类型：`bool`
- 默认值：`true`
- 含义：**工作区外部改动检测**（C 类并发的"反馈层"）。为 `true` 时，每个任务的执行窗口
  前后各取一次 git 快照（HEAD + `git status --porcelain --untracked-files=all` + 每条目的
  mtime/大小），把窗口内出现、且**不属于该任务声明产物**的改动记进
  `TaskResultRecord.unattributed_changes` 并告警。
- **为什么需要它**：编排与别的写者（主聊天循环、另一进程）可能同时改同一个工作区，而这类
  冲突的失效是**静默**的——别人的改动可能让本次验收侥幸通过（假绿），随后被写进可续跑的安全点
  并被 `--resume` 复用。`task.workspace_lock` 能挡住"两个编排"，但挡不住"编排 vs 主会话"；
  本项的作用就是把静默失效变成**可见**的未归因改动。
- **只提示不阻断**（与 `workspace_lock` 的关键区别）：git 只能说明"这些路径变了"，
  **无法说明是谁改的**——本任务自己的额外产物同样会落在这里。因此文案一律用"未归因改动"，
  且**不**改变任务结局、**不**触发返工（误判正常任务比多花一轮更糟）。
- 三个取值语义（`TaskResultRecord.unattributed_changes`）：`null` = 本次**没检测**
  （非 git 工作区 / 开关关闭 / 快照失败）；`[]` = 检测过且窗口内干净；非空 = 检测到的路径。
- 生效方式：`TaskOrchestrationService.workspace_watch_enabled` → `TaskOrchestrator(workspace_watch=…)`
  → `agent/workspace_watch.py::take_snapshot` / `changed_paths` / `unattributed_paths`。
  豁免集合 = 该任务的声明产物（`verify.artifacts`，文件或目录）＋ 编排自身账目
  （产物命名空间 / 进度索引 / 分片 / 锁文件 / 工作区租约）。
- **已知边界（不知道就会误信）**：只覆盖 git 仓库；被 gitignore 的文件**完全不可见**
  （本仓库的 `data/` 即如此，所以测试用的临时工作区上检测天然空转）；已经脏的文件靠
  mtime/大小兜住但内容改回原样则不可见；窗口内有人提交（HEAD 移动）会让前后比较失去参照，
  此时只报一条"检测不可靠"的告警而**不**当作外部改动；条目数超过 5000 放弃检测。
- 备注：字段缺省即 `true`，无需写进 `config.json`；在超大仓库里嫌 git 调用有成本时可关掉。
  （2026-10 三补新增。）

### `task.plan_editing`

- 类型：`bool`
- 默认值：`false`
- 含义：**计划编辑开关**。为 `true` 时，任务被把控接受后允许模型对**剩余计划**做增删改
  （依据任务简报生成 `{"ops":[...]}` 编辑操作，五种 op；逐条应用、非法即跳过），编辑后
  重算拓扑序并把游标退回第一个尚无结果记录的任务；单次编排最多 3 条有效 op。
- **护栏**：任务被接受后立刻冻结该阶段（`set_frozen`，"已验收不可改"，不占编辑预算）；
  对已冻结契约解冻必须报错（防先拆护栏再删改）；编辑后的计划回传结果与终态落盘
  （对外呈现与实际执行一致）；§11「每任务一个安全点」不因编辑破例。
- 生效方式：`TaskOrchestrationService.plan_editing_enabled` →
  `TaskOrchestrator(plan_editing_enabled=…)` → `agent/task_plan.py` 的原子编辑纯函数。
- 备注：缺省即 `false`（显式 opt-in），关闭时行为与未引入时完全一致。
  （2026-10 新增。）

### `task.research_then_replan`

- 类型：`bool`
- 默认值：`false`
- 含义：**先调研再规划开关**（探索式编排）。为 `true` 时，准入拒绝但规划器附带
  `research_goal`（拒绝形态的可选字段："先做一轮调研就有可能让目标变得可规划"）的目标
  不再直接拒绝——编排器先派一个**有界调研探针**（`__research__` 契约：verify 留空、
  步数上限 30、不进计划、不产出任务记录、不落安全点、不做简报把控），读回调研结论
  （完成简报摘要 + 交接物条目）后带着结论**重新规划一次**。
- **失败回落**：探针异常 / 未完成 / 无可读结论 / 重规划失败 → 一律回落为**原拒绝结果**
  （拒绝就是拒绝，不降级成 failed）；重规划只做一次，失败即终，不做"调研↔重规划"循环。
- 生效方式：`TaskOrchestrationService.research_then_replan_enabled` →
  `TaskOrchestrator(research_then_replan_enabled=…)` →
  `TaskOrchestrator._research_then_replan`。
- 备注：缺省即 `false`（与 `task.plan_editing` 同口径的显式 opt-in），关闭时拒绝行为与
  未引入时完全一致；`config.json` 未写该键。整体探索型目标（"看看 X 是怎么回事"）仍
  会拒绝——规划器只会在"调研有可能让目标变得可规划"时附带 research_goal。
  （2026-10 新增。）

本段缺键 / 非法值的解析规则：数值键缺键取默认，非法值回落默认并忽略，不致命。

## `pending`

待确认的工具调用**没有独立配置段**：存储路径固定在 `harness/pending.py`
（`DEFAULT_LOOP_STATE_PATH = "data/pending_loop.json"`，`DEFAULT_EXPIRE_HOURS = 168`）。

- 没有 `pending.state_path` 这类配置项：存储固定走 `LoopStateStore`（格式 `harness_loop_state` v1），
  旧格式文件一律忽略，不做迁移。
- `/pending` 列出的是 `LoopStateStore.pending()` 中的 `LoopState`：
  `action_type` 为 `approval`（工具需确认）或 `continuation`（步数上限待继续）。
- 挂起现场包含 `HarnessContext` 纯数据快照 + 被暂停的 `ToolCall` + 步数 + 去重状态 +
  策略配置 + 审批元数据；`/confirm <id>`、`/reject <id>` 与完成态都写回同一文件。
- 建议：`data/` 不进入 git（已在 `.gitignore` 中）。

## `runtime`

控制运行时模式和环境命令提示。

### `runtime.test_mode`

- 类型：`boolean`
- 默认值：`false`
- 含义：是否启用测试模式。
- 影响：
  - 默认将重要记忆库切换到 `data/test_important_memories.sqlite`。
  - 默认关闭 LLM 记忆维护和人格更新，避免测试流程污染长期记忆并减少 utility LLM token 消耗。
  - 测试模式不会把重要记忆注入普通 Agent 的 prompt。
  - 测试模式禁止 `/memory add` 和 `/memory delete` 写入或修改重要记忆。
  - 测试模式会清空 `evolving_persona`，只保留基础人格。
  - 工具使用 prompt 会提示模型当前处于测试模式。

### `runtime.python_command`

- 类型：`string | null`
- 默认值：`null`
- 含义：指定当前环境用于创建虚拟环境的系统 Python 命令。
- 默认行为（跨平台解析，`config.py:resolve_python_command`）：按 `python_command` → `python3` → `python` → 当前解释器（`sys.executable`）取**第一个本机可用**的。Windows 的 `python3.exe` 常常是 Microsoft Store 占位符（运行即退出码 9009），会被识别并跳过，因此两个平台可以共用一份配置。
- 影响：
  - 工具使用 prompt 会提示模型仅在创建 `.venv` 时直接使用该命令；实际运行 Python 脚本、unittest、pytest、训练脚本或 pip 安装时，应使用任务/项目目录内的虚拟环境解释器（Windows 为 `.venv\Scripts\python.exe`，macOS/Linux 为 `.venv/bin/python`）。
  - `python_run` 会把命令前导 `python` / `python3` / `pip` / `pip3` / `pytest` 归一化到本机可用解释器（不可用时替换为当前解释器，`pip`/`pytest` 走 `-m`），因此模型写 `python3 -m unittest ...` 在 Windows 上也能跑通，不需要额外的 `python3` 垫片（`agent_tools/command_tools.py:_normalize_command_argv`）。
  - 显式路径前导（含 `/` 或 `\`，如 `.venv/bin/python`）原样尊重，不做替换。
  - 该命令的解析结果会随"运行环境"段写进工具使用 prompt（跨平台约定见 README 与代码），
    同时告知模型本机 shell、命令白名单与实际可用命令、虚拟环境解释器写法——即"声明式适配"，
    而不是把 POSIX 命令翻译成 cmd（翻译语义不可判定，风险高于明确报错）。

## `memory`

控制重要记忆路径和后台记忆维护开关。

### `memory.important_memory_path`

- 类型：`string`
- 默认值：
  - 普通模式：`data/important_memories.sqlite`
  - 测试模式：`data/test_important_memories.sqlite`
- 含义：重要记忆 SQLite 数据库路径。
- 影响：`/memory` 命令、重要记忆工具和重要记忆 prompt context 都使用该路径。

### `memory.maintenance_enabled`

- 类型：`boolean`
- 默认值：
  - 普通模式：`true`
  - 测试模式：`false`
- 含义：是否在每轮 Agent 回复后运行对话整理和重要记忆候选写入。
- 影响：关闭后仍保留当前进程内短期对话上下文，但不会调用 utility LLM 做 memory compact，也不会写入重要记忆候选。

### `memory.persona_update_enabled`

- 类型：`boolean`
- 默认值：
  - 普通模式：`true`
  - 测试模式：`false`
- 含义：是否在**会话结束时**运行一次人格/交流偏好更新（2026-09 起由"每轮回复后"
  移来；CLI 在退出路径、内置 Web 在服务停止时执行，webapp 与 voice 的会话结束
  判定属后续工作）。
- 影响：关闭后不会调用 utility LLM 进行 `persona_update`，可减少测试 token 消耗。

## `notes`

备忘 / 清单工具（`note_add` / `note_list`）的独立存储配置。**整段缺省 = 用默认
路径**，其余配置不受影响。

设计要点：工具的参数 schema 里**没有任何路径/文件参数**，输出中也不出现存储
位置——模型无法指定或探测存储位置；存储位置只由本段决定，由入口装配阶段注入
`memory/notes.py::NoteStore`（唯一落盘出口）。三个入口（CLI / 内置 Web / webapp）
都在 `build_default_registry()` 之后、`build_mode_runtimes()` 之前注册，因此
default 模式（全量注册表）可直接使用；`agent_modes` 里按名单选工具的模式需要把
`note_add` / `note_list` 加进该模式的 `tool_names` 才可见。

- `note_add`：新增一条备忘（`text` 必填，`list_name` 可选，缺省进 `default`
  清单；内容上限 500 字符）；权限 `local_write`。
- `note_list`：列出备忘（`list_name` / `query` / `limit` 均可选，新的在前，
  默认 20 条、上限 100）；权限 `read_only`。

### `notes.path`

- 类型：`string`
- 默认值：
  - 普通模式：`data/notes.sqlite`
  - 测试模式：`data/test_notes.sqlite`
- 含义：备忘存储的 SQLite 单文件路径；支持 `~` / `$VAR` / `${VAR}` 展开
  （`expand_config_path`），父目录不存在会自动创建。
- 影响：测试模式换库是第一道隔离（与 `memory.important_memory_path` 同策略）；
  入口侧还有第二道强制切换（即使配置手工指向正式库，测试模式也用隔离库）。

## `search`

`web_search` 的搜索链配置（2026-11-27）：provider 顺序、免 Key 兜底链的开关与
组成、超时、结果缓存 TTL、按源限速。**整段缺省 = 内置默认链**（等价于模板里那份），
但在模板与 README 里写明，改配置即可生效。

构造入口是 `agent_tools/web_search/routing.py::create_search_engine(config.search)`，
由 `register_web_tools()` 在装配期调用（三个入口都把 `config.search` 传进
`build_default_registry()`）。搜索链**在启动期定型**：进程内后补的环境变量不会让
一个已被过滤掉的源回来（与入口装配的既有取向一致）。

设计要点（三条）：

1. **`providers` 缺省（`null` / 不写）与 `[]` 不等价**：缺省 = 用内置默认顺序
   （`baidu_qianfan` → `doubao` → `tavily`）；`[]` = **一个带 Key 主源都不要**（只剩免 Key
   兜底链，或干脆没有任何源）。
2. **写错 provider 名会在启动时报错**（`ValueError` 带可选值清单），不静默忽略——这是
   「死键」教训的同一条取向。
3. **`bing_rss` 不在默认链里**（必应 RSS 的版权声明限定个人非商业用途，见 README
   「第三方条款」）：要它就显式写进 `keyless_providers`。

### `search.providers`

- 类型：`string[]`（provider 名）或 `null`
- 默认值：`["baidu_qianfan", "doubao", "tavily"]`（`web_search/routing.py::DEFAULT_KEYED_PROVIDERS`）
- 可选值（`web_search/routing.py::_KEYED_ENGINE_FACTORIES`，也可经 `web_tools` 的兼容 re-export 取到）：

  | 名字 | 区域 | 需要的环境变量 |
  | --- | --- | --- |
  | `baidu_qianfan` | 国内链 | `BAIDU_QIANFAN_API_KEY` |
  | `doubao` | 国内链 | `DOUBAO_SEARCH_API_KEY` |
  | `bocha` | 国内链 | `BOCHA_API_KEY` |
  | `tavily` | 全球源 | `TAVILY_API_KEY` |
  | `brave` | 全球源 | `BRAVE_SEARCH_API_KEY` |
  | `serper` | 全球源 | `SERPER_API_KEY` |
  | `exa` | 全球源 | `EXA_API_KEY` |

- 含义：**带 Key 主源的优先顺序**。中文/国内查询走国内链（`baidu_qianfan` / `doubao` /
  `bocha`，顺序即优先级），英文/学术/开源查询走全球源（列表里第一个全球源生效）。
  缺 Key 的源在构造期就被过滤掉（不报错、不占位），所以"写着但还没配 key"是安全状态。
- 影响：写 `[]` 相当于放弃主源——能否搜到就全看免 Key 兜底链，见下两项。

### `search.keyless_enabled`

- 类型：`boolean`
- 默认值：`true`
- 含义：是否挂**免 Key 兜底链**（没有 API Key 也能搜到东西的那条链）。
- 影响：`false` 时整条兜底链都不挂。若此时也没有可用的带 Key 主源，`web_search` 会抛
  一条可读错误（提示配 key 或启用免 Key 源），而不是静默返回"没搜到"。

### `search.keyless_providers`

- 类型：`string[]`（免 Key 源名）或 `null`
- 默认值：`["bing", "sogou", "so360"]`（`web_search/routing.py::DEFAULT_KEYLESS_PROVIDERS`）
- 可选值：`bing_rss`、`bing`、`sogou`、`so360`
- 含义：免 Key 兜底链的**组成与顺序**（顺序即优先级）。全部是**公开网页抓取**。
- 注意：**`bing_rss` 默认不在链上**。必应 RSS 的版权声明限定「个人非商业用途、在 RSS
  聚合器中呈现必应结果」，其他用途需微软书面许可（见 README「第三方条款」）。要启用它
  就在本字段里显式写上 `"bing_rss"`（写上后它排第一位）。

### `search.timeout_seconds`

- 类型：`integer`（秒）
- 默认值：`10`（解析层夹到 1–30）
- 含义：模型**没有显式传** `timeout` 参数时用的超时；模型传了就按它的（工具侧仍夹到
  上限 30 秒）。超时是"单次网络请求"的超时，不是整条降级链的总预算。

### `search.cache_ttl_seconds`

- 类型：`number`（秒）
- 默认值：`300`
- 含义：**成功结果**的缓存 TTL（键是"查询 + 钳制后的结果数"）。失败不缓存（否则一次
  网络抖动会在 TTL 内被固化成"这个源坏了"）；空结果算成功、也缓存。
- 影响：`0` = 关闭缓存（每次真的打出去）。

### `search.throttle_seconds`

- 类型：`number`（秒）
- 默认值：`1.0`
- 含义：**同一源**两次真实请求之间的最小间隔（缓存命中不发请求、不等待）。
  `sogou` 与 `so360` 的页面更重，按倍率放大（2× / 1.5×，随本值一起缩放）。
- 影响：`0` = 完全不限速。调小它就是在更快地打对方服务器——免 Key 源是网页抓取，
  别调太激进，否则会把验证码/限流请出来。

## `mediator`

> **`mediator` 段已废弃**：`enabled` / `preprocess` / `postprocess` 在配置解析层被强制
> 置为 `false`（`config.py` 的 `MediatorConfig` 段），在 `config.json` 里写 `true` 不生效；
> 其余字段（`provider` / `model` / `include_*` / `max_*`）仍会被解析，但没有消费者。
> 下面各字段的"影响"均为历史行为，当前实现里都不生效。

控制外层交互协调器。preprocess 和 postprocess 都已可配置接入，默认关闭。

### `mediator.enabled`

- 类型：`boolean`
- 默认值：`false`
- 含义：是否启用 mediator。**已废弃：无论配置写什么，解析结果恒为 `false`。**

### `mediator.preprocess`

- 类型：`boolean`
- 默认值：`false`
- 含义：是否启用输入端 mediator。
- 影响（以下均不生效，属历史行为）：
  - CLI 普通输入会先经过本地分类器。
  - 明显寒暄或感谢走 `chat_only` 本地回复，不调用 mediator，也不进入 Agent。
  - 其它普通输入统一调用 mediator，由 mediator 生成规范化 `agent_task` 或澄清问题。
  - mediator 返回 `should_run_agent=false` 时只向用户提问或说明，不进入 Agent。
  - mediator 调用失败或输出非法时，回退到原始用户输入直接进入 Agent。

### `mediator.postprocess`

- 类型：`boolean`
- 默认值：`false`
- 含义：是否启用输出端 mediator。
- 影响：
  - `true`：内层 Agent 生成 final response 后，使用 mediator 改写最终展示给用户的回复。
  - mediator 调用失败或输出非法时，回退到内层 Agent 原始回复。
  - pending confirmation / pending more steps 会跳过 postprocess，避免确认命令被改写。

### `mediator.provider`

- 类型：`string | null`
- 默认值：`null`
- 含义：mediator 使用的模型供应商。
- 默认行为：为空时回退到 `utility_llm_provider`。

### `mediator.model`

- 类型：`string | null`
- 默认值：`null`
- 含义：mediator 使用的模型名称。
- 默认行为：为空时回退到 `utility_llm_model`。

### `mediator.include_recent_messages`

- 类型：`boolean`
- 默认值：`true`
- 含义：输入端 mediator 是否接收最近对话。
- 影响：关闭后 mediator 只能基于当前用户输入、配置允许的 persona/重要记忆和能力摘要判断意图。

### `mediator.max_recent_messages`

- 类型：`integer`
- 默认值：`6`
- 建议范围：`0` 到 `12`
- 含义：输入端 mediator 最多接收多少条最近对话。
- 影响：数值越大，越能理解“这个/上次/继续”等指代，但 token 消耗更高。

### `mediator.include_persona_context`

- 类型：`boolean`
- 默认值：`true`
- 含义：mediator 是否接收人格和表达偏好上下文。
- 影响：该上下文只用于外层理解和最终表达，不应注入工具调用 prompt。

### `mediator.include_important_memory_context`

- 类型：`boolean`
- 默认值：`true`
- 含义：mediator 是否接收重要记忆上下文。
- 影响：关闭后可减少 token 和记忆污染风险；开启时 mediator 可用硬性边界、偏好和项目上下文理解用户意图。

### `mediator.include_agent_capability_summary`

- 类型：`boolean`
- 默认值：`true`
- 含义：输入端 mediator 是否接收"普通 Agent 能力摘要"。
- 影响：开启后 mediator 更容易正确选择 `execution_mode`（当前不生效，见 `mediator` 段说明）。

### `mediator.max_context_chars`

- 类型：`integer`
- 默认值：`4000`
- 建议范围：`1000` 到 `12000`
- 含义：mediator 单个上下文字段的最大字符数，包括 persona、重要记忆和单条最近消息内容。
- 影响：用于控制 mediator 输入成本；`0` 表示不裁剪。

## `vision`

视觉工具 `image_view`（`agent_tools/vision_tools.py`）的开关与限额，对应 `config.py:VisionConfig`。当前 `config.json` 已启用。

### `vision.enabled`

- 类型：`boolean`
- 默认值：`true`
- 含义：是否注册 `image_view` 工具。
- 影响：
  - `true`：`build_default_registry()` 条件注册 `image_view`（**缺少可用视觉客户端时不注册**，见 `agent_tools/builtin.py`）。
  - `false`：不注册，模型看不到该工具。
- 当前建议：保持 `true`。

### `vision.provider` / `vision.model`

- 类型：`string`
- 默认值：`deepseek` / `deepseek-v4-flash-vision-exp`
- 含义：视觉调用使用的供应方与模型。
- 影响：由 `config.create_llm(role="vision")` 解析；`llm/deepseek.py` 的 `DeepSeekVisionLLM` 默认模型即 `deepseek-v4-flash-vision-exp`；价格项见 `cost/pricing.py`。
- 当前建议：与主模型同供应方，便于复用凭据与成本统计。

### `vision.max_images`

- 类型：`integer`
- 默认值：`1`
- 含义：单次 `image_view` 调用允许携带的最大图片数。
- 影响：超限即被工具拒绝（返回 `ToolError`）。

### `vision.max_image_bytes`

- 类型：`integer`
- 默认值：`33554432`（32 MiB）
- 含义：单张图片的字节上限。
- 影响：本地图片与外部 URL 都受此限制，超限拒绝。

### `vision.allowed_formats`

- 类型：`string[]`
- 默认值：`["jpg", "jpeg", "png", "gif", "webp"]`
- 含义：允许的图片扩展名白名单。
- 影响：按**扩展名**校验（非魔数嗅探）；不在白名单内直接拒绝。

### `vision.use_files_api`

- 类型：`boolean`
- 默认值：`false`
- 含义：是否走 Files API 上传（`file_id` 引用）而不是内联 base64。
- 影响：
  - `true`：优先上传并按**内容 sha256** 缓存 `file_id`，降低请求体体积；供应方不支持上传能力时回退。
  - `false`：图片以 base64 data URI 内联进请求。
- 当前建议：先保持 `false`；需要更大图片或反复复用同一张图时再开启。

> 权限提示：`image_view` 会把**本地图片内容**发往外部视觉模型，属外部网络调用；使用前请确认这一语义差异。

## `retry`

控制自动重试策略。当前只接入 JSON 协议修复重试，尚未接入网络超时重试。

### `retry.max_json_repair_retries`

- 类型：`integer`
- 默认值：`1`
- 建议范围：`0` 到 `3`
- 含义：当 LLM 返回内容不是合法 JSON，或不符合指定 JSON 结构时，最多额外请求模型修复几次。
- 使用位置：
  - ~~tool planner。~~（已随逐轮工具选择取消）
  - skill planner。
  - ~~mediator preprocess / postprocess。~~（实现不在公开仓库）
- 行为：
  - `0`：不重试，首次解析失败后直接进入既有 fallback。
  - `1`：保持当前默认行为，失败后修复一次。
  - 更高值会增加成功率，但会增加 token 成本和延迟。

## `tool_policy`

控制模型请求工具时的自动执行、拒绝和确认策略。

策略优先级固定为：

```text
auto_deny_tools > require_confirmation_tools > auto_allow_tools > auto_allow_permissions > deny
```

### `tool_policy.auto_allow_permissions`

- 类型：`array[string]`
- 默认值：`["read_only"]`
- 可用值：
  - `read_only`
  - `local_write`
  - `external_call`
  - `destructive`
- 含义：按权限级别自动允许工具执行。
- 权限含义：
  - `read_only`：只读操作，如读文件、列目录、查看状态。
  - `local_write`：本地写入操作，如写文件、保存记忆、运行可能写缓存的测试。
  - `external_call`：外部网络调用与数据外发，如 `web_fetch`、`web_search`、`image_view`（2026-11 起 `image_view` 归此档：它会把本地图片内容发给外部视觉模型，此前误标为 `read_only`）。
  - `destructive`：高风险或破坏性操作。
- 安全建议：

```json
["read_only"]
```

> **自带配置的自动放行档位是 `read_only` / `local_write` / `external_call`**，**不含
> `destructive`**。不自动放行 ≠ 需确认：按上面的优先级链，未命中任何名单的工具走
> 最后的 **deny**，所以"让某工具需用户确认"必须写进 `require_confirmation_tools`，
> 而不是从 `auto_allow_permissions` 里去掉它的级别。
>
> **2026-11 路线 A 起命令工具有独立分级通道**：旧的 command_read / command_write /
> command_run / command_danger 已合并为单一 `command`，其风险档由策略侧按**命令内容**
> 动态计算（`CommandTool.permission_for` → `_classify_shell_command`）：DESTRUCTIVE
> 一律需要确认（`auto_allow_tools` 显式点名视为信任整档），READ_ONLY / LOCAL_WRITE
> 按 `auto_allow_permissions` 放行。`config.json` 里曾遗留的
> `require_confirmation_tools: ["command_danger"]`（悬空条目）已随 2026-11 清理删除；
> 破坏性命令的确认由分级器触发，不依赖该名单。

### `tool_policy.auto_allow_tools`

- 类型：`array[string]`
- 默认值：`[]`
- 含义：按工具名自动允许执行。
- 匹配规则：工具名精确匹配。
- 使用场景：只放开少数可信工具。
- 示例：

```json
["web_fetch", "web_search", "note_add"]
```

> **名单里只能写真实注册着的工具名**：写了不存在的名字（如已随命令工具合并而消失的
> `command_danger`、或旧 `task_*` 系列）不会有任何报错，也不会有任何效果——那是"死键"。
> `tests/test_public_config.py::DeadToolNameTest` 会对着真实注册表逐条核对
> `tool_policy` 的三个名单、各模式的同名名单与 `agent.verification.tool_names`，
> 把死键挡在模板之外（公开模板与本地 `config.json` 都查）。

### `tool_policy.auto_deny_tools`

- 类型：`array[string]`
- 默认值：`[]`
- 含义：按工具名禁止执行。
- 匹配规则：工具名精确匹配。
- 影响：优先级最高，即使该工具也在 `auto_allow_tools` 中，仍会被拒绝。
- 示例：

```json
["command", "important_memory_delete"]
```

### `tool_policy.require_confirmation_tools`

- 类型：`array[string]`
- 默认值：`[]`
- 含义：按工具名要求用户确认后执行。
- 匹配规则：工具名精确匹配。
- 影响：
  - 语义路径为进程内暂停 + `/confirm` 恢复，持久化由 `harness/pending.py` 的 `LoopState` 承担。
  - 用户可通过 `/pending` 查看。
  - 用户可通过 `/confirm <id>` 执行。
  - 用户可通过 `/reject <id>` 拒绝。
- 建议放入：
  - `file_write`
  - `python_run`
  - `important_memory_add`
  - `important_memory_delete`

> `command` 工具**不需要**进本名单：它的破坏性档由分级器触发确认（见
> `tool_policy.auto_allow_permissions` 的 2026-11 说明）；把它加进
> `auto_allow_tools` 反而是"信任整档"的显式选择。

## `agent_modes`

agent 多模式机制的配置段（实现与不变量见 `agent_modes.py`）。已落地：
配置与定义层（M1）、CLI `/mode` 命令与每模式会话线（M2）、Web 两入口的切换接口
（M3）。CLI 里 `/mode` 无参列出现有模式（标记当前与工具数），`/mode <名称>` 切换
（下一轮对话生效）；单页 GUI（`web/server.py`）下拉选择模式（`GET /api/modes` +
`POST /api/chat` 的 `mode` 字段）；`webapp` 后端按会话记忆模式（`GET /api/modes`
+ WebSocket 控制帧的 `mode` 字段），其 Vite 前端在输入区提供模式下拉。

- 整段缺省 = 只有 `default` 一个空定义模式，行为与引入本段之前逐字节一致。
- `default_mode` 必须指向 `modes` 里已定义的模式名，否则启动即抛 `ValueError`。

### `agent_modes.default_mode`

- 类型：`string`
- 默认值：`"default"`
- 含义：启动时进入的默认模式（CLI `/mode`、Web 下拉与接口均已接入；切换只发生
  在内存，不写回本文件）。

### `agent_modes.modes.<name>`

单个模式的定义；除 `builder_mode` 外全部字段可选，**缺省 = 继承全局对应段**。
`"default": {}` 这样的空定义即等价于现状行为。

- 类型：`object`
- 字段：
  - `system_prompt_path` / `tool_use_prompt_path`（`string`，默认 `""`）：该模式的
    系统提示词 / 工具调用协议模板路径；为空回退到 `prompt/system.prompt` /
    `prompt/tool_use.prompt`。相对路径按**仓库根**解析（不随启动目录漂移），
    `~` / `$VAR` 按 `expand_config_path` 展开；文件缺失启动即报错。
  - `boundary_text`（`string`，默认 `""`）：追加到人格安全边界之后的**模式级硬性
    边界**。经 persona 端口注入才会真正进 prompt（`PrefixProfile.safety_boundary`
    只参与诊断字节）。
  - `style_text`（`string`，默认 `""`）：追加进该模式人格段正文（`full_persona`）
    之后的**说话风格约定**（语气 / 长度 / 称呼等个性化），以带标题分段注入
    （`以下是本模式的说话风格约定：`），与 `boundary_text` 同走 persona 端口
    （`agent_modes.ModePersona`）。**静态内容**：随该模式的前缀快照在会话开始时
    固化，会话内字节不变，**改后新会话生效**；为空时人格段逐字节透传（default
    模式与未配置的模式不受影响）。
  - `tool_names`（`array[string]`，默认 `[]`）：该模式可见的工具名单；为空 = 全量
    注册表。引用不存在的工具名在构建模式快照时抛 `ValueError`（启动期 fail fast）。
    允许名单与 schema 同源推导，不会出现"看得见调不了"。增删名单时，同步维护该
    模式模板里的「具体工具」小节（如 `mode_voice_tool_use.prompt`），保持介绍与
    名单一致；工具参数细节不写进模板（schema 由装配器统一拼接，模板只写介绍与
    使用时机）。
  - `builder_mode`（`string`，默认 `"tool_call"`）：装配段序分派键
    （`PromptBuildInput.mode` 取值）。合法值为 `tool_call` / `voice`；写错启动即报错。
    `voice` 的分派分支（`prompt/builder.py::_build_voice_sections`）已落地，但
    **技能段整体下线后它与 `tool_call` 逐字节同序**——即当前 `builder_mode` 不改变装配结果；
    voice 专属段序仍等规格，届时在该分支内演进、白名单随 builder 分支一起扩充。
    （"shell 环境声明按模式跳过"由工具使用 prompt 的适配器按模式可见工具判定，
    与本键无关。）
  - `max_tool_steps` / `max_same_tool_calls` / `max_tool_result_chars` /
    `continuation_tool_steps`（`int | null`，默认 `null`）：
    模式级循环参数覆盖；`null` = 继承 `agent` 段。（原 `max_tail_chars` 已随轮内 tail
    压缩机制整体下线，不再是覆盖项。）
  - `tool_policy`（`object | null`，默认 `null`）：模式级权限策略，**整段替换**
    全局 `tool_policy`（不合并名单）；`null` = 继承。
  - `max_prompt_characters`（`int | null`，默认 `null`）：模式级 prompt 字符预算
    覆盖；`null` = 继承 `prompt` 段。
- 示例（与当前 `config.json` 一致的 `voice` 模式）：

```json
"agent_modes": {
  "default_mode": "default",
  "modes": {
    "default": {},
    "voice": {
      "system_prompt_path": "prompt/mode_voice_system.prompt",
      "tool_use_prompt_path": "prompt/mode_voice_tool_use.prompt",
      "boundary_text": "- 本模式只做日常问答、闲聊与简单小任务：……（多行硬性边界，以 \n 分隔；完整内联文本见 config.json）",
      "style_text": "- 回答不超过三句话……（多行风格约定，以 \n 分隔；完整内联文本见 config.json）",
      "tool_names": ["web_search", "web_fetch", "note_add", "note_list",
                     "important_memory_list", "important_memory_add", "calc"],
      "builder_mode": "voice",
      "max_tool_steps": 3,
      "max_tool_result_chars": 1500,
      "tool_policy": {
        "auto_allow_permissions": ["read_only", "external_call"],
        "auto_allow_tools": [],
        "auto_deny_tools": [],
        "require_confirmation_tools": ["note_add", "important_memory_add"]
      },
      "max_prompt_characters": 16000
    }
  }
}
```

> 上面的 `builder_mode` 照 `config.json` 原样抄即可（缺省值是 `"tool_call"`）。
> 技能段下线后 `voice` 与 `tool_call` 段序**逐字节相同**，因此今天漏写它不会改变装配
> 结果；但它仍是"该模式将来演进自己段序"的挂载点，仍应显式写上。

当前 `config.json` 里的 `voice` 是**语音助手模式**（日常快问快答、闲聊与网络查证，
不承接编码、文件操作等长任务，2026-09 按需求方规格填充；2026-09 追加备忘 / 清单
工具 `note_add` / `note_list`，见 `notes` 段）；可用
`python tools/preview_prompt.py "消息" --mode voice` 预览其装配效果。
2026-09-30 起该模式配了模式级覆盖与 `tool_policy`（如上例：收紧步数 / 结果与
prompt 预算，`note_add` 执行前进入待确认，其余工具按 `read_only` /
`external_call` 自动放行），示例与 `config.json` 保持一致。
2026-09 追加 `style_text`（说话风格约定：短答长度 / 口语化 / 口语数字时间 /
称呼），经 persona 端口以带标题分段追加进人格段——`builder_mode` 段序不变，
voice 与 tool_call 的"逐字节同序"不受影响（变的只是 persona 段的输入文本）。
2026-09 再追加重要记忆工具 `important_memory_list` / `important_memory_add`
（voice 里说出的长期偏好沉淀到跨模式共享的重要记忆库）：`important_memory_list`
是 `read_only`，凭 `auto_allow_permissions` 直接放行；`important_memory_add` 是
`local_write`，**必须**进该模式 `require_confirmation_tools`——模式级
`auto_allow_permissions` 没列 `local_write`，名单与权限级别都没命中的工具按
"默认拒绝"处理（见 `agent/permissions.py`），只加 `tool_names` 不加确认名单的话
模型调用会被直接拒绝。配套的"何时存 / 何时查"指引写在
`prompt/mode_voice_tool_use.prompt`（模板属静态前缀，只影响新会话）。

## `voice`

语音输入/输出集成（v1，CLI 入口）的开关与子进程对接参数，对应 `config.py:VoiceConfig`。
实现见 `voice_host.py`；行协议契约来自 `voice/voice-input/INTEGRATION.md` 与
`voice/voice-output/docs/host-integration.md`。**整段缺省 = 功能关闭**，其余配置不受影响。

- 两侧的 torch 系依赖都在 `voice/voice-input` / `voice/voice-output` 自己的环境里，
  主路径只用标准库子进程 + utf-8 文本行协议对接；
- 路径字段支持 `~` / `$VAR`（`expand_config_path`），相对路径按启动目录解析；
  不提交机器绝对路径。

### 个性化对照表（想调什么 → 去哪个文件哪个键）

语音个性化散在三份配置里（`config.json` 的 `voice` 段 / voice-input 的
`config.toml` / TTS 的 `service-kokoro.json`），格式与生效时机各不相同；
`/voice config` 可随时打印当前生效值（任一文件缺失/损坏时降级展示并继续，不报错）。

| 想调的东西 | 文件与键 | 是否需要重启 |
| --- | --- | --- |
| 语音总开关 / ASR 模式（ptt、kws）/ PTT 键 | `config.json` → `voice.enabled` / `voice.asr_mode` / `voice.asr_ptt_key` | 重启 app（config.json 启动时加载） |
| 唤醒词 / 唤醒置信度门槛 | `voice/voice-input/config.toml` → `[kws].keyword` / `[kws].score` | 否：ASR 子进程按会话拉起，下次 `/voice` 生效 |
| 识别语言 / 识别设备 | `voice/voice-input/config.toml` → `[pipeline].language` / `[engine].device` | 否：下次 `/voice` 生效 |
| 唤醒滑窗与端点（唤醒延迟、说完停顿判定、单条指令上限） | `voice/voice-input/config.toml` → `[kws].window_s` / `[kws].hop_s` / `[kws].end_silence_ms` / `[kws].max_cmd_s` | 否：下次 `/voice` 生效 |
| 麦克风能量门限 / VAD 段长 | `voice/voice-input/config.toml` → `[mic].noise_factor` / `[mic].noise_min_rms` / `[pipeline].min_segment_ms` | 否：下次 `/voice` 生效 |
| PTT 键（voice-input 侧默认值） | `voice/voice-input/config.toml` → `[ptt].default_key`（宿主透传的 `--key` 以 `config.json` 的 `voice.asr_ptt_key` 为准，两处保持一致） | 否：下次 `/voice` 生效 |
| 音色 / 合成语言 / 采样率 | `voice/voice-output/config/service-kokoro.json` → `generation.speaker` / `generation.language` / `audio.sample_rate` | 重启 app（TTS 进程常驻、跨会话复用） |
| TTS 后端与推理设备 | `config.json` → `voice.tts_config`（指向另一份服务配置即换后端，如 `config/service.json` 切回 Qwen3）；推理设备在服务配置的 `model.device` | 重启 app |
| 流式播报切块参数 | `voice/voice-output/config/service-kokoro.json` → `streaming` 段 | 重启 app |
| TTS 握手 / 单次合成超时 | `config.json` → `voice.tts_startup_timeout_s` / `voice.tts_synth_timeout_s` | 重启 app |

> voice-input 配置的完整键说明见 `voice/voice-input/config.toml` 的注释；
> 只需写想覆盖的项，内置默认值在 `voice/voice-input/voice_config.py` 的
> `_DEFAULTS`（按段深合并）。

### `voice.enabled`

- 类型：`boolean`
- 默认值：`false`
- 含义：语音功能总开关。关闭时 `/voice` 只提示未启用；开启后 `/voice` 进入
  语音会话循环（按住 PTT 键说话、回复自动播报，Ctrl+C 退出）。
- **与 `agent_modes` 的联动（2026-09 补记）**：进入语音会话时宿主会**自动切到
  `voice` 模式**（`voice_host.py::_switch_to_voice_mode`），退出语音会话时**恢复
  进入前的模式**；`agent_modes` 里没有定义 `voice` 模式时沿用当前模式并打印提示
  （语音循环仍可用）。因此语音轮落在 `voice` 模式的会话线（`<id>#voice`）与它自己的
  会话记忆上，语音会话内手工 `/mode` 切换会在退出时被"恢复原模式"覆盖。
  语义与边界以 `voice_host.py` 与 `agent_modes.py` 为准。

### `voice.asr_launcher`

- 类型：`string`
- 默认值：`"voice/voice-input/voice.bat"`
- 含义：ASR 启动器路径，**在当前部署里只作目录锚点**（其所在目录 = voice-input
  子进程工作目录）。只有当 `asr_python` 为空（独立环境部署）时才会真的执行它。

### `voice.asr_python`

- 类型：`string`
- 默认值：`""`（空 = 走 `asr_launcher` 的 voice.bat 形态）
- 含义：ASR 直接使用的解释器（**依赖并入 voice-output/.venv 的部署形态**）。
  非空时用该解释器直启 `ptt_sensevoice.py` / `kws_sensevoice.py`
  （cwd=启动器所在目录，`MODELSCOPE_CACHE`/`MODELSCOPE_HOME` 注入指向
  voice-input 内部）；**刻意绕开 voice.bat**——其 PYTHONPATH 会把旧
  site-packages（CPU torch）遮蔽进 venv 进程。当前配置指向
  voice-output/.venv，ASR 走 CUDA（`config.toml` 的 `[engine].device = "auto"`
  自动选中）。

### `voice.asr_mode`

- 类型：`string`
- 默认值：`ptt`
- 可用值：`ptt`（按键说话）、`kws`（关键词唤醒）。
- 说明：`ptt` = 按住 PTT 键说话（默认，麦克风不常听）；`kws` = 常听麦克风，
  命中唤醒词后自动采集指令语音（`[唤醒]` → `[识别结果]`，与 PTT 同一事件流）。
  KWS 的唤醒词与置信度门槛的**单一真源**是 voice-input 的 `config.toml`
  （`[kws].keyword` 等，见 `voice/voice-input/KWS.md`），宿主不传
  `--word` / `--score`，启动横幅展示读取到的唤醒词。写错值启动即抛
  `ValueError`。

### `voice.asr_ptt_key`

- 类型：`string`
- 默认值：`f9`
- 含义：按键说话的按键名，透传给 `voice.bat ptt --key`。与 voice-input 的
  `config.toml` 保持一致即可。

### `voice.tts_python`

- 类型：`string`
- 默认值：`"voice/voice-output/.venv/Scripts/python.exe"`
- 含义：TTS 常驻子进程使用的解释器（voice-output 的独立 venv，CUDA torch）。
  工作目录按该路径推导（`…/voice-output/.venv/Scripts/python.exe` →
  `…/voice-output`）。

### `voice.tts_config`

- 类型：`string`
- 默认值：`"voice/voice-output/config/service-kokoro.json"`
- 含义：传给 `tts_service.cli --config` 的服务配置。默认选 **kokoro** 后端
  （对话延迟优先：暖机首音 0.105s、显存约 318 MiB、`max_batch=1` 开箱即用）；
  换 `config/service.json` 即切回 Qwen3（首音慢、音色风格不同）。

### `voice.tts_startup_timeout_s`

- 类型：`integer`
- 默认值：`180`
- 含义：TTS 子进程握手（等待 `服务已就绪` 行）的超时。依据
  host-integration.md：模型加载波动大（kokoro 冷启动实测 23~38s），不要按
  最好情况给。超时降级为纯文字，不中断语音会话。

### `voice.tts_synth_timeout_s`

- 类型：`integer`
- 默认值：`180`
- 含义：单条流式播报（`:stream`，服务侧按句边合成边播）的合成兜底超时；
  实际等待上限 = 该值 + 按文本长度放大的播放余量。完成以 `[stream] …已播完`
  统计行为准，超时跳过该次播报（文字已在控制台）。

## 推荐配置模板

### 开发调试模板

适合快速测试工具链，风险较高。

> **自带 `config.json` 自 2026-10 起比本模板更严**：不再自动放行 `destructive`（见
> 上文 `tool_policy.auto_allow_permissions` 的说明）。本模板保留作"确实要跑无人值守
> 工具链"时的参考——但那种场景请务必带上文件沙箱。

```json
{
  "tool_policy": {
    "auto_allow_permissions": [
      "read_only",
      "local_write",
      "external_call",
      "destructive"
    ],
    "auto_allow_tools": [],
    "auto_deny_tools": [],
    "require_confirmation_tools": []
  }
}
```

### 较安全模板

适合日常使用。

```json
{
  "tool_policy": {
    "auto_allow_permissions": ["read_only"],
    "auto_allow_tools": ["web_fetch", "web_search", "image_view"],
    "auto_deny_tools": [],
    "require_confirmation_tools": [
      "file_write",
      "python_run",
      "important_memory_add",
      "important_memory_delete"
    ]
  }
}
```

`python_run` 用于 Python 脚本、unittest、pytest、pip 和虚拟环境创建；通用命令工具会拒绝 Python/pip/pytest 命令并提示改用 `python_run`。

## 当前限制

- **缺 key 的失败时机**：`llm/*.py` 在客户端构造期**不**校验 key，缺 key 要到第一次
  真实请求才抛 `LLMConfigurationError`。入口因此提前查一次：`chat.py` / `web/server.py`
  起步时用 `config.missing_credentials` 判定，缺就打印 `config.credential_hint`
  并 `SystemExit(1)`（可读文案，不是堆栈）；`tools/preflight.py` 用同一对函数。
- **`config.json` 不进库**（2026-11 起）：本机改动不会进 git，也不会影响公开模板；
  要分享一份配置请改 `config.example.json`，并同步本文件对应小节。
- `config.py` 多数段只做默认值填充、不做严格类型校验；**例外是 `agent_modes`**——
  `default_mode` 必须已在 `modes` 里定义、`builder_mode` 必须命中
  `_AGENT_MODE_BUILDER_MODES`、模式的 `tool_names` 必须是已注册工具的子集，任一不满足
  **启动即报错**（fail fast，不做静默兜底）。
- agent 模式**没有验证回路的模式级覆盖通路**（`verification_policy` 由全局
  `verification` 段构造一次）；语义以代码为准。
- `commands`、`web` 等配置段尚未正式接入。
- `workspace.protected_paths` 是兼容字段；读取保护请使用 `workspace.protected_read_paths`。
- `logging.cost_enabled = false` 只关闭文件写入，不关闭进程内 cost 统计。
