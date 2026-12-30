# TTS 服务接口契约（SERVICE.md）

本文件是**宿主集成方**要看的唯一文档：四类接口的完整契约、并发语义、错误处理与日志格式。
部署与实测记录见 `README.md`。

版本：`1.0.0`　　实现：`tts_service/`　　内核：Qwen3-TTS-12Hz-0.6B-CustomVoice（GPU）

---

## 0. 两种交付形态

| 形态 | 入口 | 用途 |
| --- | --- | --- |
| **独立 CLI 服务** | `tts.bat` / `python -m tts_service.cli` | 开发验证：自己跑起来，输入文本出音频 |
| **可集成插件** | `from tts_service import TtsPlugin` | 任意宿主 import 后挂载 |

两者**共用同一份内核**（`TtsEngine` + `TtsPlugin`），因此行为完全一致，不存在「CLI 能跑、插件不行」的偏差。

> **上游主服务对接**：主路径零依赖约束下的跨进程集成（subprocess + 退出码 + stdout 契约）
> 不在本篇展开，见 [`docs/host-integration.md`](docs/host-integration.md)（已验收）。

```python
# 最小集成（5 行）
from tts_service import TtsPlugin

plugin = TtsPlugin.from_config_file("config/service.json")
plugin.start()
path = plugin.synthesize("你好，世界")     # → wav 绝对路径
plugin.stop()
```

---

## 1. 配置文件接口

### 1.1 构造方式

| 方法 | 说明 |
| --- | --- |
| `TtsPlugin.from_config_file(path=None, **kw)` | 读配置文件；`path=None` 时用 `config/service.json` |
| `TtsPlugin(config, base_dir=...)` | 直接传 `ServiceConfig` 对象（测试/定制用） |
| `TtsPlugin.from_env(**kw)` | 只用默认值 + `TTS_*` 环境变量 |

### 1.2 优先级（低 → 高）

```
内置默认值  <  配置文件  <  环境变量 TTS_*  <  代码 overrides
```

环境变量用双下划线表示层级：

```bash
set TTS_MODEL__DEVICE=cuda:0
set TTS_GENERATION__SPEAKER=serena
set TTS_QUEUE__MAX_DEPTH=16
set TTS_LOGGING__LEVEL=DEBUG
```

值按 JSON 解析（`true`/`1`/`null`/字符串），失败则当字符串。

### 1.3 配置项

| 段 | 字段 | 默认 | 说明 |
| --- | --- | --- | --- |
| `model` | `backend` | `qwen3` | **模型后端**：`qwen3` / `kokoro`（见 §7.1） |
| | `path` | 空=用后端默认 | 模型目录（相对 `base_dir`）。**留空即用该后端的默认目录**，换后端不必同时改路径 |
| | `device` | `cuda:0` | 运行设备 |
| | `dtype` | `bfloat16` | `bfloat16`/`float16`/`float32`（`kokoro` 后端忽略，它固定 fp32） |
| | `attn_implementation` | `sdpa` | `sdpa`/`eager`（Windows 无 flash-attn；`kokoro` 忽略） |
| | `min_free_vram_mib` | `3500` | **加载前**显存门槛，不足直接拒绝。Kokoro 只需 ~320 MiB，建议降到 800 |
| | `require_gpu` | `true` | `false` 时跳过 GPU/显存校验（测试用） |
| `audio` | `sample_rate` | `24000` | 两个后端都固定输出 24 kHz |
| | `output_dir` | `outputs/service` | 落盘目录（相对 `base_dir`） |
| | `filename_template` | `{timestamp}-{job_id}.wav` | 可用 `{timestamp}`/`{job_id}`/`{speaker}` |
| `generation` | `max_new_tokens` | `1024` | 生成上限（`kokoro` 忽略） |
| | `language` | `Chinese` | 默认语言，或 `auto`。**两个后端都接受人类可读语言名**，Kokoro 内部映射到 `z`/`a`/… |
| | `speaker` | `vivian` | 默认音色；Kokoro 用音色包文件名，如 `zf_xiaoxiao`。传 `音色A,音色B` 可**混合**（见 §7.2） |
| | `max_text_chars` | `2000` | 单条文本上限，`0`=不限 |
| | `allowed_speakers` | `[]` | 白名单，空=用模型自身报告的音色 |
| | `temperature`/`top_p`/`top_k`/`repetition_penalty` | `null` | `null`=用模型自带 `generation_config.json`（`kokoro` 忽略） |
| `queue` | `max_depth` | `8` | **队列上限**，超出立即 `BusyError` |
| | `wait_timeout_s` | `600` | 单作业默认等待上限，`0`=不限 |
| | `history_size` | `200` | 内存中保留的作业记录数 |
| `kokoro` | `max_phonemes` | `500` | **截断防线**。Kokoro 硬上限 510 音素（≈128 汉字），超过会**静默**丢弃内容 |
| | `trim_silence_ms` | `60` | **接缝防线**。每端保留的静音；0=不裁。见 §7.2 |
| | `voices_subdir` | `voices` | 音色包目录名 |
| | `repo_id` | `hexgrad/Kokoro-82M` | 仅用于选择 `ZHG2P` 版本，不会联网 |
| `logging` | `level` | `INFO` | `DEBUG`/`INFO`/`WARNING`/`ERROR` |
| | `jsonl_path` | `logs/tts_service.jsonl` | 空串=不落盘 |
| | `ring_size` | `500` | 内存环形缓冲条数 |
| | `echo_stderr` | `true` | 是否同时打到 stderr |
| `playback` | `enabled` | `false` | 合成后自动播放（只影响 CLI 自动播；宿主按需组合 `tts_service.playback`，见 §9） |
| | `volume` | `1.0` | 播放音量增益，0~4，`1.0`=原声 |
| | `device` | 空 | 输出设备：空=系统默认设备（打开流时检测）；可写设备名（精确→子串）或 `list_output_devices()` 序号。winsound 文件播放不选设备，忽略此字段 |

`kokoro` 段始终会被校验（拼错会报错），但只在 `model.backend == "kokoro"` 时生效。

配置里**不允许未知字段**（拼错会直接报 `ConfigError`，不会静默失效）。

### 1.4 两个开箱配置

| 文件 | 后端 | 用途 |
| --- | --- | --- |
| `config/service.json` | `qwen3` | 默认；与原行为完全一致 |
| `config/service-kokoro.json` | `kokoro` | 输出到 `outputs/service-kokoro/`、日志到 `logs/tts_service_kokoro.jsonl`；**流式策略也不同**（见 §3.5） |

### 1.4 查询与热更新

```python
plugin.describe()          # 插件标识 / 四类接口清单 / 当前配置 / 能力 / 并发模型
plugin.reload_config(path) # 重新读配置；模型相关字段需 stop() 后再 start()
```

---

## 2. 启动接口

管的是**模型生命周期**（不是起进程 —— 本形态与宿主同进程）。

| 方法 | 语义 |
| --- | --- |
| `start(warmup=False)` | 加载模型。**幂等**；含显存预检 |
| `start_if_needed(warmup=False)` | 懒加载：未加载则加载，已加载直接返回状态 |
| `warmup()` | 跑一小段生成预热 CUDA kernel；失败只告警不致命 |
| `stop(drain=False, timeout=30)` | 释放模型与显存。**幂等**；`drain=True` 先跑完队列 |
| `is_ready() -> bool` | 是否可接受请求 |
| `status() -> dict` | 运行状态（见下） |

`with TtsPlugin(...) as plugin:` 也可用（进入即 start，退出即 stop）。

**显存预检**：`start()` 先用 `nvidia-smi` 读 GPU0 剩余显存，低于 `min_free_vram_mib`
抛 `ModelLoadError`，不会硬上导致 OOM 拖死整机。

`status()` 字段：

```python
{
  "name": "qwen3-tts", "version": "1.0.0",
  "ready": True, "stopping": False,
  "queue_depth": 0, "in_flight": 0, "queue_capacity": 8,
  "counters": {"submitted": 5, "completed": 4, "failed": 1, "rejected_busy": 2},
  "loaded": True, "model_dir": "...", "device": "cuda:0",
  "backend": "qwen3",                  # 或 "kokoro"
  "backend_label": "Qwen3-TTS-12Hz-0.6B-CustomVoice",
  "native_batch": True,                # 是否支持一次模型调用生成多条
  "sample_rate": 24000,
  "backend_options": {...},            # 后端专属参数（如 kokoro 的 max_phonemes）
  "runtime_device": "cuda:0", "dtype": "bfloat16",
  "load_seconds": 21.5,
  "speakers": ["vivian", ...], "languages": ["auto", ...],
  "vram_allocated_mib": 2057, "vram_reserved_mib": 2184, "vram_peak_mib": 2217
}
```

`describe()["capabilities"]` 由**后端自述**（不再是硬编码）：`speakers`、`languages`、
`supports_instruct`、`supports_voice_clone`、`native_batch`、`max_text_chars`、`notes`，
顶层另有 `describe()["backend"]`。宿主可据此做功能开关，无需知道自己接的是哪个模型。

---

## 3. 输入输出接口

### 3.1 同步

```python
path: str = plugin.synthesize(text, *, speaker=None, language=None,
                              instruct=None, max_new_tokens=None, out_path=None)
raw: bytes = plugin.synthesize_bytes(text, *, speaker=None, language=None,
                                     instruct=None, max_new_tokens=None)
```

- `synthesize` → 返回**落盘 wav 的绝对路径**。`out_path` 省略时按配置模板自动命名。
- `synthesize_bytes` → 返回 **WAV 字节流，不产生任何文件**（宿主直接送网络/内存）。
- 两者都**经过串行队列**，因此既是同步语义、又不会打乱排队顺序。
- 音色名**大小写不敏感**。

### 3.2 异步

```python
handle = plugin.submit(text, *, speaker=None, language=None,
                       instruct=None, max_new_tokens=None, out_path=None)

handle.job_id            # str
handle.state             # JobState
handle.poll()            # JobRecord | None（不阻塞）
handle.wait(timeout)     # JobRecord（阻塞；失败抛异常）
handle.result(timeout)   # {"job": {...}, "audio_bytes": bytes|缺省}
handle.cancel()          # bool
```

按 job id 查询：

```python
plugin.wait(job_id, timeout)   # 阻塞等
plugin.poll(job_id)            # 非阻塞，返回 JobRecord | None
plugin.job(job_id)             # 实时/归档记录，未知 id 返回 None
plugin.jobs(limit=50)          # 最近作业列表（新→旧）
plugin.cancel(job_id)          # 仅能取消「排队中」的作业
```

`JobRecord` 字段（全部可 JSON 序列化，适合宿主直接入库）：

```python
job_id, state, speaker, language, text_length, text_preview,
submitted_at, started_at, finished_at,
wait_s, generate_s, rtf, audio_seconds, sample_rate,
audio_path, error, error_type
```

`JobState`：`queued` / `running` / `done` / `failed` / `cancelled`

### 3.3 并发语义（重要）

- **单卡串行**：一个 worker 线程，同一时刻只有 1 个作业在生成（GPU 生成不可抢占）。
- **有界队列**：`queue.max_depth` 满了之后，新请求**立即**抛 `BusyError`，绝不无限等待。
- **取消**：只能取消还没开始跑的作业；正在生成的无法中断（`cancel()` 返回 `False` 并告警）。
- **`stop(drain=True)`**：已排队的作业会跑完；超过 `timeout` 仍未开始的会被取消。
- 宿主应根据 `BusyError` 做**降级或重试**，而不是排队等（等也等不到，因为已经被拒了）。

---

### 3.4 批量与流式模式（新增，整句接口不受影响）

三种模式并存，**整句模式是原有能力，行为完全不变**：

| 模式 | 接口 | 用途 |
| --- | --- | --- |
| 整句 | `synthesize` / `synthesize_bytes` / `submit` | 一段文本一次生成 |
| **批量** | `synthesize_batch` / `batch_bytes` / `submit_batch` | 多条文本**一次模型调用**，吞吐提升数倍 |
| **流式** | `open_stream()` → `StreamSession` | 把 TTS 当作 LLM 的流式下游 |

```python
# 批量：一次调用生成多条
paths = plugin.synthesize_batch(["第一句。", "第二句。", "第三句。"])   # → 路径列表
audios = plugin.batch_bytes(["甲。", "乙。"])                        # → WAV 字节列表

# 流式：LLM 每吐一句就喂进去，边生成边拿音频块
session = plugin.open_stream(on_audio=player.write_chunk)   # player 现成实现：StreamPlayer（见 §9.4）
try:
    for delta in llm_stream:
        session.feed_text(delta)          # 增量文本；内部自动按标点切句
finally:
    session.close()                       # flush 剩余文本 + 等生成完
```

#### `StreamSession` 接口

| 方法 | 说明 |
| --- | --- |
| `feed_text(delta)` | 喂入文本增量，内部增量切句（跨调用保留尾巴） |
| `feed_sentences(list)` | 直接喂已切好的句子（上游自己切句时用） |
| `flush_text()` | 声明上游文本结束，把缓冲区剩余内容作为最后一句 |
| `pop_chunks(n)` / `next_chunk(t)` / `chunks(t)` | 拉模式取音频块（列表 / 阻塞单个 / 迭代器） |
| `wait_done(t)` | 等待生成完成 |
| `close(t)` | 结束会话，返回最终统计 |
| `status()` / `error` | 会话状态与错误 |

`AudioChunk` 字段：`index`（顺序号）、`job_id`、`texts`、`waveform`、`sample_rate`、
`audio_seconds`、`generate_s`、`rtf`、`batch_size`、`at`、`first`、`last`。
**`last=True` 表示这是最后一块**，宿主可据此判定播放结束。

> **`last` 不保证一定出现。** 它只在「上游结束后仍有剩余句子凑成尾批」时为 `True`
> （`_is_final_batch()` = 已 drain 且待发队列为空）。若用贪心即发策略（`max_batch=1`，
> Kokoro 推荐配置），每句到达即派发，派发那一刻**不可能知道上游是否已结束**，
> 于是没有任何一块会被标记 `last`。
> **可靠的结束信号是**：`chunks()` 迭代器自然结束、`close()` 返回的
> `status["drained"] == True`，或 `close()` 本身返回。
> 这是"零延迟派发"与"可预测的末块标记"之间的固有取舍，不是 bug。

#### 切句规则

- **只在强标点切**：`。！？!?；;…` 与换行。**逗号不切**——逗号是句内停顿，在那里切会造成
  语义断裂（实测依据见早期实测记录）。
- 片段长于 `weak_split_min_chars`（默认 40）时才允许在逗号处切，避免产出一堆碎句。
- 累计长度不足 `merge_below_chars`（默认 6）的极短片段会与后续片段一起等待；
  `flush()` 时仍会**拆成独立条目**返回，保证"一个条目 = 一句"。
- 无标点且超过 `hard_max_chars`（默认 200）时硬切，避免单条过大。

#### 攒批策略（`streaming` 配置段）

**核心设计**：同一段回答里的相邻句子**尽量放在同一批**，理由有两条：

1. **吞吐**：批越大 RTF 越低（混合长度实测 batch=8→1.17、batch=16→0.63）。批太小会让生成
   追不上播放，用户听到反复卡顿。
2. **连贯性**：同一批内模型能看到完整上下文，韵律更自然；把一段话拆成多个批会让跨批语调断裂。

所以策略是"**尽量攒满 `max_batch` 再发**"：

| 条件 | 行为 |
| --- | --- |
| 队列达到 `max_batch` | 立刻发批 |
| 上游已结束（`flush_text()` / `close()`） | 把剩余的一并发掉，不再等 |
| `first_batch_delay_s > 0` 且已达 `min_batch` | 最多再等这个窗口就发（避免上游停顿导致迟迟不出声） |
| 其他 | 继续攒 |

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `min_batch` | 2 | 触发"等待窗口"的最少句数；**不是**每批精确大小 |
| `max_batch` | 8 | 批上限，也是攒批目标 |
| `first_batch_delay_s` | 0 | >0 时达 `min_batch` 后最多再等这个窗口（秒） |
| `weak_split_min_chars` | 40 | 允许在逗号切分的最小片段长度 |
| `merge_below_chars` | 6 | 极短片段的下限 |
| `hard_max_chars` | 200 | 无标点时的硬切长度 |
| `chunk_queue_size` | 64 | 音频块队列上限，满则丢弃并告警 |
| `max_len_ratio` | 2.5 | **批内长度差异上限**（最长句/最短句）；超过则把短的先发掉，避免 padding 浪费。0 = 关闭 |

**`max_len_ratio` 有副作用**：实测限制长度差异能把首音延迟从 38.6s 降到 7.1s，
但会让批次变碎、吞吐变差（纯生成 RTF 1.35 → 1.86）。文本长度均匀时可放心用；
长度忽长忽短时建议放宽到 4~6 或设 0。完整对比见早期实测记录。

**语义澄清**：实际批大小由「上游喂入速度 vs 生成耗时」的时序决定，`min_batch` 只是等待窗口的
触发线。保证的不变量是：**每批不超过 `max_batch`**、**句数守恒（不丢句）**、
**一个 `AudioChunk` 对应一句**。

#### 攒批策略要按后端调（Kokoro 必须改成 `max_batch=1`）

上面这套「尽量攒满 `max_batch` 再发」是为 **Qwen 的 RTF > 1** 设计的：不攒批，
生成就追不上播放。**换成 Kokoro 后这条前提消失了**（RTF 0.060），继续攒批只会白白
推迟首音：攒 8 句意味着首音要等 8 句上游文本。

| 后端 | 推荐 `streaming` | 首音延迟 | 纯生成 RTF | 连续播放 |
| --- | --- | --- | --- | --- |
| `qwen3` | `min_batch=2 max_batch=8 max_len_ratio=2.5` | 35~39 s | 1.35 | 从 38.6 s 起不中断 |
| `kokoro` | **`min_batch=1 max_batch=1 max_len_ratio=0`** | **0.61 s** | 0.076 | **从 0.61 s 起不中断** |

`config/service-kokoro.json` 已经按右列配好。**这是"伪流式"感消失的关键**：
接口、分块粒度（一句一块）都没变，但首音从 38.6 s 降到 0.61 s。

> 两个后端**都不支持"子句级"流式**（合成到一半就往外吐采样点）：
> Qwen 是自回归逐 token 生成整句，Kokoro 是非自回归卷积一次性出整句。
> 所谓"流式"在两者都是**按句切块**。Kokoro 的意义不是"能真流式"，
> 而是**按句切块这件事终于足够快**（单句 105 ms）——所以不需要再攒批。

#### 两个必须区分的口径

| 指标 | 含义 | 用途 |
| --- | --- | --- |
| **纯生成 RTF** | Σ每批生成耗时 ÷ 总音频时长（**不含**等上游空闲） | 判断模型吞吐能否追上播放 |
| **首音延迟** | 从第一句喂入到第一块音频产出 | 用户感知的等待 |
| **缓冲最小余量** | 从某时刻起播放，缓冲区的最低剩余 | **能否连续播放的唯一正确判据**（≥0 即不中断） |

不要把"等上游 LLM 吐句子的空闲时间"算进 RTF，那会得出虚高的数字。
判断连续播放应看缓冲余量，而不是看 RTF 是否 < 1。

#### 实测性能（RTX 4060 Laptop，8 GB，混合长度文本）

| 配置 | 结果 |
| --- | --- |
| 批量 8 条（一次调用） | RTF **1.21** |
| 逐条对照（2 句） | RTF **4.92** |
| 流式 12 句，`max_batch=8` | 批大小 `[8×8, 4×4]`，**只发 2 次模型调用** |
| ↳ 第 1 批 8 句 | 31.0s 音频 / 35.4s 生成 → RTF **1.14** |
| ↳ 第 2 批 4 句 | 17.6s 音频 / 14.8s 生成 → RTF **0.84** |
| ↳ 首音延迟 | **35.4s** |
| ↳ **连续播放** | **从 35.4s 起不中断**，缓冲最小余量 **17.7s** ✓ |

**关键取舍**：RTF 是**吞吐**指标（模型生成速度 ÷ 音频时长），不是延迟指标。
要连续播放就得先攒够缓冲，**首音延迟必然升高**——本例是等 8 句（约 35s）才出声。
想更快出声就减小 `max_batch`，但 RTF 会变差、可能需要中途停顿等生成。
**没有"又低延迟又连续"的固定配置**，需按场景取舍。

#### 并发与资源

- 流式会话与整句队列**共用同一个 engine 锁**，因此不会并发抢显存；代价是两者相互排队。
- 音频块默认走 `on_audio` 回调；回调抛异常不会拖垮会话，音频块仍可用 `pop_chunks()` 取回。
- `plugin.streams()` 列出活跃会话；`plugin.stop()` 会先收尾所有流式会话再释放模型。

---

## 4. 日志接口

三种接入方式，可任选或叠加：

```python
# ① 构造时注入回调（推荐，实时）
plugin = TtsPlugin(config, log_sink=lambda rec: my_logger.info(rec.to_dict()))

# ② 后置注入 / 取消
plugin.set_log_sink(fn)          # 传 None 取消
plugin.set_job_sink(fn)          # 作业完成回调（成功与失败都触发）

# ③ 主动拉取
plugin.logs(limit=50, level="WARNING", event="job.failed")
plugin.log_stats()               # {level, jsonl_path, buffered, capacity, by_level}
```

`LogRecord` 字段：

```python
ts, level, event, message,
job_id, speaker, language, text_length, text_preview,
duration_s, audio_duration_s, rtf, queue_depth, wait_s, extra
```

**隐私**：日志**不存文本全文**，只存 `text_length` 与 `text_preview`（前 60 字符）。
即使日志泄漏也不会暴露完整业务文本。

事件名（宿主可据此做埋点/告警）：

| event | 级别 | 含义 |
| --- | --- | --- |
| `model.loading` / `model.ready` | INFO | 开始加载 / 加载完成（含耗时、显存） |
| `model.unloaded` | INFO | 模型已释放 |
| `model.warmup` / `model.warmup_failed` | INFO / WARNING | 预热结果 |
| `vram.ok` / `vram.check_unavailable` | DEBUG / WARNING | 显存预检 |
| `job.queued` | INFO | 作业入队（含队列深度） |
| `job.done` | INFO | 作业完成（含 rtf、音频时长） |
| `job.failed` | ERROR | 作业失败（含 `error_type`） |
| `job.cancelled` / `job.cancel_rejected` | INFO / WARNING | 取消结果 |
| `queue.full` | WARNING | 队列满，请求被拒 |
| `synthesis.done` / `synthesis.oom` | DEBUG / ERROR | 单次生成明细 / 显存不足 |
| `service.started` / `service.stopped` / `service.drain_cancelled` | INFO / WARNING | 服务生命周期 |
| `config.reloaded` | INFO | 配置热更新 |

JSONL 格式：每行一个合法 JSON 对象，**追加**写（重启不覆盖历史），空字段不落盘以保持紧凑。

---

## 5. 错误类型

宿主**按类型分支**，不要匹配字符串：

| 异常 | 触发条件 | 宿主应对 |
| --- | --- | --- |
| `NotReadyError` | 未 `start()` 就请求、正在停止 | 先 `start_if_needed()` |
| `BusyError` | 队列满（附 `queued` / `max_depth`） | **降级或稍后重试** |
| `SynthesisError` | 文本为空/过长、音色未知、生成失败 | 检查入参；`error` 里保留底层类型名 |
| `JobTimeoutError` | `wait()` 超时 | 继续 `poll()` 或放弃 |
| `JobCancelledError` | 作业被取消 | 忽略 |
| `ModelLoadError` | 模型目录缺失、显存不足、CUDA 不可用 | 修环境后重试 |
| `ConfigError` | 配置字段非法/未知 | 修配置（构造期就报错） |

共同基类：`TtsError`（除 `ConfigError` 继承 `ValueError`）。

---

## 6. CLI 契约

```
tts.bat                        # 常驻交互会话（默认）
tts.bat say "文本" -o out.wav   # 一次性：生成后退出，stdout 打印 wav 路径
tts.bat say --stream "多句文本" # 流式合成并即时播放（边生成边播，不出 wav 文件）
tts.bat play out.wav           # 播放本地 wav（不加载模型；可多个按顺序播）
tts.bat status                 # 打印 JSON 状态
tts.bat devices                # 列出音色、语言与音频输出设备
```

通用参数：`--config` `--base-dir` `--speaker` `--language` `--out`
`--max-new-tokens` `--no-warmup` `--play` `--volume` `--device` `-v`
（`say` 专属：`--stream`）

交互模式命令：

| 命令 | 作用 |
| --- | --- |
| `:speaker <名>` / `:lang <语言>` / `:out <目录>` / `:tokens <n>` | 调整会话参数 |
| `:play [on|off]` / `:stop` / `:mute` | 自动播放开关 / 停止当前播放 / 关播放并停 |
| `:volume <0~4>` | 播放音量 |
| `:stream <文本>` | 流式合成并即时播放（边生成边播） |
| `:device <名|序号>` | 切换播放输出设备（默认系统默认设备） |
| `:config` / `:status` / `:devices` | 查询配置 / 状态 / 能力（含音频设备清单） |
| `:jobs [n]` / `:log [n]` | 查看作业 / 日志 |
| `:help` | 帮助 |
| `:q` `:quit` `:exit` | 退出 |

裸文本即合成并打印路径；空行忽略；未知命令/非法音色只提示不崩。
退出码：`0` 成功，`1` 其他错误，`2` 配置错误，`3` 繁忙，`4` 超时，`5` 已取消，`130` 中断。

---

## 7. 能力边界（0.6B-CustomVoice）

- 9 个固定音色：`vivian` `serena` `uncle_fu` `dylan` `eric` `ryan` `aiden` `ono_anna` `sohee`
- 11 种语言：`auto` + 中/英/日/韩/德/法/俄/葡/西/意
- **不支持** `instruct` 风格指令；**不支持**声音克隆
  （`describe()` 里显式声明为 `False`，宿主可据此做功能开关）
- 需要风格控制 → 换 `1.7B-CustomVoice`；需要克隆 → 换 `Base` 系列

### 7.1 模型后端可换（2026-09-24 已实现）

**`model.backend` 决定用哪个模型**，当前支持 `qwen3` 与 `kokoro`（别名如 `qwen-tts`、
`kokoro-82m` 也认）。切后端只改配置，不动代码：

```jsonc
// config/service.json
{ "model": { "backend": "qwen3",  "path": "" } }              // 默认，行为与原来完全一致
{ "model": { "backend": "kokoro", "path": "", "min_free_vram_mib": 800 },
  "generation": { "speaker": "zf_xiaoxiao", "language": "Chinese" },
  "streaming":  { "min_batch": 1, "max_batch": 1, "max_len_ratio": 0 } }
```

模型专属逻辑全部收在 `tts_service/backends/`：

| 文件 | 作用 |
| --- | --- |
| `backends/base.py` | `TtsBackend` 抽象：`load` / `capabilities` / `generate` + 可选钩子（`unload`/`runtime_device`/`warmup_text`/`describe_extra`） |
| `backends/qwen3.py` | 原 `engine.py` 里的 Qwen 三段代码原样搬过来（行为不变） |
| `backends/kokoro.py` | Kokoro-82M：本地权重、按音素数精确切分、静音裁剪 |
| `backends/__init__.py` | 注册表：`create_backend(name)` / `available_backends()` / `default_model_path(name)` |

`TtsEngine` 现在只负责**与模型无关**的事（显存预检、状态上报、串行锁、把请求交给后端）。
`plugin.py` / `streaming.py` **一行都没改**——它们本来就只通过
`engine.synthesize_batch(...)` 触达模型。新增后端只需实现 3 个抽象方法 + 在注册表加一行。

不同后端的能力差异**由后端自述**（`capabilities()`），`describe()` 不再硬编码：

| 能力 | `qwen3` | `kokoro` |
| --- | --- | --- |
| 音色 | 9 | **54**（含 4 女 4 男中文） |
| 语言 | 11 | 8（日语需另装 `misaki[ja]`） |
| `instruct` 风格指令 | 不支持 | 不支持 |
| 声音克隆 | 不支持 | 不支持 |
| 一次调用生成多条（`native_batch`） | 支持 | 不支持（顺序处理，但 RTF 0.06 不需要批） |
| 采样率 | 24000 | 24000 |
| 加载 / 显存 | 6.5~7.1 s / 2057 MiB | **1.4 s / 318 MiB** |

### 7.2 Kokoro 后端的两个「静默坑」（后端已就地处理）

换后端最容易踩的两个坑，**都在后端内部解决了**，宿主不需要知道：

1. **510 音素静默截断**：`KPipeline` 超过 510 音素会 `ps[:510]` **无声丢内容**
   （那条 warning 被 `logger.disable("kokoro")` 关掉了；实测从第 9 句起音频时长
   冻结在 19.40 s 一动不动）。`kokoro.max_phonemes`（默认 500）是防线：
   后端按**实际音素数**（不是猜字符数）先强标点、必要时二分硬切，
   因此 `generation.max_text_chars` 写 2000 也不会丢内容。
2. **逐句接缝静音 +1.18 s**：Kokoro 每句自带约 350 ms 首静音 + 750 ms 尾静音，
   拼接后每个接缝多出 +1.18 s（Qwen 同口径只有 +0.21 s）。
   `kokoro.trim_silence_ms`（默认 60）裁掉首尾静音后，与整段一次合成只差 +0.10 s。
   **副作用**：音频时长变短 → 服务上报的 RTF 会略微变大（少算了静音），这是如实的。

另外 `warmup` 对 Kokoro **从"可选"变成"必须"**：冷启动首音 3.32 s vs 暖机 0.105 s（31.7×）。
`start(warmup=True)` 会自动调用，别关。

#### 混合音色（把两个音色平均成一个）

Kokoro 的 `KPipeline.load_voice()` 支持一次给多个音色，内部做**算术平均**
（`torch.mean(torch.stack(packs), 0)`），产物仍是标准的 `(510,1,256)` 音色包，管线零改动。

**但服务层的音色校验会挡住它**：`plugin.py` 用
`generation.allowed_speakers or engine.speakers` 校验，而混音串
`"zf_xiaoxiao,zf_xiaoyi"` 不在模型自报的音色清单里，会直接抛 `SynthesisError`。
所以要**两处都改**：

```jsonc
"generation": {
  "speaker": "zf_xiaoxiao,zf_xiaoyi",
  "allowed_speakers": ["zf_xiaoxiao", "zf_xiaoyi", "zf_xiaoxiao,zf_xiaoyi"]
}
```

**`allowed_speakers` 一旦非空就整体替换自动清单**（`or` 语义，不是追加）。
上面这样写，等于只开放这 3 个音色，其余 51 个都会变成"未知音色"。
想保留全部单音色又允许混合，就得把 54 个名字也列进去。

其他要点：

- **加权**：重复写名字即可，`"zf_xiaoxiao,zf_xiaoxiao,zf_xiaoyi"` = 2:1。
- **CLI 不好用**：交互模式的 `:speaker` 走的是同一套校验（`engine.speakers`），
  所以**没法在运行期切到混音串**，只能走配置。一次性模式和 `synthesize()` 传 `speaker=` 也一样受校验。
- **文件名安全**：`{speaker}` 模板里的逗号会被 `_UNSAFE_FILENAME` 换成 `-`，
  所以落盘名是 `zf_xiaoxiao-zf-xiaoyi` 这种，不会出现逗号。
- **`describe()` 里看不到它**：混音音色是"请求侧的组合"，不会出现在 `capabilities.speakers` 里。

> 默认配置用单音色 `zf_xiaoxiao`；要混合音色在请求里传 `音色A,音色B` 即可。

---

## 8. 自测

```powershell
# 服务层逻辑（假模型，不占显存，秒级）
.venv\Scripts\python.exe tools\test_service.py

# 真实模型端到端（插件 + 队列 + 过载 + 日志）—— Qwen 专用旧脚本
.venv\Scripts\python.exe tools\verify_e2e.py

# CLI 交互与一次性模式（子进程驱动）
.venv\Scripts\python.exe tools\verify_cli.py

# ★ 后端无关验证：同一套断言跑任意后端（换 backend 后请跑这个）
.venv\Scripts\python.exe tools\verify_backend.py                                    # qwen3（默认配置，约 4 分钟）
.venv\Scripts\python.exe tools\verify_backend.py --config config/service-kokoro.json # kokoro（约 1 分钟）
.venv\Scripts\python.exe tools\verify_backend.py --config config/service-kokoro.json --only stream
```

`verify_backend.py` 的断言全部与模型无关（读后端自述的能力，不硬编码音色/语言数量），
覆盖四类接口 + 队列 + 过载 + 日志 + 流式 + 连续播放判据，
因此**同一条命令**可以在两个后端上跑出等价结论。

---

## 9. 播放接口（`playback`，2026-09 新增）

合成只负责产出 wav，「出声」由独立的 `tts_service/playback.py` 提供——
**不在四类接口契约内**，宿主按需组合，`TtsPlugin` / `streaming.py` 一行未改。
两层能力：文件播放（winsound，Windows 标准库，**零新依赖**）与流式播放
（sounddevice `OutputStream`，**可选依赖**，导入期不加载）。

### 9.1 宿主组合方式（文件播放）

```python
from tts_service import TtsPlugin
from tts_service.playback import WavPlayer

with WavPlayer(volume=1.0) as player:      # 常驻播放器，支持 with
    plugin = TtsPlugin.from_config_file("config/service.json")
    plugin.start()
    try:
        path = plugin.synthesize("你好，世界")
        player.play(path, wait=True)        # 阻塞播完；wait=False 立即返回
    finally:
        plugin.stop()
```

| API | 说明 |
| --- | --- |
| `WavPlayer(sink=None, volume=1.0)` | `sink` 可注入（测试假设备 / 非 Windows 自定义后端） |
| `play(source, *, wait, volume, timeout)` | 播 wav 路径或字节；再次 `play` 自动抢占旧播放 |
| `stop()` / `wait(t)` / `is_playing` / `error` | 停止 / 等播完 / 状态 / 最近一次设备错误 |
| `close()` | 幂等收尾（进程退出不调用也可，daemon 线程） |
| `play_file(source, ...)` / `stop_playback()` | 模块级便捷接口（共享默认播放器） |

### 9.2 流式播放（`StreamPlayer`，边生成边播）

承接 `open_stream(on_audio=...)` 的音频块；sounddevice 是**可选依赖**——
导入期不加载（没有它 `tts_service` 照常 import），首次写入才打开设备流。

```python
from tts_service.playback import StreamPlayer

player = StreamPlayer(volume=1.0)                          # 默认系统输出设备
session = plugin.open_stream(on_audio=player.write_chunk)  # 即 §3.4 示例里的 player
try:
    for delta in llm_stream:
        session.feed_text(delta)
finally:
    stats = session.close()      # 等生成完（chunks_emitted / generated_audio_s）
    player.close()               # 默认 drain：播完缓冲再关
```

| API | 说明 |
| --- | --- |
| `write(waveform, sample_rate)` | 入队一段音频；首次调用懒开设备流；中途换采样率报 `PlaybackError` |
| `write_chunk(chunk)` | 直收 `AudioChunk`（鸭子类型：只读 waveform / sample_rate） |
| `pause()` / `resume()` / `stop()` | 暂停（缓冲保留）/ 继续 / 清空缓冲立即静音（流保持打开） |
| `drain(timeout)` / `close(drain=True)` | 等缓冲播完 / 收尾（默认播完再关，幂等） |
| `buffered_seconds` / `played_seconds` / `underruns` | 缓冲余量（§3.4 口径）/ 已播时长 / 欠载计数 |
| `device_info` | 实际打开的输出设备信息（懒开流之前为 None） |

**线程模型**：写入侧（`on_audio` 回调线程）只做格式归一 + 入队；PortAudio
回调线程只做「取数 → 填 outdata」，缓冲不足补静音。两侧仅经 deque / 整数
通信（GIL 原子），回调线程无锁无阻塞。`underruns` 含句间正常间隙，解读要
配合 `buffered_seconds` 是否频繁归零——连续播放的判据仍是 §3.4 的「缓冲余量 ≥0」。

**输出设备策略**：

- **默认**：`device=None/""` 用系统默认输出设备（PortAudio 默认语义）；
- **启动检测**：`default_output_device()` 返回默认设备信息；CLI 交互模式启动
  时打印一行「播放设备: …」；
- **自行选择**：`StreamPlayer(device=...)` 接受设备名（精确 → 子串匹配）或
  `list_output_devices()` 里的序号；配置 `playback.device`、CLI `--device`、
  交互 `:device <名|序号>` 三层均可指定（优先级：CLI > 配置 > 系统默认）；
  实际打开的设备记录在 `device_info`。
- winsound 文件播放**不支持选设备**（Windows API 限制），`playback.device`
  对它无效。

### 9.3 必须知道的语义（源自 winsound 的约束）

- **完成时刻是估算**：winsound 没有「播完了吗」的查询接口，`wait=True` 等的是
  「wav 头时长 + 余量」事件，误差 ~100ms 级；wav 头解析失败时按 0 处理（声音仍正常播）。
- **winsound 异步必须走临时文件**：CPython 禁止 `SND_MEMORY | SND_ASYNC`
  （`RuntimeError: Cannot play asynchronously from memory`）。sink 每次播放写
  `tts_play_*.wav` 到系统临时目录根下（不新建子目录），播完回收，启动时清扫 10 分钟以上
  的旧文件。
- **start/stop 同线程**：`SND_PURGE` 只停「本线程启动」的播放，所以播放/停止都由
  播放器自己的 worker 线程执行，`play()` / `stop()` 任意线程调用只是投递命令；
  停止/抢占的响应延迟 ≈ 50ms。
- **音量在采样点做**：仅 16-bit PCM（两个后端经 soundfile 落盘的默认格式），
  增益 + 硬限幅；其他格式原样播放（音量无效、不报错）。
- **错误按类型分支**：播放失败抛 `PlaybackError`（`TtsError` 子类）；`wait=False`
  时的设备错误记录在 `player.error`，worker 线程不会死。

### 9.4 自测

```powershell
# 假设备/假流，秒级，不发声
.venv\Scripts\python.exe tools\test_playback.py
.venv\Scripts\python.exe tools\test_playback_stream.py

# 真设备（静音/短音样本，会真实出声）
set RUN_PLAYBACK_TESTS=1 && .venv\Scripts\python.exe tools\test_playback.py
set RUN_PLAYBACK_TESTS=1 && .venv\Scripts\python.exe tools\test_playback_stream.py
```
