# INTEGRATION —— 插件化集成指南

> voice 服务可以**作为插件嵌进其它服务**（`asr_service` 包，回调式 API），
> 也可以直接运行识别脚本（见 §1）。

## 1. 直启脚本

设好环境变量后直接运行脚本（变量的定义见 [README.md](README.md)「安装依赖」）：

```powershell
$env:PYTHONPATH = "<仓库根>\voice\site-packages"
$env:MODELSCOPE_CACHE = "<仓库根>\voice\models"
$env:MODELSCOPE_HOME = "<仓库根>\voice\.modelscope"

<你的 Python>\python.exe ptt_sensevoice.py                # 默认 = 按住 F9 说话
<你的 Python>\python.exe kws_sensevoice.py               # 关键词唤醒模式（"小云小云"）
<你的 Python>\python.exe hello_sensevoice.py             # 文件转文字演示
<你的 Python>\python.exe test_pipeline.py                # 管线通路测试（离线，不用麦克风）
<你的 Python>\python.exe kws_sensevoice.py --selftest    # KWS 离线通路测试（离线，不用麦克风）
<你的 Python>\python.exe ptt_sensevoice.py --list-devices   # 列出音频设备
```

原来的 `voice.bat ptt --key space` 这类参数，现在直接作为同一脚本的命令行参数传入
（参数名不变）。若识别依赖已并入 `voice/voice-output/.venv`，也可以从那里起解释器，
或按 `config.json` 的 `voice.asr_python` 直启脚本。

## 2. 作为插件嵌入（推荐）

### 2.1 引擎（文件/内存 → 文本）

```python
import sys
sys.path.insert(0, r"<仓库根>\voice")   # 一次性；或把 voice/ 加入 PYTHONPATH（路径按本机填写）

import asr_service                              # 导入即完成环境自举

engine = asr_service.create_engine()            # 懒加载：首次转写才加载模型
result = engine.transcribe_file("data/sample.wav")   # 任意本地音频（样例不随仓库分发）

print(result.text)              # 最终拼接文本
print(result.n_segments)        # VAD 分段数
for seg in result.segments:     # 分段明细
    print(seg.start_ms, seg.end_ms, seg.text)

# 内存里已有音频（int16 单声道，任意采样率）：
r2 = engine.transcribe_array(audio_i16, sr)
```

### 2.2 交互会话（麦克风 → 回调）

```python
engine = asr_service.create_engine(lazy=False)   # 服务启动阶段就预热模型

# 按键说话
ptt = asr_service.PushToTalkSession(
    engine, ptt_key="f9",
    on_result=lambda result, wav: print("识别:", result.text),
)
ptt.run()            # 阻塞运行；Ctrl+C 或 ptt.stop() 结束

# 关键词唤醒
def on_wake(keyword, score):
    print(f"唤醒: {keyword} ({score:.2f})")

kws = asr_service.WakeWordSession(
    engine, keyword="小云小云", score=0.0,
    on_wake=on_wake,
    on_result=lambda result, wav: print("识别:", result.text),
)
kws.run()
```

### 2.3 回调一览

| 回调 | 触发时机 | 签名 |
| --- | --- | --- |
| `on_result` | 一段录音完成落盘并识别后 | `(result: TranscriptionResult, wav_path: Path)` |
| `on_status` | 过程提示（录音中/已提交/忽略等） | `(message: str)` |
| `on_wake` | 仅唤醒模式：检测到唤醒词 | `(keyword: str, score: float)` |

`TranscriptionResult` 字段：`text / segments / n_segments / vad_ms / asr_ms /
audio_duration_s / segment_dir / source / sample_rate / proc_s`。
录音（含分段 `rec_..._segNN.wav`）默认存 `voice\data\recordings\`，
可在会话构造参数 `recordings_dir=` 中改向。

### 2.4 下游获取识别结果的三种方式

| 方式 | 适用场景 | 说明 |
| --- | --- | --- |
| ① 进程内回调（推荐） | 下游是 Python 服务 | `on_result(result, wav_path)` 直接拿到 `TranscriptionResult` 对象，无需解析文本 |
| ② 子进程 + stdout 约定行 | 下游是任意语言/脚本 | 启动 `ptt_sensevoice.py` / `kws_sensevoice.py` 作为黑盒，按行前缀解析输出（见下表）；建议同时把 stderr 过滤掉（funasr/tqdm 日志在 stderr） |
| ③ 读录音存档 | 事后比对/复核 | 直接读 `data\recordings\rec_*.wav` 与分段 `rec_..._segNN.wav`，自行转写或用 `test_pipeline.py` 复跑 |

方式 ② 的 stdout 行约定（每行独立、行首即前缀，便于逐行匹配）：

| 行前缀 | 含义 |
| --- | --- |
| `[识别结果] ` | 最终拼接文本（取该行去掉前缀后的内容即可） |
| `  segNN [起-止 ms] ` | 多段时的分段明细 |
| `[录音文件] ` | 本次录音 WAV 路径与统计信息 |
| `[唤醒] ` | 仅唤醒模式：命中唤醒词 |
| `[录音中...]` / `[已提交]` | 状态提示 |
| `[忽略] ` | 误触/无有效语音，未进入识别 |
| `[错误] ` / `[提示] ` | 异常与自适应行为提示 |

> 需要结构化字段（分段/耗时/采样率）时请用方式 ①，stdout 只保证文本级信息。

## 3. 自举行为说明

`import asr_service` 时（全部 setdefault，不覆盖外部配置）：

1. 把 `voice/site-packages`（依赖目录）与 `voice/` 挂进 sys.path；
2. `MODELSCOPE_CACHE -> voice\models`、`MODELSCOPE_HOME -> voice\.modelscope`；
3. 如果依赖目录里带 `sitecustomize`，会显式导入它（用来修 `--target` 安装下的
   distutils 兼容问题；没有这个模块就静默跳过）。

因此**嵌入方不需要设置任何环境变量**，只要 `voice/` 可被 import 即可。

### 3.1 统一配置文件 config.toml

可调参数全部集中在 `voice/config.toml`（带中文注释），按段组织：

| 段 | 内容 |
| --- | --- |
| `[engine]` | 推理后端（torch，sherpa 预留）、设备（auto/cpu/cuda:0）、懒加载、采样率 |
| `[pipeline]` | ASR/VAD 模型 ID、VAD 单段上限、切片保护垫、最短段过滤 |
| `[ptt]` | 误触时长门槛、默认 PTT 键 |
| `[kws]` | 唤醒模型 ID、唤醒词、置信度门槛、滑窗/端点参数 |
| `[mic]` | 回调块长、噪声底 EMA / 语音门限 |
| `[paths]` | 模型缓存、SDK 目录、录音存档目录 |

修改保存后**重启生效**；加载器 `voice_config.py` 以内置默认值兜底（配置缺失/损坏
只警告不崩溃）。CLI 的 `--key/--score/--device` 等参数不传时也回落到 config.toml。

## 4. 内存与资源要求（重要）

| 场景 | 内存峰值 | 说明 |
| --- | --- | --- |
| 引擎完整加载（ASR + VAD 常驻） | **约 2~3 GB** | SenseVoiceSmall fp32 + torch 运行时；服务运行期间常驻 |
| 仅 KWS 模型（--selftest 等） | 约 0.5 GB | 小模型，秒级加载 |
| 单次转写推理 | +0.2~0.5 GB | 随音频时长浮动 |

- **启动服务前确认系统可用内存 ≥ 4 GB**，否则可能拖垮其它程序
  （2026-09-22 实测教训：内存紧张时重复加载模型引发系统级内存压力）；
- 嵌入方应复用**同一个 engine 实例**（模型只加载一次），不要每个请求新建引擎；
- 短时任务可用 `create_engine()`（懒加载）+ 用完即弃进程；常驻服务用
  `create_engine(lazy=False)` 在启动阶段预热。

## 5. 与现有 CLI 的对应关系

| CLI（命令行外壳） | 包内实现 |
| --- | --- |
| `ptt_sensevoice.py` | `asr_service.PushToTalkSession` |
| `kws_sensevoice.py` | `asr_service.WakeWordSession` + `KwsWatcher` |
| `hello_sensevoice.py` | `sensevoice_pipeline.SenseVoicePipeline`（初验基线，保持直连） |
| `test_pipeline.py` / `test_service.py` | 管线/包的通路测试 |

CLIs 与包行为完全一致；CLI 只负责参数解析与控制台输出。

## 6. 现状

本文只描述当前已实现的能力；端侧小模型、流式识别、HTTP 服务等都没有做。
