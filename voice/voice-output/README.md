# Qwen3-TTS-12Hz-0.6B 本地部署（voice-output）

本目录是 **Qwen3-TTS-12Hz-0.6B** 的本地部署工作区：独立 Python 环境 + 本地模型权重 +
GPU 推理测试脚本。所有缓存、临时文件都落在 `voice-output/` 内，不写系统目录。

状态：**部署完成、GPU 测试通过**（两次实测见 [§7](#7-实测结果)），并已封装为完整服务
（两种形态见 [`SERVICE.md`](SERVICE.md)）。

> **服务化产物**（`tts_service/`）：独立 CLI 服务 + 可集成插件，四类接口
> （配置 / 启动 / 输入输出 / 日志）。集成方请直接看 `SERVICE.md`。

> **Kokoro-82M 对照部署**（见 [§10](#10-kokoro-82m-对照部署2026-09-24)）：纯生成 RTF **0.060**、
> 暖机首音 **105 ms**、可连续播放；单条速度约为 Qwen 的 **80 倍**（RTF 0.060 vs 4.94），
> 即便对上 Qwen 最好的攒批配置（RTF 1.35）也快 **22 倍**。代价是 **130 汉字以上静默截断**与
> **逐句接缝 +1.18 s**（都有解），语言从 11 种降到 8 种。

---

## 1. 环境要求

用独立的 Python 3.12 虚拟环境（`voice-output/.venv`）+ CUDA 版 torch：

- 官方包 `qwen-tts==0.1.1` 把依赖钉在 `transformers==4.57.3`，与 `voice/voice-input`
  用的 transformers 属于两条互斥依赖线，因此两边各用一个环境（别混装）。
- 上 GPU 必须用 pytorch.org 的 cu126 wheel：PyPI 上 Windows 的 torch 只有 CPU 版。
- 另有非官方兼容包 `qwen-tts-hf`，要求 `transformers>=5.15.1`，与上式不能同环境共存。

---

## 2. 目录结构

```
voice-output/
├─ .venv/                     # 独立虚拟环境（Python 3.12.10）
├─ tts_service/               # ★ 服务化封装（CLI + 可集成插件，见 SERVICE.md）
│  ├─ config.py               #   配置加载：默认值 → JSON → 环境变量 → 代码覆盖
│  ├─ engine.py               #   推理内核：模型生命周期 + 显存预检 + 生成（模型无关）
│  ├─ backends/               # ★ 模型后端（config.model.backend 选择）
│  │  ├─ base.py              #   TtsBackend 抽象 + 静音裁剪等共用工具
│  │  ├─ qwen3.py             #   Qwen3-TTS-12Hz-0.6B-CustomVoice 后端
│  │  ├─ kokoro.py            #   Kokoro-82M 后端（音素数切分 + 静音裁剪）
│  │  └─ __init__.py          #   注册表：create_backend / available_backends
│  ├─ plugin.py               #   插件主体：四类接口 + 串行队列 + 作业句柄
│  ├─ streaming.py            #   流式模式：按句摄入、按批合成、块式产出
│  ├─ playback.py             #   播放：文件播放（winsound，零新依赖）+ 流式播放（sounddevice，可选依赖；sink/流工厂可注入）
│  ├─ logging.py              #   日志接口：注入 sink + 环形缓冲 + JSONL
│  ├─ errors.py               #   错误类型（宿主按类型分支）
│  └─ cli.py                  #   独立 CLI：一次性 + 常驻交互
├─ config/service.json        # 服务配置（backend=qwen3，默认）
├─ config/service-kokoro.json # 服务配置（backend=kokoro，开箱可用）
├─ tts.bat                    # ★ 服务 CLI 一键入口
├─ models/
│  ├─ Qwen3-TTS-12Hz-0.6B-CustomVoice/     # 主模型 2498 MB
│  │  └─ speech_tokenizer/                  # 12Hz 语音分词器 682 MB（仓库自带）
│  ├─ Qwen3-TTS-Tokenizer-12Hz/             # 分词器独立副本（备查，推理不必须）
│  └─ Kokoro-82M/                           # 对照模型：权重 327 MB + voices/ 54 个音色包
├─ tools/
│  ├─ test_service.py         # 服务层自测（假模型，秒级，不占显存）
│  ├─ test_playback.py        # 播放器自测（假设备，秒级，静音；真设备用例由 RUN_PLAYBACK_TESTS 门控）
│  ├─ test_playback_stream.py # 流式播放自测（假流，秒级，静音；真设备用例同上门控）
│  ├─ verify_e2e.py           # 真实模型端到端：插件 + 队列 + 过载 + 日志
│  ├─ verify_backend.py       # ★ 后端无关验证：同一套断言跑 qwen3 / kokoro
│  ├─ verify_cli.py           # CLI 交互与一次性模式验证
│  ├─ check_env.py            # 自检：GPU / 显存 / 包版本 / 模型文件
│  ├─ download_model.py       # 从 ModelScope 拉权重（缓存全部落在本目录）
│  ├─ test_qwen3_tts.py       # 底层推理测试（含显存预检）
│  ├─ verify_wav.py           # 校验 wav 是否为真实音频（非静音）
│  ├─ verify_host_integration.py # ★ 上游宿主视角对接一致性验证（stdlib-only，18 项断言）
│  ├─ fetch_parallel.py       # 多线程分块下载大 wheel（断点续传）
│  ├─ find_wheel_url.py       # 查镜像上的 wheel 地址
│  ├─ list_ms_files.py        # 查看 ModelScope 仓库文件清单/体积
│  ├─ kokoro_lib.py           # Kokoro 加载/合成封装（不依赖 tts_service）
│  ├─ download_kokoro.py      # 从 ModelScope 拉 Kokoro-82M 权重 + 54 个音色包
│  ├─ fetch_spacy_en_model.py # 装 misaki 英文 G2P 需要的 en_core_web_sm
│  ├─ kokoro_check.py         # Kokoro 部署自检
│  ├─ kokoro_probe_rtf.py     # Kokoro 纯生成 RTF（含 g2p/model 拆分）
│  ├─ kokoro_probe_ttfa.py    # Kokoro 首音延迟（冷/暖/首句长度/攒批）
│  ├─ kokoro_probe_stream.py  # Kokoro 连续播放缓冲分析（逐句 vs 攒 8 句）
│  ├─ kokoro_probe_longtext.py# Kokoro 510 音素截断实证
│  ├─ kokoro_probe_seams.py   # Kokoro 逐句接缝静音 + 裁剪对照
│  ├─ kokoro_probe_langs.py   # Kokoro 多语言覆盖
│  └─ kokoro_make_ab.py       # Kokoro 听感 A/B 素材生成
├─ docs/
│  └─ host-integration.md      # 上游主服务对接指南（跨进程契约与验收）
├─ outputs/                   # 生成的 wav（service/ 子目录为服务输出，kokoro/ 为对照输出）
├─ logs/                      # 安装 / 下载 / 推理 / 服务 JSONL 日志
├─ cache/                     # wheel、临时目录、HF 缓存
├─ constraints.txt            # 钉住 CUDA torch，防止被 CPU 版覆盖
├─ run_tts.bat                # 底层推理测试入口（非服务）
├─ SERVICE.md                 # ★ 服务接口契约（集成方必读）
└─ README.md
```

---

## 3. 安装步骤（已完成，可复现）

### 3.1 模型权重（ModelScope）

```powershell
python tools\download_model.py          # 主模型 + 分词器，约 2.5 GB
```

### 3.2 独立 venv

```powershell
python -m venv .venv
```

### 3.3 CUDA 版 PyTorch

PyPI 上 Windows 的 torch 只有 CPU 版，CUDA 轮子要取 pytorch.org 的 cu126（约 2.5 GB）：

```powershell
.venv\Scripts\python.exe -m pip install torch==2.9.1+cu126 torchaudio==2.9.1+cu126 `
  --index-url https://download.pytorch.org/whl/cu126
```

下载慢时可以用 `tools/fetch_parallel.py` 分块并行取 wheel，再从本地 wheel 安装
（`--no-index --no-deps`）。

### 3.4 其余依赖

```powershell
$py = ".venv\Scripts\python.exe"

# torch 自身运行时依赖
& $py -m pip install filelock typing-extensions sympy networkx jinja2 fsspec setuptools

# 推理栈（显式列出，避开 gradio 的不可满足分支，见 §9）
& $py -m pip install -c constraints.txt transformers==4.57.3 accelerate==1.12.0 `
    numpy librosa soundfile onnxruntime einops "huggingface-hub<1.0" `
    safetensors tokenizers regex requests tqdm packaging pyyaml psutil

# qwen-tts 本体：必须 --no-deps（否则 pip 会去解 gradio -> huggingface-hub>=1.16 死循环）
& $py -m pip install --no-deps qwen-tts==0.1.1
& $py -m pip install sox        # 包导入期就需要，缺了直接 ImportError
```

版本：`torch 2.9.1+cu126` / `torchaudio 2.9.1+cu126` / `transformers 4.57.3` /
`qwen-tts 0.1.1` / `accelerate 1.12.0`。

---

## 4. 运行方式

```powershell
# 自检：GPU、显存、包版本、模型文件
.venv\Scripts\python.exe tools\check_env.py

# 推理测试（默认写 outputs\hello_qwen3_tts.wav）
run_tts.bat

# 自定义文本 / 音色
run_tts.bat --text "今天天气不错，我们出去走走吧。" --speaker serena --language Chinese
run_tts.bat --text "Hello from local TTS." --speaker ryan --language English

# 校验生成的音频不是静音
.venv\Scripts\python.exe tools\verify_wav.py outputs\hello_qwen3_tts.wav

# 播放已有 wav（不加载模型，秒开；可一次多个按顺序播）
tts.bat play outputs\hello_serena_short.wav outputs\hello_qwen3_tts.wav

# 生成后自动播放（say 等播完再退出；交互模式用 :play 开关、:volume 调音量）
tts.bat say "今天天气不错，我们出去走走吧。" --play

# 流式合成并即时播放：每生成一句立刻播一句，不等整段合成完（首句即出声）
tts.bat say --stream "你好。现在验证流式播放。每生成一句就立刻播放一句。"

# 指定播放输出设备（名字或序号；缺省用系统默认设备，交互模式 :device 切换）
tts.bat say --stream "你好。" --device "扬声器"
```

`test_qwen3_tts.py` 参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--text` | 中文示例句 | 待合成文本 |
| `--language` | `Chinese` | `Chinese`/`English`/`Japanese`… |
| `--speaker` | `Vivian` | 音色（大小写不敏感），见 §5 |
| `--instruct` | 空 | 风格指令；0.6B-CustomVoice **不支持**，见 §5 |
| `--out` | `outputs\hello_qwen3_tts.wav` | 输出路径 |
| `--dtype` | `bfloat16` | `bfloat16` / `float16` / `float32` |
| `--attn` | `sdpa` | `sdpa` / `eager`（flash-attn 未装） |
| `--max-new-tokens` | `1024` | 生成上限（音频 token 上限） |
| `--skip-vram-check` | 关 | 跳过显存预检 |

**显存预检**：脚本在加载模型**之前**用 `nvidia-smi` 读 GPU0 剩余显存，低于 **3500 MiB**
直接退出（exit code 3）并提示，不会硬上导致 OOM。

---

## 5. 模型能力边界

- **9 个预置音色**（模型返回小写名）：
  `vivian`、`serena`、`uncle_fu`、`dylan`、`eric`、`ryan`、`aiden`、`ono_anna`、`sohee`。
  建议用各音色母语以获得最佳效果（dylan=北京话、eric=四川话）。
- **支持语言**：`auto` + chinese、english、japanese、korean、german、french、russian、
  portuguese、spanish、italian。
- **仅 0.6B-CustomVoice**：只有固定 9 个音色；**不支持 `instruct` 风格指令**，
  也**不支持声音克隆**。要风格控制需 `1.7B-CustomVoice`，要克隆需 `Base` 系列。
- 12Hz 分词器随主模型仓库一起分发（`speech_tokenizer/` 子目录），本地目录加载**不需要联网**。

---

## 6. 性能参考（RTX 4060 Laptop，8 GB，bf16 + sdpa）

| 项目 | 实测 |
| --- | --- |
| 模型加载 | 6.5 – 7.1 s |
| 显存占用 | 加载后 **2057 MiB**，生成峰值 **2217 MiB** |
| 生成速度 | 约 **7.8 – 8.5× 实时**（即 1 秒音频约需 8 秒） |
| 输出格式 | 24 kHz 单声道 wav |

8 GB 显存很宽裕；瓶颈是速度而不是容量 —— 0.6B 在 CPU 上会很慢，GPU 是必需的。

---

## 7. 实测结果

测试条件：`Qwen3-TTS-12Hz-0.6B-CustomVoice`，bf16，`sdpa`，本地目录加载，离线（`HF_HUB_OFFLINE=1`）。

**第 1 次**（默认参数）

```
text       : 你好，我是本地部署的语音合成模型，现在正在用显卡生成这段语音。
speaker    : Vivian / Chinese
vram       : 5095 MiB free / 8188 MiB total
load ok    : 7.1s   vram after load: 2057 MiB allocated
generated  : 57.0s  peak VRAM 2217 MiB
wav        : outputs\hello_qwen3_tts.wav  (24000 Hz, 7.28s, 174720 samples)
rtf        : 7.83
RESULT     : OK
```

wav 校验：peak 0.7148，rms 0.0904，静音帧 18.7% → **REAL AUDIO**

**第 2 次**（换音色、缩短文本）

```
text       : 你好，我是本地部署的语音合成模型。
speaker    : Serena / Chinese
load ok    : 6.5s   vram after load: 2057 MiB allocated
generated  : 32.7s  peak VRAM 2145 MiB
wav        : outputs\hello_serena_short.wav  (24000 Hz, 3.84s, 92160 samples)
rtf        : 8.52
RESULT     : OK
```

wav 校验：peak 0.2041，rms 0.0354 → **REAL AUDIO**

两次均正常出声，`check_env.py` 自检 PASS。

---

## 8. 服务化验证记录

五套验证，共 **182 项断言全绿**：

> 下表的**具体项数会随开发漂移**，可靠的是"全绿"这个不变式。

| 套件 | 命令 | 结果 |
| --- | --- | --- |
| 服务层自测（假模型，秒级） | `tools/test_service.py` | **58 项通过 / 0 失败** |
| 流式+批量自测（假模型，秒级） | `tools/test_streaming.py` | **55 项通过 / 0 失败** |
| 播放器自测（假设备，静音，秒级） | `tools/test_playback.py` | **36 项通过 / 0 失败** |
| 流式播放自测（假流，静音，秒级） | `tools/test_playback_stream.py` | **40 项通过 / 0 失败** |
| 真实模型端到端（插件） | `tools/verify_e2e.py` | **35 项通过 / 0 失败** |
| CLI 交互 + 一次性 | `tools/verify_cli.py` | **16 项通过 / 0 失败** |
| 真实模型流式+批量 | `tools/verify_streaming_e2e.py` | **18 项通过 / 0 失败** |

假模型自测覆盖的行为（不需要显存就能复现）：not-ready 拒绝、describe 四类接口、
文件/字节两种输出、空文本与超长文本与非法音色拒绝、**串行性（同一时刻仅 1 个在跑）**、
提交顺序保持、队列满 `BusyError`、失败作业状态与错误类型、取消排队作业、
日志 sink 与 JSONL 落盘、`stop(drain=True)` 跑完队列。

流式/批量自测额外覆盖：增量切句（跨调用保留尾巴、逗号不切、短句拆条、超长硬切）、
攒批策略（批不超 max_batch、句数守恒）、回调与拉取两种产出、
`close()` flush 尾巴、错误回调、**流式与整句队列共存且不并发抢显存**。

真实模型实测（RTX 4060 Laptop，bf16 + sdpa，混合长度文本）：

| 项目 | 实测 |
| --- | --- |
| 模型加载 | 13.5 – 21.5 s（含显存预检） |
| 加载后显存 | ~2.07 GB |
| 单条生成 | 2.72 s 音频 → 22.5 s（RTF 最高见过 8.25） |
| **批量 8 条** | RTF **1.16 ~ 1.25** |
| **逐条对照（2 句）** | RTF **4.92 ~ 5.05** |
| **流式 12 句** | 批大小 `[8×8, 4×4]`，**只发 2 次模型调用**，首音延迟 **38.6 s** |
| ↳ 第 1 批 8 句 | 30.9 s 音频 / 38.6 s 生成 → RTF **1.25** |
| ↳ 第 2 批 4 句 | 19.0 s 音频 / 约 15 s 生成 → RTF **~0.79** |
| ↳ **连续播放** | **从 38.6 s 起不中断**，缓冲最小余量 **18.2 s** ✓ |
| 停止 | `stop(drain=True)` 后队列跑完，显存已释放 |
| 服务日志 | JSONL 逐行合法 JSON，UTF-8 中文正常 |

### 指标口径

RTF 是**吞吐**指标（生成耗时 ÷ 音频时长），**不是延迟指标**，也**不能把等上游 LLM
吐句子的空闲时间算进去**——那会得出虚高的数字。判断"能否连续播放"应看**缓冲区是否耗尽**，
而不是看 RTF 大小。

### 已知取舍

**要连续播放就得先攒够缓冲，首音延迟必然升高。** 本例等 8 句（约 38 s）才出声，
之后一路播完不中断。想更快出声就把 `max_batch` 调小，但 RTF 会变差、可能中途停顿等生成。
**没有"又低延迟又连续"的固定配置**，需按场景取舍。

---

## 9. 安装与运行注意事项

1. **gradio 与 transformers 4.57.3 不可满足**：`qwen-tts==0.1.1` 把 `gradio` 列为硬依赖，
   但 gradio 6.x 要求 `huggingface-hub>=1.16,<2.0`，而 `transformers==4.57.3` 要求
   `huggingface-hub<1.0`，两个约束无交集，pip 会反复回溯下载 gradio 各版本而不报错。
   **绕法**：`qwen-tts` 用 `--no-deps` 安装，其余依赖显式列出。受影响的只有
   `qwen-tts-demo`（上游的 Web UI 演示），本项目不需要它。

2. **`sox` 是导入期依赖**：`qwen_tts/__init__.py` 会连带导入 25hz 分词器模块，它 `import sox`，
   所以即使用 12hz 也要装。PyPI 的 `sox` 是纯 Python 包装器，不需要真的装 SoX 二进制；
   缺二进制时运行期只打印 `SoX could not be found!` 警告，12hz 路径（soundfile / torchaudio）
   不受影响。

3. **torch 少了 `setuptools` 会 import 失败**：torch 2.9.1 在 Python 3.12 上要求 `setuptools`，
   而 `--no-deps` 安装不会带上它，漏装会得到 `ModuleNotFoundError: typing_extensions`
   之类的连带报错。

4. **模型缓存位置**：`MODELSCOPE_HOME` / `MODELSCOPE_CACHE` 决定 SDK 配置与模型缓存目录；
   不设时会落到用户主目录下，建议指到仓库内。

5. **`from_pretrained` 没有 `speech_tokenizer_path` 参数**：`qwen-tts` 把 `**kwargs` 原样转发给
   `AutoModel.from_pretrained`，分词器由模型自己从 `<model_dir>/speech_tokenizer/` 加载，
   传本地目录路径即可。

6. **`--attn sdpa` 是当前最优**：flash-attn 未安装（Windows 上编译困难、收益有限），
   日志会打印一行警告，不影响正确性。

7. **`.bat` 必须是 CRLF 换行**：cmd.exe 会把 LF 换行的 `rem` 注释当成命令解析。
   `tts.bat` / `run_tts.bat` 已固定写成 CRLF，新增批处理请照做。另外 `%~dp0` 自带尾部反斜杠，
   写 `"%~dp0\.venv\..."` 会让 `\"` 变成转义引号，要用 `set "OUT_DIR=%~dp0."` 去掉它。

8. **Python 往管道写中文默认用 cp936**：中文会乱码，遇到编不出来的字符还会
   `UnicodeEncodeError`。跑带中文输出的脚本请设 `$env:PYTHONIOENCODING="utf-8"`。

---

## 10. Kokoro-82M 对照部署（2026-09-24）

为回答「Kokoro-82M 能否替代 Qwen3-TTS 做实时 TTS」做的一轮对照部署与实测。

### 10.1 做了什么

在同一个 `.venv` 里装了 `kokoro==0.9.4` + `misaki==0.9.4[en,zh]`，
从 **ModelScope** 拉 `hexgrad/Kokoro-82M` 权重，
落到 `models/Kokoro-82M/`。

```powershell
.venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple `
    -c constraints.txt kokoro "misaki[en,zh]"

.venv\Scripts\python.exe tools\download_kokoro.py       # 权重 355 MB / ~100s
.venv\Scripts\python.exe tools\fetch_spacy_en_model.py  # 英文 G2P 的 en_core_web_sm
.venv\Scripts\python.exe tools\kokoro_check.py          # 自检
```

**没有破坏现有环境**（三道证据）：`pip freeze` 前后 **新增 68 个、移除 0 个**；
`constraints.txt` 钉的 `torch/transformers/torchaudio` 版本未变；
真跑一次 Qwen 推理仍正常（`RTF 4.94`，落在 §6 记录的 4.9~5.7 区间内）。

### 10.2 三个数（与 Qwen 同一文本集，全部来自 `verify_streaming_e2e.SENTENCES`）

| 指标 | Kokoro-82M | Qwen3-TTS-0.6B |
| --- | --- | --- |
| 纯生成 RTF（12 句） | **0.060** | 1.35（攒 8 句）/ 1.86（限长度差） |
| 单条 RTF 区间 | 0.030 ~ 0.183 | 4.9 ~ 5.7 |
| 首音延迟（暖机，逐句即发） | **105 ms** | 35.4 ~ 38.6 s（攒 8 句）/ 7.1 s |
| 首音延迟（冷启动） | 3.32 s | — |
| 可连续播放最早时刻 | **0.23 s** | 38.6 s |
| 缓冲最小余量 | +1.27 s（谷底 +0.80 s） | +18.2 s |
| 加载耗时 / 显存 | **1.4 s / 318 MiB** | 6.5~7.1 s / 2057 MiB |

**经服务（`tools/verify_backend.py`，同一套断言、同一 12 句流式）**：

| | `qwen3` | `kokoro` |
| --- | --- | --- |
| 断言 | 40 / 0 | **40 / 0** |
| 首音延迟 | 8.148 s | **0.657 s** |
| 纯生成 RTF | 1.797 | **0.083** |
| 可连续播放起点 | 47.36 s | **0.66 s** |

Qwen 侧与文档历史基线吻合（文档 §7：7.1 s / 1.86 / +8.8 s），说明抽象**零回归**。

> Kokoro 的 +1.27 s 与 Qwen 的 +18.2 s 含义不同：Qwen 那 18.2 s 是"为了不中途断流
> 被迫提前攒出来的"，Kokoro 这 1.27 s 只是"第一句话本身的长度"。Kokoro 的缓冲最低点在最开始，
> 之后单调上涨（最后一块到达时已 +42.7 s）。比较时看曲线形状，不看峰值大小。

### 10.3 两个必须知道的缺陷（都有解）

1. **超过 510 音素静默截断**（中文实测 3.92 音素/字 → 约 **130 汉字**）。
   实证：逐句累加，从第 9 句（134 字）起音频时长**冻结在 19.40 s 一动不动**。
   而 `generation.max_text_chars` 默认 **2000** —— 直接接进去会静默丢掉 90% 的内容。
   且 `kokoro/__init__.py` 里有 `logger.disable("kokoro")`，**警告根本打不出来**。
2. **逐句接缝 +1.18 s/接缝**（Qwen 同口径 +0.21 s）。**裁掉首尾静音（保留 60 ms）即可解决**：
   接缝代价从 +1.18 s 降到 +0.10 s，与整段合成基本无差。

### 10.4 代价（比预期小）

| 维度 | Kokoro | Qwen 0.6B | 结论 |
| --- | --- | --- | --- |
| 音色 | **54 个**（中文 8） | 9 个 | **Kokoro 更多（6 倍）** |
| 声音克隆 | 不支持 | 不支持 | 平手 |
| 风格指令 `instruct` | 不支持 | 不支持 | 平手 |
| 语言 | 8 种开箱（缺韩/俄/德；日语需另装 `misaki[ja]`） | **11 种** | **Qwen 更多** |

### 10.5 下一步

**已完成（2026-09-24）：模型后端已可切换。** `config.model.backend` 选 `qwen3` 或 `kokoro`，
模型专属逻辑全部收在 `tts_service/backends/`；`plugin.py` / `streaming.py` 一行未改。
`config/service-kokoro.json` 是开箱的 Kokoro 配置。契约细节见
[`SERVICE.md`](SERVICE.md) §1.3 / §3.4 / §7.1，逐条断言见 `tools/verify_backend.py`。

**关于"Kokoro 是否支持流式"**：两个后端**都不支持子句级流式**（合成到一半就吐采样点）——
Qwen 自回归逐 token 出整句，Kokoro 非自回归卷积一次性出整句，所谓"流式"在两者都是**按句切块**。
所以不是"用真流式替换伪流式"，而是**按句切块这件事终于足够快**：单句 105 ms，
于是 `max_batch=1` 贪心即发成为最优策略，首音从 38.6 s 降到 **0.61 s**，"伪"的观感随之消失。

**听感仍是唯一的未决项**：先听 `outputs/kokoro/ab/` 下 16 个中文样本，
与 `outputs/hello_qwen3_tts.wav`、`outputs/hello_serena_short.wav` 对照。

> 当前配置用单音色 `zf_xiaoxiao`；想要混合音色可传 `音色A,音色B`（官方 `load_voice`
> 算术平均），服务层的用法与 `allowed_speakers` 注意事项见 [`SERVICE.md`](SERVICE.md) §7.2。
