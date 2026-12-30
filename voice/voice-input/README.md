# voice-input —— 本地语音识别（FunASR + SenseVoice-Small）

用 FunASR + SenseVoice-Small 做纯本地语音识别：加载模型 → 短音频识别 → 输出带标点文本，
推理阶段不联网。依赖与模型权重需要自行准备，见「环境要求」与「安装依赖」。

## 环境要求

| 项目 | 值 |
| --- | --- |
| Python | 3.12 |
| 推理设备 | CPU，或可用的 CUDA GPU（脚本自动检测） |
| 核心依赖 | funasr + torch + torchaudio，完整清单见 `requirements.txt` |
| 模型 | SenseVoice-Small（ModelScope `iic/SenseVoiceSmall`）+ fsmn-vad |

## 安装依赖

依赖可以直接装进一个目录、再用 `PYTHONPATH` 引入（也可以装进任意 venv）：

```powershell
<你的 Python>\python.exe -m pip install --target site-packages -r requirements.txt
$env:PYTHONPATH = "<仓库根>\voice\site-packages"
$env:MODELSCOPE_CACHE = "<仓库根>\voice\models"
$env:MODELSCOPE_HOME = "<仓库根>\voice\.modelscope"
```

`<仓库根>` 按本机填写。`MODELSCOPE_CACHE` 是模型缓存目录，`MODELSCOPE_HOME` 是 SDK 配置
目录；都不设时会落到用户主目录下。离线重装：

```powershell
python -m pip install --no-index --only-binary=:all: -f wheels --target site-packages -r requirements.txt
```

可调参数集中在 `config.toml`（模型 ID、设备、VAD 分段参数、唤醒词、录音目录等），由
`voice_config.py` 加载并给默认值兜底。

## 测试音频

- 先取回样例：在本目录运行 `python download_audio.py`，得到 `data/jfk.flac`
  （约 11 秒、1.1 MB，FLAC 格式）。
- 来源：OpenAI Whisper 项目的 ASR 测试样例
  （<https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac>），内容为 1961 年
  肯尼迪就职演说片段（英文，美国政府作品/公有领域）。Whisper 项目采用 MIT License
  （Copyright (c) 2022 OpenAI）。
- 双语句用例 `data/test_concat_jfk.wav` 不用手动准备：它由
  `download_audio.ensure_concat_fixture()` 在运行时合成（`jfk + 1.2 秒静音 + jfk`，用来验证
  VAD 是否真能把两句话切开），`test_pipeline.py` / `test_service.py` 会自动调用。
- 没取到样例时，通路测试会跳过并打印原因，不会当作通过。

## 模型位置与大小

| 模型 | 用途 | 位置 | 大小 |
| --- | --- | --- | --- |
| SenseVoiceSmall | 语音识别主模型（中 / 英 / 日 / 韩 / 粤 + 情感 + 事件） | `voice\models\models\iic--SenseVoiceSmall` | 约 893 MB |
| fsmn-vad | 语音活动检测（把长音频切成句） | `voice\models\models\iic--speech_fsmn_vad_zh-cn-16k-common-pytorch` | 约 4 MB |

缓存布局是 modelscope-hub 的 HF 风格：`models\<org>--<name>\snapshots\<revision>\`。
首次运行 `hello_sensevoice.py` 时自动下载，之后完全离线可用。

## 运行

```powershell
# 每次新开终端都要设置一遍环境变量（见「安装依赖」）
$env:PYTHONPATH = "<仓库根>\voice\site-packages"
$env:MODELSCOPE_CACHE = "<仓库根>\voice\models"
$env:MODELSCOPE_HOME = "<仓库根>\voice\.modelscope"

<你的 Python>\python.exe hello_sensevoice.py            # 默认识别 data/jfk.flac
<你的 Python>\python.exe hello_sensevoice.py path\to\a.wav   # 也可以指定任意音频
<你的 Python>\python.exe ptt_sensevoice.py              # 按住 F9 说话（见 PTT.md）
<你的 Python>\python.exe kws_sensevoice.py              # 关键词唤醒「小云小云」（见 KWS.md）
<你的 Python>\python.exe test_pipeline.py               # 管线通路测试（离线，不用麦克风）
```

## 已知无害告警

- `Loading remote code failed: model`：SenseVoice-Small 仓库未自带 `model.py`，funasr 1.4.16
  已内置该模型实现，会走内置代码，可忽略。
- `ffmpeg is not installed`：torchaudio 的提示；FLAC / WAV 用 soundfile 原生可解码，
  不需要 ffmpeg。要支持 mp3 输入再安装即可。

## 其它入口与文档

- 管线：`sensevoice_pipeline.py`（fsmn-vad 离线分割 → 切片 → 逐段识别 → 拼接），
  `hello_sensevoice.py` / `ptt_sensevoice.py` / `test_pipeline.py` 共用。
- 插件包：`asr_service/`（`ASREngine` / `PushToTalkSession` / `WakeWordSession`，
  回调式 API），其它服务 `import asr_service` 即可嵌入，见 [INTEGRATION.md](INTEGRATION.md)。
- 按键说话见 [PTT.md](PTT.md)，关键词唤醒见 [KWS.md](KWS.md)，
  目录索引见 [INDEX.md](INDEX.md)。

引擎常驻内存约 2~3 GB，启动前确认可用内存 ≥ 4 GB。
