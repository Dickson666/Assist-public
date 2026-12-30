# PTT 按键说话工具（ptt_sensevoice.py）使用与测试说明

> 按住 PTT 键说话 → 松手自动保存 WAV 并用 SenseVoice-Small 转文字。
> 模型与依赖复用 `voice/` 环境初验成果（见 [README.md](README.md)），无需重新下载。

## 1. 工作流程

```
按住 PTT 键(F9) ──> 麦克风开始采集(16kHz)
     │
   松开 ──> 停止采集 ──> 保存 data/recordings/rec_时间戳.wav (PCM16/16k/单声道)
                │
                └──> ASR 线程：fsmn-vad 离线分割（整段全局上下文，独立调参可观测）
                          ──> 切片(±100ms 保护垫) ──> 逐段 SenseVoice 识别
                          ──> 控制台打印 [识别结果]（多段时逐段列出边界与文本）
```

- 分割由**独立的 fsmn-vad 模型离线完成**（共用模块 `sensevoice_pipeline.py`），
  ASR 模型不再隐式依赖内部 VAD；分段 WAV（`rec_..._segNN.wav`）同目录留档，便于比对；
- 识别与保存在**后台线程**完成，处理期间可立刻开始下一段录音；
- 短于 0.3 秒的按键视为误触，忽略；按住时的系统按键自动重复会被忽略；
- VAD 模型每次进程内的首次调用有数秒级预热，之后为毫秒级。

## 2. 环境准备（每次新开终端都需要）

```powershell
$env:PYTHONPATH       = "<仓库根>\voice\site-packages"
$env:MODELSCOPE_CACHE = "<仓库根>\voice\models"
$env:MODELSCOPE_HOME  = "<仓库根>\voice\.modelscope"
$env:PYTHONIOENCODING = "utf-8"
```

（`<仓库根>` 按本机填写；变量含义见 [README.md](README.md)「安装依赖」。）

录音还需要 `sounddevice` 与 `pynput` 两个依赖，已包含在 `requirements.txt` 里。

## 3. 启动与参数

```powershell
<你的 Python>\python.exe ptt_sensevoice.py            # 默认 F9
<你的 Python>\python.exe ptt_sensevoice.py --key space
<你的 Python>\python.exe ptt_sensevoice.py --device 2
<你的 Python>\python.exe ptt_sensevoice.py --list-devices
```

（`<你的 Python>` 指本机 3.12 解释器所在目录，例如
`C:\Users\<你>\AppData\Local\Programs\Python\Python312`——**按本机填写**；下同。）

| 参数 | 说明 |
| --- | --- |
| `--key` | PTT 键别名：`f9`（默认）、`f2`、`f4`、`space`、`caps_lock`、`scroll_lock`、`right_ctrl`、`left_ctrl`、`right_alt`，或任意单个字符（如 `a`） |
| `--device` | 麦克风设备编号，不填用系统默认输入设备 |
| `--list-devices` | 列出音频设备后退出（`>` 标记的是默认输入设备） |

启动后看到 `模型就绪（约 5 秒）` 即可开始；`Ctrl+C` 退出。

## 4. 测试方法（人工步骤）

1. **预检查设备**：运行 `--list-devices`，确认默认输入设备（`>` 标记）是你要用的麦克风；
   不是就加 `--device <编号>`。
2. **启动**：运行 `ptt_sensevoice.py`，等控制台出现 `PTT 键 = f9：按住说话，松开自动转文字`。
3. **录音**：按住 **F9** 不放，对着麦克风说一句短话（如"今天天气怎么样"），
   松开 F9。控制台依次出现：
   `[录音中...]` → `[已提交] 正在保存并识别...` → `[识别结果] ...` → `[录音文件] ...`
   （若一句话里有明显停顿被切成多段，会额外逐行打印 `segNN [起-止 ms] 文本`）
4. **核对转写**：识别结果应与你说的话一致（含标点）。
5. **比对录音文件**：到 `data\recordings\` 找到刚生成的 `rec_YYYYMMDD_HHMMSS.wav`
   （以及多段时的分段文件 `rec_..._segNN.wav`），用任意播放器播放，与识别文本逐一核对；
   也可以用文件转文字工具对同一段 WAV 复跑：
   `python test_pipeline.py data\recordings\rec_xxx.wav`，结果应与 PTT 一致。
   通路测试（无需麦克风）可直接运行 `python test_pipeline.py`，它会用
   `data/jfk.flac` 与由它合成的双语句测试音频 `test_concat_jfk.wav` 验证
   "VAD 分割 -> 逐段识别"全链路；样例要先跑一次 `python download_audio.py` 取回。
6. **边界用例**（可选）：
   - 极短按一下（<0.3 秒）→ 应提示 `[忽略] 录音太短`；
   - 按住期间长按停顿再说话 → 应完整录下（VAD + 30 秒分段已就绪）；
   - 连续两段快速录音 → 第一段识别期间第二段可正常录制，结果按序打印；
   - 换键/换麦克风分别用 `--key` / `--device` 验证。

## 5. 故障排查

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| 按键毫无反应 | 控制台窗口以管理员运行，而本程序不是（Windows UIPI 钩子隔离） | 两边用相同权限；建议都用普通权限 |
| 按键无反应（另一情况） | 键盘监听线程被安全软件拦截 | 检查杀软的"键盘记录防护"类设置 |
| 有结果但全是空白/几乎无声 | 麦克风选错（如选到线路输入）或 Windows 麦克风隐私权限关闭 | `设置 → 隐私和安全性 → 麦克风` 允许桌面应用；`--device` 换麦 |
| `[提示] 设备不支持 16 kHz...` | 麦克风不支持 16k 共享模式 | 正常现象，程序自动用设备默认采样率并在保存前重采样 |
| 识别结果乱码标签如 `<|zh|>` | 未走富文本后处理（正常不会发生） | 确认用的是本脚本（内部已调用 `rich_transcription_postprocess`） |
| 溢出警告较多（回调 status） | 系统负载高导致音频线程取数不及时 | 关闭高负载程序；或把 config.toml 的 `[mic].block_ms` 调大到 100 |
| 模型加载慢 | 首次运行在下载模型（约 900 MB） | 等待一次，之后走本地缓存（约 5 秒） |

## 6. 实现说明（给后续维护者）

- **线程模型**（3 个线程）：PortAudio 音频回调线程（只做 50ms 块拷贝）、
  pynput 键盘监听线程（回调必须快，只置状态 + 入队）、ASR 工作线程（存 WAV + 推理 + 打印）。
  线程间用 `queue.Queue` 解耦；`Recorder` 内部用锁保护缓冲与标志位。
- **常开麦克风流**：避免每次按 键开/关流的 100~300ms 延迟；代价只是空转回调。
  不录音时回调不拷贝数据。
- **采样率**：优先 16 kHz（SenseVoice 原生）；设备不支持时用设备默认采样率采集，
  保存前用 librosa 重采样到 16 kHz——保证落盘 WAV 与送入模型的数据完全一致。
- **识别输入 = 落盘文件**：整段录音、各分段 WAV 均落盘，识别直接读文件，
  这样"听到的"“存的”“识别的”三者同源，测试比对才有意义。
- **离线 VAD 分割**（v3 新增）：分割逻辑收在共用模块 `sensevoice_pipeline.py`
  （`SenseVoicePipeline` 类），hello / PTT / test_pipeline 三个入口共用同一实现；
  VAD 参数（单段上限、保护垫、最短段过滤）集中在 `config.toml` 的 `[pipeline]` 段。
- **按键不拦截（suppress=False）**：PTT 键会原样送达当前焦点窗口（F9 无副作用）；
  若改用 `space` 等有副作用的键，请把焦点放在空白处测试。
- 麦克风在程序启动后即处于打开状态（仅本进程采集），退出（Ctrl+C）自动关闭。
