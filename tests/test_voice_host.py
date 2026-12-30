"""voice_host 的协议与循环单测。

全部用纯逻辑与假实现：不启动任何子进程、不加载模型、不发声。
真机烟测（麦克风/GPU/真模型）由 RUN_VOICE_TESTS 门控，另行提供。
"""

import tempfile
import unittest
import wave
from pathlib import Path

from config import VoiceConfig, load_config
from voice_host import (
    TtsLineProtocol,
    VOICE_CONFIRM_PROMPT,
    VOICE_REPROMPT,
    VoiceTtsError,
    VoiceTurnOutcome,
    VoiceHost,
    clean_for_speech,
    parse_asr_line,
    run_voice_loop,
    split_for_tts,
    wav_play_seconds,
)


def _make_wav(path: Path, *, frames: int = 1600, rate: int = 8000) -> None:
    """写一个极小的合法 wav（0.2s 静音），供时长解析用。"""
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(b"\x00\x00" * frames)


class TestParseAsrLine(unittest.TestCase):
    """ASR 行前缀解析（契约：voice/voice-input/INTEGRATION.md §2.4）。"""

    def test_result_line(self):
        event = parse_asr_line("[识别结果] 今天天气怎么样\n")
        self.assertEqual(event.kind, "result")
        self.assertEqual(event.text, "今天天气怎么样")

    def test_result_strips_surrounding_space(self):
        event = parse_asr_line("[识别结果]   你好   \n")
        self.assertEqual(event.text, "你好")

    def test_status_lines(self):
        for raw in (
            "[录音中...]",
            "[已提交]",
            "[忽略] 时长过短",
            "[唤醒] 小云小云 (0.90)",
            "[录音文件] rec_1.wav (2.3s)",
            "[错误] 麦克风打开失败",
            "[提示] 自适应噪声门限",
        ):
            event = parse_asr_line(raw + "\n")
            self.assertIsNotNone(event, raw)
            self.assertEqual(event.kind, "status", raw)
            self.assertEqual(event.text, raw)

    def test_unknown_and_empty_lines_ignored(self):
        self.assertIsNone(parse_asr_line("\n"))
        self.assertIsNone(parse_asr_line(""))
        # 分段明细行没有已知前缀：忽略（最终文本以 [识别结果] 为准）。
        self.assertIsNone(parse_asr_line("  seg01 [0-2400 ms] hello\n"))
        self.assertIsNone(parse_asr_line("Loading model...\n"))


class TestCleanForSpeech(unittest.TestCase):
    """TTS 前的 Markdown 净化：只去标记，正文与换行不动。"""

    def test_plain_text_untouched(self):
        text = "北京今天晴，气温 12 到 20 度。"
        self.assertEqual(clean_for_speech(text), text)

    def test_identifiers_with_underscores_survive(self):
        # 下划线标识符不能被当成斜体吞掉（这是净化最容易误伤的地方）。
        text = "跑 tests.test_voice_host 和 voice_host.py 就行"
        self.assertEqual(clean_for_speech(text), text)

    def test_math_asterisks_survive(self):
        self.assertEqual(clean_for_speech("2*3*4 等于 24"), "2*3*4 等于 24")

    def test_code_fence_dropped_with_surrounding_text_kept(self):
        cleaned = clean_for_speech("给你一段：\n```python\nprint(1)\n```\n就这些。")
        self.assertNotIn("```", cleaned)
        self.assertNotIn("print(1)", cleaned)
        self.assertIn("给你一段：", cleaned)
        self.assertIn("就这些。", cleaned)

    def test_unterminated_fence_dropped(self):
        # 回复被截断时会留下未闭合围栏，同样要整块丢掉。
        cleaned = clean_for_speech("开头\n```python\nprint(1)")
        self.assertNotIn("print(1)", cleaned)
        self.assertIn("开头", cleaned)

    def test_inline_code_keeps_content(self):
        self.assertEqual(clean_for_speech("用 `python_run` 跑"), "用 python_run 跑")

    def test_bold_and_italic_markers_removed(self):
        self.assertEqual(
            clean_for_speech("**重点** 与 *斜体* 与 __粗体__。"),
            "重点 与 斜体 与 粗体。",
        )

    def test_single_underscore_italic_at_word_boundary(self):
        # 词边界形式照常处理；中文里紧贴汉字的下划线斜体不处理（宁可留着也不误伤标识符）。
        self.assertEqual(clean_for_speech("an _italic_ word"), "an italic word")

    def test_strikethrough_markers_removed(self):
        self.assertEqual(clean_for_speech("~~删掉这句~~保留这句"), "删掉这句保留这句")

    def test_tilde_range_survives(self):
        # 温度区间用的是单个波浪号，不能被当成删除线。
        self.assertEqual(clean_for_speech("气温 12~20 度"), "气温 12~20 度")

    def test_heading_quote_and_bullet_markers_removed(self):
        cleaned = clean_for_speech("# 标题\n> 引用\n- 一项\n* 二项\n+ 三项")
        self.assertNotIn("#", cleaned)
        self.assertNotIn(">", cleaned)
        self.assertIn("标题", cleaned)
        self.assertIn("引用", cleaned)
        self.assertEqual(
            [line.strip() for line in cleaned.splitlines()],
            ["标题", "引用", "一项", "二项", "三项"],
        )

    def test_ordered_list_number_kept(self):
        # 有序号的读起来自然，保留（只去掉无序列表标记）。
        self.assertEqual(clean_for_speech("1. 第一步\n2. 第二步"), "1. 第一步\n2. 第二步")

    def test_horizontal_rule_dropped(self):
        # 分隔线整行丢弃（不留空行）。
        self.assertEqual(clean_for_speech("上文\n---\n下文"), "上文\n下文")

    def test_link_keeps_text_and_bare_url_dropped(self):
        self.assertEqual(
            clean_for_speech("见[这里](https://a.com/b)或 https://c.com/d"),
            "见这里或",
        )

    def test_image_keeps_alt_text(self):
        self.assertEqual(clean_for_speech("![示意图](https://a.com/i.png)如上"), "示意图如上")

    def test_table_pipes_become_spaces(self):
        cleaned = clean_for_speech("| 项目 | 值 |\n| --- | --- |\n| 温度 | 20 |")
        self.assertNotIn("|", cleaned)
        self.assertIn("项目", cleaned)
        self.assertIn("温度", cleaned)

    def test_cleaning_is_idempotent(self):
        text = "**重点**。\n- 一项\n见[这里](https://a.com)。"
        once = clean_for_speech(text)
        self.assertEqual(clean_for_speech(once), once)

    def test_empty_and_none_return_empty(self):
        self.assertEqual(clean_for_speech(""), "")
        self.assertEqual(clean_for_speech(None), "")


class TestSplitForTts(unittest.TestCase):
    def test_collapses_whitespace_and_packs_into_one_chunk(self):
        # 折叠换行为空格后打包成一条；句间空格保留（英文场景不能丢）。
        chunks = split_for_tts("第一句。\n第二句！\r\n第三句？")
        self.assertEqual(chunks, ["第一句。 第二句！ 第三句？"])

    def test_english_sentence_spacing_preserved(self):
        chunks = split_for_tts("Hello.\nWorld again.")
        self.assertEqual(chunks, ["Hello. World again."])

    def test_packs_short_sentences_into_one_chunk(self):
        chunks = split_for_tts("好的。谢谢。")
        self.assertEqual(chunks, ["好的。谢谢。"])

    def test_packing_respects_max_chars_boundary(self):
        # 三段各 400 字：400+400=800 恰好满一条，第三段另起一条。
        text = ("a" * 399 + "。") * 3
        chunks = split_for_tts(text, max_chars=800)
        self.assertEqual([len(c) for c in chunks], [800, 400])

    def test_hard_cut_without_punctuation(self):
        chunks = split_for_tts("字" * 2000, max_chars=300)
        self.assertEqual([len(c) for c in chunks], [300, 300, 300, 300, 300, 300, 200])

    def test_empty_returns_empty(self):
        self.assertEqual(split_for_tts(""), [])
        self.assertEqual(split_for_tts("  \n  "), [])

    def test_no_trailing_punctuation_tail_kept(self):
        chunks = split_for_tts("你好。还没说完")
        self.assertEqual(chunks, ["你好。还没说完"])


class TestWavPlaySeconds(unittest.TestCase):
    def test_reads_exact_duration_from_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.wav"
            _make_wav(path, frames=1600, rate=8000)  # 0.2s
            seconds = wav_play_seconds(str(path))
            self.assertIsNotNone(seconds)
            self.assertAlmostEqual(seconds, 0.2, places=2)

    def test_missing_or_invalid_returns_none(self):
        self.assertIsNone(wav_play_seconds(None))
        self.assertIsNone(wav_play_seconds(""))
        self.assertIsNone(wav_play_seconds("Z:/definitely/not/here.wav"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fake.wav"
            path.write_text("not a wav", encoding="utf-8")
            self.assertIsNone(wav_play_seconds(str(path)))


class TestTtsLineProtocol(unittest.TestCase):
    """TTS 交互行协议纯逻辑（握手 / 回执 / 错误行 / EOF / 超时）。"""

    def setUp(self):
        self.protocol = TtsLineProtocol()
        self.written: list[str] = []

    def _request(self, text: str, *, timeout: float = 1.0) -> str:
        return self.protocol.request(
            text,
            timeout=timeout,
            write=self.written.append,
        )

    def test_ready_marker(self):
        self.assertFalse(self.protocol.ready.is_set())
        self.protocol.feed("Qwen3-TTS 服务已就绪（cuda:0，加载 21.5s）")
        self.assertTrue(self.protocol.wait_ready(0))

    def test_receipt_extraction_tolerates_prompt_prefix(self):
        self.protocol.feed("tts> → E:\\out\\job-1.wav")
        path = self._request("你好")
        self.assertEqual(self.written, ["你好"])
        self.assertEqual(path, "E:\\out\\job-1.wav")

    def test_ignores_noise_lines_before_receipt(self):
        self.protocol.feed("自动播放已开启（音量 1.0，:mute 关闭）")
        self.protocol.feed("→ E:\\out\\job-2.wav")
        self.assertEqual(self._request("你好"), "E:\\out\\job-2.wav")

    def test_error_line_raises_and_keeps_session_usable(self):
        self.protocol.feed("[生成失败] 文本过长")
        with self.assertRaises(VoiceTtsError) as ctx:
            self._request("太长")
        self.assertIn("生成失败", str(ctx.exception))
        # 失败后协议仍可用：下一个回执正常返回。
        self.protocol.feed("→ E:\\out\\job-3.wav")
        self.assertEqual(self._request("再来"), "E:\\out\\job-3.wav")

    def test_eof_raises(self):
        self.protocol.feed(None)
        with self.assertRaises(VoiceTtsError):
            self._request("你好")

    def test_timeout_raises(self):
        with self.assertRaises(VoiceTtsError):
            self._request("你好", timeout=0.05)

    def test_empty_text_rejected_without_write(self):
        with self.assertRaises(VoiceTtsError):
            self._request("  \n ")
        self.assertEqual(self.written, [])

    # ---- 流式播报路径（:stream，播报主路径）----

    def test_stream_completion_returns_stats_line(self):
        stats = "[stream] 3 块 / 12.4s 音频，已播完（设备: X，欠载 0 次）"
        self.protocol.feed(stats)
        result = self.protocol.stream("你好", timeout=1.0, write=self.written.append)
        self.assertEqual(self.written, [":stream 你好"])
        self.assertEqual(result, stats)

    def test_stream_ignores_receipt_and_noise_lines(self):
        # 回执行（合成落盘路径的信号）不能终结流式等待；统计行才是完成信号。
        self.protocol.feed("→ E:\\out\\job-9.wav")
        self.protocol.feed("自动播放已开启（音量 1.0，:mute 关闭）")
        stats = "[stream] 1 块 / 0.8s 音频，已播完（设备: X，欠载 0 次）"
        self.protocol.feed(stats)
        result = self.protocol.stream("再来一句", timeout=1.0, write=self.written.append)
        self.assertIn("已播完", result)

    def test_stream_error_line_raises(self):
        self.protocol.feed("[流式失败] PlaybackError: 设备不可用")
        with self.assertRaises(VoiceTtsError) as ctx:
            self.protocol.stream("你好", timeout=1.0, write=self.written.append)
        self.assertIn("流式失败", str(ctx.exception))

    def test_stream_timeout_raises_when_no_done_line(self):
        # 只来回执行（无 [stream] 统计行）不能终结流式等待 → 超时。
        self.protocol.feed("→ E:\\out\\never.wav")
        with self.assertRaises(VoiceTtsError):
            self.protocol.stream("你好", timeout=0.05, write=self.written.append)

    def test_stream_empty_text_rejected_without_write(self):
        with self.assertRaises(VoiceTtsError):
            self.protocol.stream("  \n ", timeout=1.0, write=self.written.append)
        self.assertEqual(self.written, [])


class _FakeAsr:
    """假 ASR：预置事件序列，events() 逐个产出（与真实接口同形）。"""

    def __init__(self, events):
        self._events = list(events)
        self.stopped = False

    def events(self):
        yield from self._events

    def stop(self):
        self.stopped = True


class _FakeTts:
    """假 TTS：记录 speak_stream 调用；可注入一次性失败。"""

    def __init__(self):
        self.spoken: list[str] = []
        self.fail_next: str | None = None

    def speak_stream(self, text: str) -> str:
        if self.fail_next:
            error, self.fail_next = self.fail_next, None
            raise VoiceTtsError(error)
        self.spoken.append(text)
        return "[stream] 1 块 / 1.0s 音频，已播完"


class _Handler:
    """假 turn_handler：按预置脚本回复，并记录收到的文本。"""

    def __init__(self, script):
        self.script = list(script)
        self.received: list[str] = []

    def __call__(self, text: str):
        self.received.append(text)
        action = self.script.pop(0) if self.script else None
        if isinstance(action, Exception):
            raise action
        return action


class TestRunVoiceLoop(unittest.TestCase):
    def setUp(self):
        self.prints: list[str] = []

    def _printer(self, text: str) -> None:
        self.prints.append(text)

    def test_status_echoed_and_response_spoken(self):
        handler = _Handler([VoiceTurnOutcome(response="你好呀。\n今天有雨。")])
        asr = _FakeAsr([
            parse_asr_line("[录音中...]"),
            parse_asr_line("[识别结果] 你好"),
        ])
        tts = _FakeTts()
        run_voice_loop(
            asr=asr, tts=tts, turn_handler=handler, printer=self._printer
        )
        self.assertEqual(handler.received, ["你好"])
        # 换行折叠成单行；整段一次合成（打包进同一条）。
        self.assertEqual(tts.spoken, ["你好呀。 今天有雨。"])
        self.assertTrue(any("[录音中...]" in line for line in self.prints))

    def test_markdown_markers_cleaned_before_tts(self):
        # 回复里的 Markdown 标记不能进 TTS（控制台仍按原样显示，这里只看送合成的内容）。
        handler = _Handler([VoiceTurnOutcome(response="**第一点**。\n- 第二点。")])
        asr = _FakeAsr([parse_asr_line("[识别结果] 讲讲")])
        tts = _FakeTts()
        run_voice_loop(asr=asr, tts=tts, turn_handler=handler, printer=self._printer)
        self.assertEqual(tts.spoken, ["第一点。 第二点。"])

    def test_code_only_reply_is_not_spoken(self):
        # 整段都是代码块时净化后为空：静默跳过（正文在控制台可见），不报错。
        handler = _Handler([VoiceTurnOutcome(response="```python\nprint(1)\n```")])
        asr = _FakeAsr([parse_asr_line("[识别结果] 看看代码")])
        tts = _FakeTts()
        run_voice_loop(asr=asr, tts=tts, turn_handler=handler, printer=self._printer)
        self.assertEqual(tts.spoken, [])

    def test_command_outcome_none_is_silent(self):
        handler = _Handler([None])
        asr = _FakeAsr([parse_asr_line("[识别结果] /mode")])
        tts = _FakeTts()
        run_voice_loop(asr=asr, tts=tts, turn_handler=handler, printer=self._printer)
        self.assertEqual(handler.received, ["/mode"])
        self.assertEqual(tts.spoken, [])

    def test_pending_confirmation_confirm_path(self):
        handler = _Handler([
            VoiceTurnOutcome(response="", pending_action_id="a1"),
            VoiceTurnOutcome(response="已执行。"),
        ])
        asr = _FakeAsr([
            parse_asr_line("[识别结果] 帮我记一下"),
            parse_asr_line("[识别结果] 确认"),
        ])
        tts = _FakeTts()
        run_voice_loop(asr=asr, tts=tts, turn_handler=handler, printer=self._printer)
        self.assertEqual(handler.received[1], "/confirm a1")
        self.assertEqual(tts.spoken, [VOICE_CONFIRM_PROMPT, "已执行。"])

    def test_pending_confirmation_reject_path(self):
        handler = _Handler([
            VoiceTurnOutcome(response="", pending_action_id="a2"),
            None,  # /reject 无回复
        ])
        asr = _FakeAsr([
            parse_asr_line("[识别结果] 提醒我"),
            parse_asr_line("[识别结果] 取消吧"),
        ])
        tts = _FakeTts()
        run_voice_loop(asr=asr, tts=tts, turn_handler=handler, printer=self._printer)
        self.assertEqual(handler.received[1], "/reject a2")
        self.assertEqual(tts.spoken, [VOICE_CONFIRM_PROMPT])

    def test_pending_unclear_reprompts_and_keeps_pending(self):
        handler = _Handler([
            VoiceTurnOutcome(response="", pending_action_id="a3"),
            VoiceTurnOutcome(response="好了。"),
        ])
        asr = _FakeAsr([
            parse_asr_line("[识别结果] 提醒我"),
            parse_asr_line("[识别结果] 今天天气不错"),  # 未命中确认/取消
            parse_asr_line("[识别结果] 可以"),
        ])
        tts = _FakeTts()
        run_voice_loop(asr=asr, tts=tts, turn_handler=handler, printer=self._printer)
        # 未命中的那轮不进 handler（停在确认子状态），"可以" 映射为 /confirm。
        self.assertEqual(handler.received, ["提醒我", "/confirm a3"])
        self.assertEqual(tts.spoken, [VOICE_CONFIRM_PROMPT, VOICE_REPROMPT, "好了。"])

    def test_speak_failure_degrades_and_loop_continues(self):
        handler = _Handler([
            VoiceTurnOutcome(response="第一句。"),
            VoiceTurnOutcome(response="第二句。"),
        ])
        asr = _FakeAsr([
            parse_asr_line("[识别结果] 一"),
            parse_asr_line("[识别结果] 二"),
        ])
        tts = _FakeTts()
        tts.fail_next = "boom"
        run_voice_loop(asr=asr, tts=tts, turn_handler=handler, printer=self._printer)
        self.assertTrue(any("播报失败" in line for line in self.prints))
        self.assertEqual(tts.spoken, ["第二句。"])

    def test_eof_error_propagates(self):
        handler = _Handler([EOFError()])
        asr = _FakeAsr([parse_asr_line("[识别结果] /quit")])
        with self.assertRaises(EOFError):
            run_voice_loop(
                asr=asr, tts=_FakeTts(), turn_handler=handler, printer=self._printer
            )

    def test_long_response_split_into_chunks(self):
        handler = _Handler([VoiceTurnOutcome(response="啊" * 2000)])
        asr = _FakeAsr([parse_asr_line("[识别结果] 讲个长的")])
        tts = _FakeTts()
        run_voice_loop(asr=asr, tts=tts, turn_handler=handler, printer=self._printer)
        self.assertEqual([len(c) for c in tts.spoken], [300, 300, 300, 300, 300, 300, 200])


class TestAsrProcessModeValidation(unittest.TestCase):
    """AsrProcess 的模式门禁：ptt / kws 都放行，未知模式启动前即失败。"""

    def test_unknown_mode_rejected_before_filesystem(self):
        from voice_host import AsrProcess, VoiceHostError

        asr = AsrProcess(launcher="Z:/nope/voice.bat", mode="weird", ptt_key="f9")
        with self.assertRaises(VoiceHostError) as ctx:
            asr.start()
        self.assertIn("不支持的 ASR 模式", str(ctx.exception))

    def test_kws_mode_passes_mode_gate(self):
        # kws 不再被模式门禁挡下：失败只可能来自启动器不存在（本机无关路径）。
        from voice_host import AsrProcess, VoiceHostError

        asr = AsrProcess(launcher="Z:/nope/voice.bat", mode="kws", ptt_key="f9")
        with self.assertRaises(VoiceHostError) as ctx:
            asr.start()
        self.assertIn("启动器不存在", str(ctx.exception))

    def test_direct_mode_missing_python_fails_not_launcher(self):
        # 直启形态：解释器缺失才报错；启动器（voice.bat）只是目录锚点，可不存在
        # ——voice.bat 已随 site-packages 退役删除（2026-09）。
        from voice_host import AsrProcess, VoiceHostError

        asr = AsrProcess(
            launcher="Z:/nope/voice.bat",
            mode="kws",
            ptt_key="f9",
            python="Z:/nope/venv/python.exe",
        )
        with self.assertRaises(VoiceHostError) as ctx:
            asr.start()
        self.assertIn("ASR 解释器不存在", str(ctx.exception))

    def test_direct_mode_missing_workdir_fails(self):
        from voice_host import AsrProcess, VoiceHostError

        asr = AsrProcess(
            launcher="Z:/nope/voice-input/voice.bat",
            mode="ptt",
            ptt_key="f9",
            python=__import__("sys").executable,  # 真实存在的解释器
        )
        with self.assertRaises(VoiceHostError) as ctx:
            asr.start()
        self.assertIn("ASR 工作目录不存在", str(ctx.exception))


class TestReadWakeWord(unittest.TestCase):
    """唤醒词读取：单一真源是 voice-input 的 config.toml，读不到回退默认。"""

    def test_reads_keyword_from_config_toml(self):
        from voice_host import read_wake_word

        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp) / "voice.bat"
            launcher.write_bytes(b"")  # 仅用于定位 config.toml 所在目录
            (Path(tmp) / "config.toml").write_text(
                '[kws]\nkeyword = "你好小云"\n', encoding="utf-8"
            )
            self.assertEqual(read_wake_word(str(launcher)), "你好小云")

    def test_missing_file_or_key_falls_back_to_default(self):
        from voice_host import read_wake_word

        self.assertEqual(read_wake_word("Z:/nope/voice.bat"), "小云小云")
        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp) / "voice.bat"
            launcher.write_bytes(b"")
            (Path(tmp) / "config.toml").write_text(
                '[kws]\nend_silence_ms = 1200\n', encoding="utf-8"
            )
            self.assertEqual(read_wake_word(str(launcher)), "小云小云")

    def test_empty_keyword_falls_back_to_default(self):
        from voice_host import read_wake_word

        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp) / "voice.bat"
            launcher.write_bytes(b"")
            (Path(tmp) / "config.toml").write_text(
                '[kws]\nkeyword = ""\n', encoding="utf-8"
            )
            self.assertEqual(read_wake_word(str(launcher)), "小云小云")


class TestVoiceBanner(unittest.TestCase):
    def test_ptt_banner_mentions_key(self):
        from voice_host import voice_banner

        banner = voice_banner("ptt", ptt_key="f9")
        self.assertIn("F9", banner)
        self.assertIn("按住", banner)

    def test_kws_banner_mentions_wake_word(self):
        from voice_host import voice_banner

        banner = voice_banner("kws", ptt_key="f9", wake_word="小云小云")
        self.assertIn("小云小云", banner)
        self.assertIn("唤醒", banner)


class TestAsrCommand(unittest.TestCase):
    """asr_command 的两种形态：voice.bat 包装 / venv 直启。"""

    def test_bat_ptt_mode_wraps_cmd_and_appends_key(self):
        from voice_host import asr_command

        argv, workdir, env_extra = asr_command(
            launcher=r"E:\x\voice-input\voice.bat", mode="ptt", ptt_key="f9"
        )
        self.assertEqual(
            argv, ["cmd", "/c", r"E:\x\voice-input\voice.bat", "ptt", "--key", "f9"]
        )
        self.assertEqual(workdir, r"E:\x\voice-input")
        self.assertIn("PYTHONIOENCODING", env_extra)
        self.assertNotIn("MODELSCOPE_CACHE", env_extra)  # 环境自包含，不额外注入

    def test_bat_kws_mode_has_no_key(self):
        from voice_host import asr_command

        argv, _, _ = asr_command(
            launcher=r"E:\x\voice-input\voice.bat", mode="kws", ptt_key="f9"
        )
        self.assertNotIn("--key", argv)

    def test_direct_mode_uses_script_mapping_and_modelscope_env(self):
        from voice_host import asr_command

        argv, workdir, env_extra = asr_command(
            launcher=r"E:\x\voice-input\voice.bat",
            mode="kws",
            ptt_key="f9",
            python=r"E:\x\voice-output\.venv\Scripts\python.exe",
        )
        self.assertEqual(
            argv,
            [
                r"E:\x\voice-output\.venv\Scripts\python.exe",
                "kws_sensevoice.py",
            ],
        )
        self.assertNotIn("--key", argv)  # --key 是 PTT 专属
        self.assertEqual(workdir, r"E:\x\voice-input")
        self.assertEqual(env_extra["MODELSCOPE_CACHE"], r"E:\x\voice-input\models")
        self.assertEqual(
            env_extra["MODELSCOPE_HOME"], r"E:\x\voice-input\.modelscope"
        )

    def test_direct_ptt_mode_appends_key(self):
        from voice_host import asr_command

        argv, _, _ = asr_command(
            launcher=r"E:\x\voice-input\voice.bat",
            mode="ptt",
            ptt_key="f9",
            python=r"E:\x\venv\python.exe",
        )
        self.assertEqual(
            argv, [r"E:\x\venv\python.exe", "ptt_sensevoice.py", "--key", "f9"]
        )

    def test_direct_unknown_mode_rejected(self):
        from voice_host import VoiceHostError, asr_command

        with self.assertRaises(VoiceHostError):
            asr_command(
                launcher=r"E:\x\voice.bat",
                mode="weird",
                ptt_key="f9",
                python=r"E:\x\python.exe",
            )


class TestVoiceHostCommand(unittest.TestCase):
    """VoiceHost 的命令面（不触碰子进程的分支）。"""

    def test_disabled_prints_hint(self):
        prints: list[str] = []
        host = VoiceHost(
            config=VoiceConfig(enabled=False),
            turn_handler=lambda text: None,
            log_dir="logs",
            printer=prints.append,
        )
        host.handle_command("/voice")
        self.assertTrue(any("未启用" in line for line in prints))
        self.assertTrue(all("按住" not in line for line in prints))

    def test_off_prints_usage_hint(self):
        prints: list[str] = []
        host = VoiceHost(
            config=VoiceConfig(enabled=True),
            turn_handler=lambda text: None,
            log_dir="logs",
            printer=prints.append,
        )
        host.handle_command("/voice off")
        self.assertTrue(any("Ctrl+C" in line for line in prints))

    def test_unknown_subcommand_prints_usage(self):
        prints: list[str] = []
        host = VoiceHost(
            config=VoiceConfig(enabled=True),
            turn_handler=lambda text: None,
            log_dir="logs",
            printer=prints.append,
        )
        host.handle_command("/voice wat")
        self.assertTrue(any("用法：/voice" in line for line in prints))

    def test_config_prints_effective_values(self):
        # 三份配置汇成一份只读视图：config.json 的 voice 段 + voice-input 的
        # config.toml + TTS 的 service json，分组展示当前生效值。
        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp) / "voice.bat"
            launcher.write_bytes(b"")  # 仅用于定位 config.toml 所在目录
            (Path(tmp) / "config.toml").write_text(
                '[kws]\nkeyword = "你好小云"\n'
                '[engine]\ndevice = "cuda:0"\n'
                '[pipeline]\nlanguage = "zh"\n',
                encoding="utf-8",
            )
            tts_config = Path(tmp) / "service-kokoro.json"
            tts_config.write_text(
                _json({
                    "model": {"backend": "kokoro"},
                    "generation": {"speaker": "zf_test", "language": "Chinese"},
                    "audio": {"sample_rate": 22050},
                }),
                encoding="utf-8",
            )
            prints: list[str] = []
            host = VoiceHost(
                config=VoiceConfig(
                    enabled=True,
                    asr_launcher=str(launcher),
                    tts_config=str(tts_config),
                ),
                turn_handler=lambda text: None,
                log_dir="logs",
                printer=prints.append,
            )
            host.handle_command("/voice config")
        joined = "\n".join(prints)
        self.assertIn("enabled = True", joined)
        self.assertIn("asr_mode = ptt", joined)
        self.assertIn("asr_ptt_key = f9", joined)
        self.assertIn("你好小云", joined)  # 唤醒词（来自 config.toml）
        self.assertIn("language = zh", joined)
        self.assertIn("device = cuda:0", joined)
        self.assertIn("backend = kokoro", joined)
        self.assertIn("speaker = zf_test", joined)
        self.assertIn("sample_rate = 22050", joined)
        self.assertIn("tts_startup_timeout_s = 180", joined)
        self.assertIn("tts_synth_timeout_s = 180", joined)

    def test_config_missing_files_degrades_without_error(self):
        # 任一配置文件缺失都不抛错：ASR 侧照实展示内置默认（voice-input 真的会
        # 回退 _DEFAULTS），TTS 侧不编造值、提示降级；config 视图刻意不做
        # enabled 门禁（enabled=False 也能看配置，便于诊断"为什么没生效"）。
        with tempfile.TemporaryDirectory() as tmp:
            prints: list[str] = []
            host = VoiceHost(
                config=VoiceConfig(
                    enabled=False,
                    asr_launcher="Z:/nope/voice.bat",
                    tts_config=str(Path(tmp) / "missing.json"),
                ),
                turn_handler=lambda text: None,
                log_dir="logs",
                printer=prints.append,
            )
            host.handle_command("/voice config")
        joined = "\n".join(prints)
        self.assertTrue(any("未找到" in line for line in prints))
        self.assertIn("小云小云", joined)  # 唤醒词回退默认
        self.assertIn("language = auto", joined)  # 内置默认
        self.assertIn("device = auto", joined)
        self.assertIn("（未设置）", joined)  # TTS 侧缺文件不列假值
        self.assertNotIn("未启用", joined)  # 未被 enabled 门禁拦下


class _FakeRouter:
    """假 ModeRouter：记录 switch 调用，按 known 集合校验。"""

    def __init__(self, current: str, known):
        self.current_name = current
        self.known = set(known)
        self.switches: list[str] = []

    def switch(self, name: str):
        if name not in self.known:
            raise ValueError(f"未知模式：{name}")
        self.current_name = name
        self.switches.append(name)
        return name


class TestVoiceHostModeSwitching(unittest.TestCase):
    """语音会话的模式自动切换（切 voice → 退出恢复）。"""

    def _host(self, router, printer):
        return VoiceHost(
            config=VoiceConfig(enabled=True),
            turn_handler=lambda text: None,
            log_dir="logs",
            mode_router=router,
            printer=printer,
        )

    def test_switch_to_voice_and_restore(self):
        prints: list[str] = []
        router = _FakeRouter("default", {"default", "voice"})
        host = self._host(router, prints.append)
        previous = host._switch_to_voice_mode()
        self.assertEqual(previous, "default")
        self.assertEqual(router.current_name, "voice")
        host._restore_mode(previous)
        self.assertEqual(router.current_name, "default")
        self.assertEqual(router.switches, ["voice", "default"])

    def test_switch_noop_when_already_voice(self):
        router = _FakeRouter("voice", {"default", "voice"})
        host = self._host(router, lambda text: None)
        self.assertIsNone(host._switch_to_voice_mode())
        self.assertEqual(router.switches, [])

    def test_switch_without_voice_mode_keeps_current(self):
        prints: list[str] = []
        router = _FakeRouter("default", {"default"})
        host = self._host(router, prints.append)
        self.assertIsNone(host._switch_to_voice_mode())
        self.assertEqual(router.current_name, "default")
        self.assertTrue(any("未配置 voice 模式" in line for line in prints))

    def test_switch_without_router_is_noop(self):
        host = self._host(None, lambda text: None)
        self.assertIsNone(host._switch_to_voice_mode())


class TestVoiceConfigParsing(unittest.TestCase):
    """`voice` 配置段解析（缺段默认关闭；枚举写错启动即报错）。"""

    def _load(self, payload: dict) -> object:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(_json(payload), encoding="utf-8")
            return load_config(str(path))

    def test_missing_section_defaults_disabled(self):
        config = self._load({"llm_provider": "deepseek", "llm_model": "m"})
        self.assertFalse(config.voice.enabled)
        self.assertEqual(config.voice.asr_mode, "ptt")
        self.assertEqual(config.voice.tts_startup_timeout_s, 180)

    def test_voice_section_roundtrip(self):
        config = self._load({
            "llm_provider": "deepseek",
            "llm_model": "m",
            "voice": {
                "enabled": True,
                "asr_mode": "ptt",
                "asr_ptt_key": "space",
                "tts_startup_timeout_s": 60,
                "tts_synth_timeout_s": 90,
            },
        })
        self.assertTrue(config.voice.enabled)
        self.assertEqual(config.voice.asr_ptt_key, "space")
        self.assertEqual(config.voice.tts_startup_timeout_s, 60)
        self.assertEqual(config.voice.tts_synth_timeout_s, 90)
        # 缺省路径回落到内置默认（相对路径，不绑定机器）。
        self.assertEqual(config.voice.asr_launcher, "voice/voice-input/voice.bat")
        self.assertEqual(
            config.voice.tts_config,
            "voice/voice-output/config/service-kokoro.json",
        )

    def test_invalid_asr_mode_fails_fast(self):
        with self.assertRaises(ValueError):
            self._load({
                "llm_provider": "deepseek",
                "llm_model": "m",
                "voice": {"asr_mode": "unknown"},
            })


def _json(payload: dict) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
