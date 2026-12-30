"""Kokoro-82M 后端（hexgrad/Kokoro-82M，Apache 2.0）。

与 Qwen3 后端的三个关键差异，都在这里就地解决：

1. **510 音素静默截断**：`KPipeline` 超过 510 音素会 `ps[:510]` 静默丢内容，
   而那条 warning 被 `logger.disable("kokoro")` 关掉了（实测：从第 9 句起音频时长
   冻结在 19.40s 一动不动）。本后端在**音素数**上精确切分（不是按字符猜），
   保证单次调用不超限，因此服务层怎么传长文本都不会丢内容。
2. **逐句接缝静音 +1.18s**：每句自带约 350ms 首静音 + 750ms 尾静音。
   按 `kokoro.trim_silence_ms`（默认 60ms）裁剪后，与整段一次合成只差 +0.10s。
3. **无真批量**：`KPipeline` 对 list 是顺序处理，所以 `native_batch=False`。
   在 RTF 0.060 下这无所谓（逐句反而延迟更低）。

能力边界：54 个音色、8 种语言（日语需另装 `misaki[ja]`）、不支持克隆与风格指令。
详见早期实测记录。本模块不在导入期 import torch / kokoro。
"""
from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .base import BackendCapabilities, SynthRequest, TtsBackend, trim_silence

# 语言名/别名 -> Kokoro 单字母 lang_code
LANGUAGE_ALIASES: dict[str, str] = {
    "z": "z", "zh": "z", "zh-cn": "z", "chinese": "z", "mandarin": "z",
    "chinese (mandarin)": "z", "中文": "z", "普通话": "z",
    "a": "a", "en": "a", "en-us": "a", "english": "a", "american english": "a",
    "b": "b", "en-gb": "b", "british english": "b", "british": "b",
    "e": "e", "es": "e", "spanish": "e",
    "f": "f", "fr": "f", "french": "f",
    "h": "h", "hi": "h", "hindi": "h",
    "i": "i", "it": "i", "italian": "i",
    "j": "j", "ja": "j", "japanese": "j",
    "p": "p", "pt": "p", "portuguese": "p",
}

# lang_code -> 对宿主展示的规范名
LANGUAGE_NAMES: dict[str, str] = {
    "z": "chinese", "a": "english", "b": "british_english", "e": "spanish",
    "f": "french", "h": "hindi", "i": "italian", "j": "japanese", "p": "portuguese",
}

# 每个语言真正需要哪些可选依赖（用 find_spec 探测，不触发导入）
_LANG_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "z": ("jieba", "pypinyin", "cn2an"),
    "a": ("spacy", "en_core_web_sm"),
    "b": ("spacy", "en_core_web_sm"),
    "j": ("pyopenjtalk",),
    "e": ("phonemizer",),
    "f": ("phonemizer",),
    "h": ("phonemizer",),
    "i": ("phonemizer",),
    "p": ("phonemizer",),
}

_SEGMENT_SPLIT = re.compile(r"(?<=[。！？!?；;…\n])")


@dataclass
class KokoroRuntime:
    """Kokoro 的运行时状态：一个 KModel + 按语言缓存的 KPipeline。"""

    kmodel: Any
    model_dir: Path
    voices_dir: Path
    device: str
    repo_id: str
    voices: list[str] = field(default_factory=list)
    pipelines: dict[str, Any] = field(default_factory=dict)
    sample_rate: int = 24000


class KokoroBackend(TtsBackend):
    name = "kokoro"
    label = "Kokoro-82M"
    default_path = "models/Kokoro-82M"

    # ---------------------------------------------------------------- 生命周期
    def load(self, *, model_dir: Path, device: str, dtype: str, attn_implementation: str) -> Any:
        from kokoro import KModel

        from ..errors import ModelLoadError

        config_path = model_dir / "config.json"
        weights = model_dir / "kokoro-v1_0.pth"
        if not config_path.is_file() or not weights.is_file():
            raise ModelLoadError(
                f"Kokoro 权重不完整：需要 {config_path.name} 与 {weights.name}。"
                f"先运行 tools/download_kokoro.py（ModelScope，约 355 MB）。"
            )

        opts = self._options()
        kmodel = KModel(
            repo_id=opts.repo_id,
            config=str(config_path),
            model=str(weights),
        ).to(device).eval()

        voices_dir = model_dir / opts.voices_subdir
        voices = sorted(p.stem for p in voices_dir.glob("*.pt")) if voices_dir.is_dir() else []
        if not voices:
            raise ModelLoadError(f"未找到音色包：{voices_dir}（应有 54 个 *.pt）")

        return KokoroRuntime(
            kmodel=kmodel,
            model_dir=model_dir,
            voices_dir=voices_dir,
            device=device,
            repo_id=opts.repo_id,
            voices=voices,
        )

    def unload(self, model: Any) -> None:
        if isinstance(model, KokoroRuntime):
            model.pipelines.clear()

    def runtime_device(self, model: Any, fallback: str) -> str:
        if isinstance(model, KokoroRuntime):
            return str(getattr(model.kmodel, "device", fallback))
        return fallback

    # ---------------------------------------------------------------- 能力自述
    def capabilities(self, model: Any) -> BackendCapabilities:
        runtime: KokoroRuntime = model
        langs: list[str] = []
        missing: list[str] = []
        for code, name in LANGUAGE_NAMES.items():
            if not any(v.startswith(code) for v in runtime.voices):
                continue
            absent = [m for m in _LANG_REQUIREMENTS.get(code, ()) if importlib.util.find_spec(m) is None]
            if absent:
                missing.append(f"{name}(缺 {'/'.join(absent)})")
                continue
            langs.append(name)
        notes = "voices 目录即音色清单；不支持克隆与风格指令"
        if missing:
            notes += f"；未启用的语言: {', '.join(missing)}"
        return BackendCapabilities(
            speakers=list(runtime.voices),
            languages=langs,
            supports_instruct=False,
            supports_voice_clone=False,
            native_batch=False,          # KPipeline 对 list 是顺序处理
            max_text_chars=0,            # 后端内部已按音素数切分，不丢内容
            sample_rate=runtime.sample_rate,
            notes=notes,
        )

    def describe_extra(self) -> dict[str, Any]:
        opts = self._options()
        return {
            "max_phonemes": opts.max_phonemes,
            "trim_silence_ms": opts.trim_silence_ms,
            "voice_mixing": "speaker 传 '音色A,音色B' 会按算术平均混合（官方 load_voice 行为）",
        }

    # ------------------------------------------------------------------ 生成
    def generate(
        self,
        model: Any,
        request: SynthRequest,
        generation: Any,
    ) -> list[tuple[np.ndarray, int]]:
        runtime: KokoroRuntime = model
        opts = self._options()
        lang_spec = request.language or generation.language
        lang_code = self._resolve_language(lang_spec)
        pipe = self._pipeline(runtime, lang_code)
        voice_arg = self._resolve_voice(runtime, request.speaker or generation.speaker)

        out: list[tuple[np.ndarray, int]] = []
        for text in request.texts:
            pieces = self._split_by_phonemes(pipe, lang_code, text, opts.max_phonemes)
            waves: list[np.ndarray] = []
            for piece in pieces:
                ps = self._phonemes(pipe, lang_code, piece)
                audio = self._infer(runtime, pipe, ps, voice_arg)
                waves.append(audio)
            if len(waves) == 1:
                wave = waves[0]
            else:
                # 内部切分点必须裁，否则每片自带的首尾静音会叠成一段长停顿
                wave = np.concatenate(
                    [trim_silence(w, runtime.sample_rate, opts.trim_silence_ms) for w in waves]
                )
            wave = trim_silence(wave, runtime.sample_rate, opts.trim_silence_ms)
            out.append((wave.astype(np.float32), runtime.sample_rate))
        return out

    def warmup_text(self, language: str) -> str:
        try:
            code = self._resolve_language(language)
        except Exception:  # noqa: BLE001
            return "你好。"
        return {
            "z": "你好。", "a": "Hello.", "b": "Hello.",
            "e": "Hola.", "f": "Bonjour.", "h": "नमस्ते।",
            "i": "Ciao.", "j": "こんにちは。", "p": "Olá.",
        }.get(code, "你好。")

    # ------------------------------------------------------------- 内部：配置
    def _options(self) -> Any:
        from ..config import KokoroConfig

        opts = getattr(self.config, "kokoro", None)
        return opts if isinstance(opts, KokoroConfig) else KokoroConfig()

    # ------------------------------------------------------------- 内部：语言
    @staticmethod
    def _resolve_language(spec: str) -> str:
        from ..errors import SynthesisError

        key = (spec or "").strip().lower()
        code = LANGUAGE_ALIASES.get(key)
        if code is not None:
            return code
        raise SynthesisError(
            f"Kokoro 不认识语言 {spec!r}；可用: "
            + ", ".join(sorted(LANGUAGE_NAMES.values()))
        )

    def _pipeline(self, runtime: KokoroRuntime, lang_code: str) -> Any:
        from kokoro import KPipeline

        from ..errors import SynthesisError

        pipe = runtime.pipelines.get(lang_code)
        if pipe is not None:
            return pipe
        try:
            pipe = KPipeline(
                lang_code=lang_code,
                repo_id=runtime.repo_id,
                model=runtime.kmodel,
                device=runtime.device,
            )
        except ImportError as exc:
            hint = {
                "j": "需要 pip install 'misaki[ja]'（pyopenjtalk）",
                "z": "需要 pip install 'misaki[zh]'",
                "a": "需要 pip install 'misaki[en]' + tools/fetch_spacy_en_model.py",
                "b": "需要 pip install 'misaki[en]' + tools/fetch_spacy_en_model.py",
            }.get(lang_code, "需要 phonemizer + espeak-ng")
            raise SynthesisError(
                f"Kokoro 无法构造 {LANGUAGE_NAMES.get(lang_code, lang_code)} 的文本前端：{exc}；{hint}"
            ) from exc
        runtime.pipelines[lang_code] = pipe
        return pipe

    # ------------------------------------------------------------- 内部：音色
    def _resolve_voice(self, runtime: KokoroRuntime, speaker: str) -> str:
        from ..errors import SynthesisError

        raw = (speaker or "").strip()
        if not raw:
            raise SynthesisError("未指定音色（generation.speaker 为空）")
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        resolved: list[str] = []
        for part in parts:
            if part.endswith(".pt"):
                candidate = Path(part)
                if not candidate.is_absolute():
                    candidate = runtime.voices_dir / candidate.name
            else:
                candidate = runtime.voices_dir / f"{part}.pt"
            if not candidate.is_file():
                sample = ", ".join(runtime.voices[:6])
                raise SynthesisError(
                    f"未知音色 {part!r}；Kokoro 共 {len(runtime.voices)} 个音色，例如 {sample} …"
                )
            resolved.append(str(candidate))
        return ",".join(resolved)

    # ------------------------------------------------------- 内部：文本前端
    @staticmethod
    def _phonemes(pipe: Any, lang_code: str, text: str) -> str:
        if lang_code in ("a", "b"):
            _, tokens = pipe.g2p(text)
            return pipe.tokens_to_ps(tokens)
        ps, _ = pipe.g2p(text)
        return ps

    def _split_by_phonemes(self, pipe: Any, lang_code: str, text: str, limit: int) -> list[str]:
        """切成每片音素数 ≤ limit 的片段（先强标点、必要时二分硬切）。

        用**实际音素数**而不是字符数：中文约 3.92 音素/字，英文比例完全不同，
        按字符猜必然误判。G2P 只要 ~2ms，多算几次远比静默丢内容划算。
        """
        if self._plen(pipe, lang_code, text) <= limit:
            return [text]
        parts = [p for p in _SEGMENT_SPLIT.split(text) if p.strip()] or [text]
        out: list[str] = []
        current = ""
        for part in parts:
            if self._plen(pipe, lang_code, part) > limit:
                if current:
                    out.append(current)
                    current = ""
                out.extend(self._hard_split(pipe, lang_code, part, limit))
                continue
            if not current:
                current = part
            elif self._plen(pipe, lang_code, current + part) <= limit:
                current += part
            else:
                out.append(current)
                current = part
        if current:
            out.append(current)
        return out or [text]

    def _hard_split(self, pipe: Any, lang_code: str, text: str, limit: int) -> list[str]:
        if self._plen(pipe, lang_code, text) <= limit:
            return [text]
        mid = len(text) // 2
        if mid == 0:
            from ..errors import SynthesisError

            raise SynthesisError(f"单个字符的音素数已超过上限 {limit}，无法切分: {text!r}")
        return self._hard_split(pipe, lang_code, text[:mid], limit) + self._hard_split(
            pipe, lang_code, text[mid:], limit
        )

    def _plen(self, pipe: Any, lang_code: str, text: str) -> int:
        return len(self._phonemes(pipe, lang_code, text))

    # ------------------------------------------------------------- 内部：推理
    @staticmethod
    def _infer(runtime: KokoroRuntime, pipe: Any, ps: str, voice_arg: str) -> np.ndarray:
        """直接走到 `KPipeline.infer`（= `model(ps, pack[len(ps)-1], speed)`）。

        绕开 `KPipeline.__call__` 的 Generator 外壳，但语义完全一致；
        `load_voice` 接受逗号分隔的绝对 .pt 路径，会做算术平均（官方混合行为）。
        """
        from kokoro import KPipeline

        from ..errors import SynthesisError

        if not ps:
            raise SynthesisError("文本前端未产出音素（可能是纯符号/空文本）")
        if len(ps) > 510:
            raise SynthesisError(
                f"音素串长度 {len(ps)} 超过 Kokoro 硬上限 510（说明切分逻辑有 bug）"
            )
        pack = pipe.load_voice(voice_arg).to(runtime.kmodel.device)
        output = KPipeline.infer(runtime.kmodel, ps, pack, 1.0)
        audio = output.audio
        if audio is None:
            raise SynthesisError("Kokoro 未产出音频")
        return audio.detach().cpu().numpy().reshape(-1)
