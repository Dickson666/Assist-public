"""Minimal Kokoro-82M helper: load the local ModelScope copy, synthesize, no HF network.

Deliberately standalone — `tts_service/` is NOT touched while we evaluate Kokoro.

Local weights come from `tools/download_kokoro.py`:
    models/Kokoro-82M/config.json
    models/Kokoro-82M/kokoro-v1_0.pth
    models/Kokoro-82M/voices/<name>.pt

KPipeline normally downloads voices via `hf_hub_download`; here we hand it an
absolute `*.pt` path instead (`load_single_voice` accepts that), and construct
KModel from local paths so nothing touches huggingface.co (which is unreachable
on this box).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Kokoro-82M"
SAMPLE_RATE = 24000

# Everything (jieba's dict cache included) must stay inside voice-output, and no
# code path may silently fall back to huggingface.co — it is unreachable here, and
# a silent fallback would turn "offline" into a 20-minute hang. Assign directly,
# not setdefault: the harness pre-sets TEMP to its own dir and `tempfile` caches
# gettempdir(), so setdefault would silently lose (same trap as MODELSCOPE_HOME,
# README §9.6). Must run before any misaki/jieba import.
_TMP = ROOT / "cache" / "tmp"
_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = str(_TMP)
os.environ["TEMP"] = str(_TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# lang_code -> (kokoro lang letter, description)
LANG_CODES = {
    "z": ("z", "Chinese"),
    "a": ("a", "American English"),
    "b": ("b", "British English"),
    "e": ("e", "Spanish"),
    "f": ("f", "French"),
    "h": ("h", "Hindi"),
    "i": ("i", "Italian"),
    "j": ("j", "Japanese"),
    "p": ("p", "Portuguese"),
}


def all_voices() -> list[str]:
    d = MODEL_DIR / "voices"
    return sorted(p.stem for p in d.glob("*.pt"))


def voices_for(lang_code: str) -> list[str]:
    return [v for v in all_voices() if v.startswith(lang_code)]


def voice_path(voice: str) -> str:
    p = MODEL_DIR / "voices" / f"{voice}.pt"
    if not p.is_file():
        raise FileNotFoundError(f"voice not found: {p}")
    return str(p)


class KokoroEngine:
    """One KModel, several KPipelines (one per language) — mirrors KModel reuse."""

    def __init__(self, device: str = "cuda", repo_id: str = "hexgrad/Kokoro-82M"):
        from kokoro import KModel, KPipeline

        self.device = device
        self.repo_id = repo_id
        self.load_seconds = 0.0
        t0 = time.perf_counter()
        self.model = KModel(
            repo_id=repo_id,
            config=str(MODEL_DIR / "config.json"),
            model=str(MODEL_DIR / "kokoro-v1_0.pth"),
        ).to(device).eval()
        self._pipelines: dict[str, object] = {}
        self._KPipeline = KPipeline
        self.load_seconds = time.perf_counter() - t0

    def pipeline(self, lang_code: str):
        lang_code = lang_code.lower()
        if lang_code not in LANG_CODES:
            raise ValueError(f"unsupported lang_code {lang_code!r}; known: {sorted(LANG_CODES)}")
        if lang_code not in self._pipelines:
            self._pipelines[lang_code] = self._KPipeline(
                lang_code=lang_code,
                repo_id=self.repo_id,
                model=self.model,
                device=self.device,
            )
        return self._pipelines[lang_code]

    def synthesize(self, text: str, voice: str, lang_code: str, speed: float = 1.0) -> dict:
        """One utterance -> one waveform. Returns timing + audio, nothing written to disk."""
        pipe = self.pipeline(lang_code)
        vp = voice_path(voice) if not voice.endswith(".pt") else voice
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunks = [r.audio for r in pipe(text, voice=vp, speed=speed) if r.audio is not None]
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        gen_s = time.perf_counter() - t0
        if not chunks:
            raise RuntimeError(f"Kokoro produced no audio for {text!r}")
        wave = torch.cat([c.reshape(-1) for c in chunks]).numpy().astype(np.float32)
        audio_s = len(wave) / SAMPLE_RATE
        return {
            "text": text,
            "voice": voice,
            "lang_code": lang_code,
            "waveform": wave,
            "sample_rate": SAMPLE_RATE,
            "generate_s": gen_s,
            "audio_seconds": audio_s,
            "rtf": gen_s / audio_s if audio_s else float("inf"),
        }

    def synthesize_split(self, text: str, voice: str, lang_code: str, speed: float = 1.0) -> dict:
        """Same as `synthesize`, but times the two stages separately.

        Mirrors exactly what `KPipeline.__call__` does for each language:
          * lang_code 'a'/'b': g2p -> tokens, then en_tokenize+infer
          * everything else  : g2p -> phoneme string, then infer
        Needed because Kokoro's Chinese G2P (jieba + pypinyin + cn2an) is pure CPU
        work that runs on every call — if it dominates, batching the GPU is pointless.
        """
        pipe = self.pipeline(lang_code)
        vp = voice_path(voice) if not voice.endswith(".pt") else voice
        cuda = self.device.startswith("cuda")

        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if lang_code.lower() in ("a", "b"):
            _, tokens = pipe.g2p(text)
            infer_input = tokens
        else:
            ps, _ = pipe.g2p(text)
            infer_input = ps
        if cuda:
            torch.cuda.synchronize()
        g2p_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        chunks = [
            r.audio
            for r in pipe.generate_from_tokens(infer_input, voice=vp, speed=speed, model=self.model)
            if r.audio is not None
        ]
        if cuda:
            torch.cuda.synchronize()
        model_s = time.perf_counter() - t1

        if not chunks:
            raise RuntimeError(f"Kokoro produced no audio for {text!r}")
        wave = torch.cat([c.reshape(-1) for c in chunks]).numpy().astype(np.float32)
        audio_s = len(wave) / SAMPLE_RATE
        gen_s = g2p_s + model_s
        return {
            "text": text,
            "voice": voice,
            "lang_code": lang_code,
            "waveform": wave,
            "sample_rate": SAMPLE_RATE,
            "g2p_s": g2p_s,
            "model_s": model_s,
            "generate_s": gen_s,
            "audio_seconds": audio_s,
            "rtf": gen_s / audio_s if audio_s else float("inf"),
            "model_rtf": model_s / audio_s if audio_s else float("inf"),
        }

    def vram_mib(self) -> dict:
        if not self.device.startswith("cuda"):
            return {}
        return {
            "allocated": torch.cuda.memory_allocated() / 2**20,
            "reserved": torch.cuda.memory_reserved() / 2**20,
            "peak": torch.cuda.max_memory_allocated() / 2**20,
        }


def write_wav(path: str | os.PathLike, wave: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
    import soundfile as sf

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), wave, sample_rate)
    return str(out)
