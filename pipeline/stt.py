"""
stt.py — Speech-to-Text. Swappable via build_stt(cfg).

WhisperSTT streams segment-by-segment: faster-whisper yields segments as it
decodes, so transcribe_stream() emits partial text without waiting for the
whole utterance — the STT mirror-image of streaming TTS.
"""
from typing import Iterator
import numpy as np
from .base import BaseSTT


class WhisperSTT(BaseSTT):
    def __init__(self, model="base.en", device="cpu", compute_type="int8"):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, wav: np.ndarray) -> str:
        segments, _ = self.model.transcribe(wav, beam_size=5, language="en")
        return " ".join(s.text for s in segments).strip()

    def transcribe_stream(self, wav: np.ndarray) -> Iterator[str]:
        segments, _ = self.model.transcribe(wav, beam_size=5, language="en")
        for seg in segments:                      # yielded as each finalizes
            txt = seg.text.strip()
            if txt:
                yield txt


def build_stt(cfg) -> BaseSTT:
    if cfg.STT_BACKEND == "whisper":
        return WhisperSTT(cfg.WHISPER_MODEL, cfg.WHISPER_DEVICE, cfg.WHISPER_COMPUTE)
    raise ValueError(f"Unknown STT backend: {cfg.STT_BACKEND}")
