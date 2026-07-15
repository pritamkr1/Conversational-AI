"""
base.py — abstract interfaces. Each pipeline stage implements one of these,
so any stage can be swapped without touching the rest of the app.

    BaseSTT      audio  -> text            (streaming: yields partial text)
    BaseEmotion  audio+frames -> emotion
    BaseLLM      text+emotion -> reply     (streaming: yields text chunks)
    BaseProsody  audio -> tts params
    BaseTTS      text -> audio             (streaming: yields audio chunks)
"""
from abc import ABC, abstractmethod
from typing import Iterator, Optional
import numpy as np


class BaseSTT(ABC):
    @abstractmethod
    def transcribe(self, wav: np.ndarray) -> str:
        """Full-utterance transcription."""

    def transcribe_stream(self, wav: np.ndarray) -> Iterator[str]:
        """Yield partial transcripts as segments finalize. Default: one shot."""
        yield self.transcribe(wav)


class BaseEmotion(ABC):
    @abstractmethod
    def predict(self, wav: np.ndarray, frames: list) -> dict:
        """Return {'emotion': str, 'conf': float, 'raw_audio': tensor|None}."""


class BaseLLM(ABC):
    @abstractmethod
    def generate_stream(self, text: str, emotion: str, conf: float, context: str = "", pitch_std: float = 20.0) -> Iterator[str]:
        """Yield response text chunks (tokens/words) as they are produced.
        
        Args:
            text: User's message
            emotion: Detected emotion
            conf: Confidence score
            context: Optional previous conversation context for multi-turn support
        """


class BaseProsody(ABC):
    @abstractmethod
    def predict(self, raw_audio) -> dict:
        """Return TTS params: {'speed','pitch_shift','pitch_std','energy_scale'}."""


class BaseTTS(ABC):
    sample_rate: int = 24000

    @abstractmethod
    def synthesize_stream(self, text: str, emotion: str,
                          params: Optional[dict] = None) -> Iterator[np.ndarray]:
        """Yield float32 mono audio chunks as they are synthesized."""
