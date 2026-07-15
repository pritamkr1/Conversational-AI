"""
tts.py — Streaming Text-to-Speech. Swappable via build_tts(cfg).

Backends (select via TTS_BACKEND env var):
  edge   — Microsoft Edge TTS (cloud, free, ~0.5 s, high quality)  ← default
  kokoro — Local Kokoro TTS  (CPU, ~3 s, no internet needed)
  xtts   — Local Coqui XTTS  (CPU, single chunk)
"""
from typing import Iterator, Optional
import io, asyncio
import numpy as np
from .base import BaseTTS


# ── voice maps ───────────────────────────────────────────────────────────────

_EDGE_VOICE = {
    "angry":  "en-US-AriaNeural",
    "disgust": "en-US-AriaNeural",
    "fear":    "en-US-AriaNeural",
    "happy":   "en-US-AriaNeural",
    "neutral": "en-US-AriaNeural",
    "sad":     "en-US-AriaNeural",
}

_KOKORO_VOICE = {
    "angry":   "af_bella",
    "disgust": "af_bella",
    "fear":    "af_bella",
    "happy":   "af_bella",
    "neutral": "af_bella",
    "sad":     "af_bella",
}

# ── Edge TTS (default — fast, cloud, free) ───────────────────────────────────

class EdgeTTS(BaseTTS):
    """
    Uses Microsoft Edge's TTS service via the edge-tts package.
    Requires internet. Returns audio in ~0.5 s regardless of text length.
    """
    sample_rate = 24000

    def synthesize_stream(self, text, emotion, params=None) -> Iterator[np.ndarray]:
        import edge_tts, miniaudio, sys

        voice  = _EDGE_VOICE.get(emotion, "en-US-JennyNeural")
        speed  = (params or {}).get("speed", 1.0)
        pitch  = (params or {}).get("pitch_shift", 0.0)
        speed = max(0.95, min(speed, 1.05))
        pitch = max(-0.25, min(pitch, 0.25))
        pct    = int((speed - 1.0) * 100)
        rate   = f"+{pct}%" if pct >= 0 else f"{pct}%"
        # pitch_shift is in semitones; Edge TTS uses Hz offset (~8 Hz per semitone)
        hz     = int(pitch * 8)
        pitch_str = f"+{hz}Hz" if hz >= 0 else f"{hz}Hz"

        async def _fetch():
            communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch_str)
            chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)

        try:
            # asyncio.run() fails from non-main threads on Windows — use new_event_loop
            loop = asyncio.new_event_loop()
            try:
                mp3_bytes = loop.run_until_complete(_fetch())
            finally:
                loop.close()

            if not mp3_bytes:
                sys.stderr.write("[EdgeTTS] empty audio response\n"); sys.stderr.flush()
                return

            decoded = miniaudio.decode(mp3_bytes,
                                       output_format=miniaudio.SampleFormat.FLOAT32,
                                       nchannels=1,
                                       sample_rate=self.sample_rate)
            data = np.frombuffer(decoded.samples, dtype=np.float32).copy()
            if data.size > 0:
                yield data
        except Exception as e:
            sys.stderr.write(f"[EdgeTTS] error: {e}\n"); sys.stderr.flush()


# ── Kokoro TTS (local fallback) ───────────────────────────────────────────────

class KokoroTTS(BaseTTS):
    sample_rate = 24000

    def __init__(self):
        from kokoro import KPipeline
        self.pipe = KPipeline(lang_code="a")

    def synthesize_stream(self, text, emotion, params=None) -> Iterator[np.ndarray]:
        speed = (params or {}).get("speed", 1.0)
        speed = max(0.95, min(speed, 1.05))

        voice = _KOKORO_VOICE.get(emotion, "af_bella")
        for _, _, audio in self.pipe(text, voice=voice, speed=speed):
            yield np.asarray(audio, dtype=np.float32)


# ── XTTS (local, single chunk) ────────────────────────────────────────────────

class XTTSStreaming(BaseTTS):
    sample_rate = 24000

    def __init__(self):
        from TTS.api import TTS
        self.engine = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

    def synthesize_stream(self, text, emotion, params=None) -> Iterator[np.ndarray]:
        speed = (params or {}).get("speed", 1.0)
        yield np.asarray(self.engine.tts(text=text, language="en", speed=speed),
                         dtype=np.float32)


# ── Windows SAPI5 TTS (offline, instant, no API key) ─────────────────────────

_TTS_LOCK = __import__("threading").Lock()   # pyttsx3 is not thread-safe

_SAPI_GENDER = {
    "angry": "female", "disgust": "female", "fear": "female",
    "happy": "female", "neutral": "female", "sad": "female",
}

# SAPI5 voice names use "Zira"/"Hazel" for female, "David"/"Mark" for male
_SAPI_FEMALE_KEYWORDS = {"zira", "hazel", "eva", "sabina", "helena"}
_SAPI_MALE_KEYWORDS   = {"david", "mark", "james", "paul"}

class WindowsTTS(BaseTTS):
    """Uses Windows SAPI5 via pyttsx3 — offline, <0.3 s, no dependencies."""
    sample_rate = 22050

    def synthesize_stream(self, text, emotion, params=None) -> Iterator[np.ndarray]:
        import pyttsx3, tempfile, os, soundfile as sf, librosa, sys

        speed  = (params or {}).get("speed", 1.0)
        gender = _SAPI_GENDER.get(emotion, "female")
        keywords = _SAPI_FEMALE_KEYWORDS if gender == "female" else _SAPI_MALE_KEYWORDS

        with _TTS_LOCK:
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", int(165 * speed))
                for v in engine.getProperty("voices"):
                    if any(k in v.name.lower() for k in keywords):
                        engine.setProperty("voice", v.id); break
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    tmp = f.name
                engine.save_to_file(text, tmp)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                sys.stderr.write(f"[WindowsTTS] synthesis error: {e}\n"); sys.stderr.flush()
                return

        try:
            data, sr = sf.read(tmp, dtype="float32")
            if data.ndim > 1: data = data.mean(axis=1)
            if sr != self.sample_rate:
                import librosa
                data = librosa.resample(data, orig_sr=sr, target_sr=self.sample_rate)
            if data.size > 0:
                yield data
        except Exception as e:
            sys.stderr.write(f"[WindowsTTS] decode error: {e}\n"); sys.stderr.flush()
        finally:
            try: os.unlink(tmp)
            except: pass


# ── factory ───────────────────────────────────────────────────────────────────

def build_tts(cfg) -> BaseTTS:
    if cfg.TTS_BACKEND == "edge":
        return EdgeTTS()
    if cfg.TTS_BACKEND == "windows":
        return WindowsTTS()
    if cfg.TTS_BACKEND == "kokoro":
        return KokoroTTS()
    if cfg.TTS_BACKEND == "xtts":
        return XTTSStreaming()
    raise ValueError(f"Unknown TTS_BACKEND: {cfg.TTS_BACKEND}")
