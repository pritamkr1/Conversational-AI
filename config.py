"""
config.py — single source of truth for every swappable setting.
Override any value with an environment variable of the same name.
"""
import os

try:
    from dotenv import load_dotenv      # optional: loads a .env file if present
    load_dotenv()
except Exception:
    pass


def _env(key, default):
    return os.environ.get(key, default)


class Config:
    # ── Artifacts (copy these from Kaggle /kaggle/working) ───────────────────
    CAVET_WEIGHTS   = _env("CAVET_WEIGHTS",   "artifacts/best_cavet_seed42.pth")
    AUDIO_STATS     = _env("AUDIO_STATS",     "artifacts/audio_norm_stats.pt")
    PROSODY_WEIGHTS = _env("PROSODY_WEIGHTS", "artifacts/prosody_regressor.pth")
    PROSODY_SCALER  = _env("PROSODY_SCALER",  "artifacts/prosody_scaler.pkl")

    # ── Feature extractors (MUST match training) ─────────────────────────────
    HUBERT_MODEL    = _env("HUBERT_MODEL", "facebook/hubert-large-ls960-ft")
    HUBERT_LAYERS   = (6, 25)                 # layers 6-24 → 19 layers
    HSEMOTION_MODEL = _env("HSEMOTION_MODEL", "enet_b2_8")
    FEAT_DIM        = 512
    AUDIO_DIM       = 1024
    AUDIO_T_DIM     = 32
    NUM_FRAMES      = 16
    EMOTIONS        = ["angry", "disgust", "fear", "happy", "neutral", "sad"]

    # ── Component selection (swap implementations here) ──────────────────────
    STT_BACKEND     = _env("STT_BACKEND", "whisper")     # whisper
    LLM_MODE        = _env("LLM_MODE",    "local")        # local | api
    TTS_BACKEND     = _env("TTS_BACKEND", "edge")          # edge | kokoro | xtts

    # ── STT (Whisper) ────────────────────────────────────────────────────────
    WHISPER_MODEL   = _env("WHISPER_MODEL", "tiny.en")
    WHISPER_DEVICE  = _env("WHISPER_DEVICE", "cpu")
    WHISPER_COMPUTE = _env("WHISPER_COMPUTE", "int8")

    # ── LLM: local Ollama ────────────────────────────────────────────────────
    OLLAMA_HOST     = _env("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_MODEL    = _env("OLLAMA_MODEL", "llama3.1")

    # ── LLM: remote API (OpenAI-compatible: OpenAI, Groq, Together,
    #        remote Ollama's /v1 endpoint, etc.) ─────────────────────────────
    API_BASE_URL    = _env("API_BASE_URL", "https://api.openai.com/v1")
    API_KEY         = _env("API_KEY", "")
    API_MODEL       = _env("API_MODEL", "gpt-4o-mini")

    # ── TTS ──────────────────────────────────────────────────────────────────
    TTS_SAMPLE_RATE = 24000

    # ── Server ───────────────────────────────────────────────────────────────
    HOST = _env("HOST", "0.0.0.0")
    PORT = int(_env("PORT", "5000"))
    DEVICE = _env("DEVICE", "auto")           # auto | cpu | cuda


cfg = Config()
