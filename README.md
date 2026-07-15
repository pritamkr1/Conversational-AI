# Resonance — Emotion-Aware Voice Application

Flask, deployment-ready. Every stage is behind a swappable interface.

```
 mic + camera
     │
     ▼
┌──────────────┐   audio+frames    ┌──────────────┐
│   STREAMING  │ ───────────────▶  │   EMOTION    │  CAVET (audio+video, concat fusion)
│     STT      │                   │  + PROSODY   │  → emotion, confidence, TTS params
│  (Whisper)   │ ◀── transcript    └──────────────┘
└──────────────┘                          │
                                           ▼
                                   ┌──────────────┐  local Ollama  OR  remote API
                                   │     LLM      │  (emotion injected into prompt)
                                   │  (streaming) │
                                   └──────────────┘
                                           │ tokens
                                           ▼
                                   ┌──────────────┐  synthesize + emit per sentence
                                   │  STREAMING   │  → user hears chunk 1 while the LLM
                                   │     TTS      │     is still writing chunk 2
                                   └──────────────┘
                                           │ audio chunks (SSE)
                                           ▼
                                       speaker
```

## Replaceable sections

Each stage implements an interface in `pipeline/base.py` and is built by a
factory. Swap an implementation in one place — nothing else changes.

| Stage | Interface | Implementations | Select with |
|---|---|---|---|
| STT | `BaseSTT` | `WhisperSTT` (segment-streaming) | `STT_BACKEND` |
| Emotion | `BaseEmotion` | `CAVETEmotion` | — |
| Prosody | `BaseProsody` | `LearnedProsody`, `NeutralProsody` | auto |
| LLM | `BaseLLM` | `OllamaLocalLLM`, `OpenAICompatLLM` | `LLM_MODE` |
| TTS | `BaseTTS` | `KokoroTTS`, `XTTSStreaming` | `TTS_BACKEND` |

## Streaming, both directions

- **STT** streams segment-by-segment (`transcribe_stream`) — the mirror image of TTS.
- **TTS** streams per sentence: the orchestrator (`pipeline/__init__.py::converse_stream`)
  buffers LLM tokens, and the moment a sentence completes it pushes it through
  TTS and emits the audio over SSE. First audio plays in ~250 ms instead of
  waiting for the full clip.

## LLM: local or API

```bash
# Local Ollama (default)
export LLM_MODE=local OLLAMA_HOST=http://localhost:11434 OLLAMA_MODEL=llama3.1

# Remote API (OpenAI-compatible: OpenAI, Groq, Together, or a remote Ollama /v1)
export LLM_MODE=api API_BASE_URL=https://api.openai.com/v1 API_KEY=sk-... API_MODEL=gpt-4o-mini
```

## Artifacts (copy from Kaggle `/kaggle/working` into `./artifacts/`)

| File | From |
|---|---|
| `best_cavet_seed42.pth` | training notebook |
| `audio_norm_stats.pt` | training notebook (**critical** — same norm as training) |
| `prosody_regressor.pth` | prosody notebook |
| `prosody_scaler.pkl` | prosody notebook |

Paths are configurable via env vars (`CAVET_WEIGHTS`, `AUDIO_STATS`, …) in `config.py`.

## Run

**Local dev**
```bash
pip install -r requirements.txt
sudo apt-get install espeak-ng         # for kokoro TTS
ollama pull llama3.1                    # if LLM_MODE=local
mkdir artifacts && cp /path/to/*.pth /path/to/*.pt /path/to/*.pkl artifacts/
python server.py                        # http://localhost:5000
```

**Production**
```bash
gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 8 --timeout 0 server:app
```

**Docker**
```bash
docker build -t resonance .
docker run -p 5000:5000 -v $(pwd)/artifacts:/app/artifacts \
  -e LLM_MODE=local -e OLLAMA_HOST=http://host.docker.internal:11434 resonance
```

## Consistency rule (don't break this)

The app extracts features **identically to training**:
- Audio: `HUBERT_MODEL`, layers 6–24, global-norm from `audio_norm_stats.pt`, pool→32
- Video: MediaPipe face crop → HSEmotion `enet_b2_8` (AffectNet), `[16, D]`

`HUBERT_MODEL` and `HUBERT_LAYERS` in `config.py` must match what you extracted
the 40 GB features with, or emotion accuracy silently degrades.

## API

| Method | Route | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | — | active backends + device |
| POST | `/api/perceive` | multipart: `audio` (wav) + `frames[]` (jpg) | `{emotion, conf, transcript, tts_params}` |
| POST | `/api/converse` | json: `{transcript, emotion, conf, tts_params}` | SSE: `text` + `audio` (base64 wav) events |
