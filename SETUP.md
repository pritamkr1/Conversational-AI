# SETUP — everything to download & install

There are **four** layers: system libraries, pip packages, auto-downloaded
models, and your trained artifacts.

---

## 1. System packages (apt — NOT pip)

These cannot be pip-installed. On Ubuntu/Debian:

```bash
sudo apt-get update && sudo apt-get install -y \
    espeak-ng \        # required by Kokoro TTS (phonemizer backend)
    ffmpeg \           # audio decode/resample
    libsndfile1 \      # soundfile backend
    libgl1 \           # opencv runtime
    libglib2.0-0       # opencv runtime
```
macOS: `brew install espeak ffmpeg libsndfile`

---

## 2. pip packages

```bash
pip install -r requirements.txt
```

If installing PyTorch separately for CUDA:
```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

What each pins and why it matters:

| Package | Pin | Note |
|---|---|---|
| `torch` | 2.3.1 | core |
| `transformers` | 4.44.2 | loads HuBERT |
| `numpy` | 1.26.4 | **must stay <2.0** (breaks torch/librosa/mediapipe) |
| `hsemotion` | 0.3.0 | AffectNet video backbone |
| `timm` | **0.9.16** | **must be <1.0** or HSEmotion's pickled model crashes (`conv_s2d`) |
| `mediapipe` | 0.10.14 | face detection (Tasks API) |
| `opencv-python-headless` | 4.10.0.84 | headless = no GUI deps |
| `faster-whisper` | 1.0.3 | STT |
| `kokoro` | 0.9.4 | TTS (needs espeak-ng) |
| `ollama` / `openai` | — | LLM local / api |
| `flask` / `gunicorn` | — | server |

---

## 3. Models that AUTO-download on first run (~2 GB total, cached)

You don't install these manually — the code pulls them the first time. Just
budget the disk + first-run time. Names so you know what's downloading:

| Model | Pulled by | Trigger | Size |
|---|---|---|---|
| `facebook/hubert-large-ls960-ft` | transformers | first emotion call | ~1.2 GB |
| Whisper `base.en` | faster-whisper | server init | ~140 MB |
| HSEmotion `enet_b2_8` (AffectNet) | hsemotion | server init | ~30 MB |
| `blaze_face_short_range.tflite` | our code (urllib) | server init | ~1 MB |
| Kokoro voices + model | kokoro | first TTS call | ~330 MB |

> First request is slow (downloads + model load). Subsequent ones are fast.
> To pre-warm in Docker, add a build step that imports each once.

---

## 4. Ollama (only if `LLM_MODE=local`)

Ollama is a separate binary, not a pip package:

```bash
# install (Linux/macOS)
curl -fsSL https://ollama.com/install.sh | sh

# pull the model you set in OLLAMA_MODEL
ollama pull llama3.1            # ~4.7 GB

# verify it's serving
curl http://localhost:11434/api/tags
```
If `LLM_MODE=api`, skip Ollama entirely and set `API_BASE_URL` / `API_KEY` / `API_MODEL`.

---

## 5. Your trained artifacts (you provide — from Kaggle)

```bash
mkdir -p artifacts
cp best_cavet_seed42.pth  artifacts/
cp audio_norm_stats.pt    artifacts/
cp prosody_regressor.pth  artifacts/
cp prosody_scaler.pkl     artifacts/
```

---

## Full sequence

```bash
# 1. system
sudo apt-get install -y espeak-ng ffmpeg libsndfile1 libgl1 libglib2.0-0
# 2. python
pip install -r requirements.txt
# 3. ollama (if local)
curl -fsSL https://ollama.com/install.sh | sh && ollama pull llama3.1
# 4. artifacts
mkdir artifacts && cp /path/to/{best_cavet_seed42.pth,audio_norm_stats.pt,prosody_regressor.pth,prosody_scaler.pkl} artifacts/
# 5. run (models auto-download on first request)
python server.py        # → http://localhost:5000
```
