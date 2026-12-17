# MultiModal Conversational AI

Resonance is an emotion-aware voice application that combines speech
transcription, audio/video emotion analysis, a conversational language model,
and text-to-speech. It is useful for building voice interactions that adapt
their responses and delivery to a speaker's emotional cues. The project is a
deployment-ready Flask application; model artifacts are provided separately.

The pipeline uses Whisper for speech-to-text, CAVET for emotion analysis, and
supports either a local Ollama model or an OpenAI-compatible API for responses.
Speech output is streamed as it is generated.

## Installation and setup

### Prerequisites

- Python and pip
- System audio and image libraries; on Ubuntu or Debian:

  ```bash
  sudo apt-get update
  sudo apt-get install -y espeak-ng ffmpeg libsndfile1 libgl1 libglib2.0-0
  ```

- Trained model artifacts (see [Configuration and data](#configuration-and-data))
- Ollama for local LLM inference, or credentials for an OpenAI-compatible API

For detailed dependency notes, CUDA setup, and Windows instructions, see
[SETUP.md](SETUP.md) and [WINDOWS_SETUP.md](WINDOWS_SETUP.md).

### Install and run

```bash
git clone https://github.com/pritamkr1/Conversational-AI.git
cd Conversational-AI
pip install -r requirements.txt
mkdir -p artifacts
# Copy the four trained artifact files into ./artifacts/ (see below).
python server.py
```

By default, the app uses local Ollama at `http://localhost:11434` with the
`llama3.1` model. Start Ollama and pull that model before launching:

```bash
ollama pull llama3.1
```

To run with an API instead, configure the variables under
[Configuration and data](#configuration-and-data) before starting the server.
For example:

```bash
export LLM_MODE=api
export API_BASE_URL=https://api.openai.com/v1
export API_KEY=your-api-key
export API_MODEL=gpt-4o-mini
```

Open <http://localhost:5000> to use the web interface.

## Usage

The web interface provides the main voice interaction. The HTTP API can also
be used directly:

```bash
# Check that the server is running and see its active backends.
curl http://localhost:5000/api/health

# Send a WAV recording and (optionally) one or more image frames.
# The response is a server-sent event stream; -N disables curl buffering.
curl -N -X POST http://localhost:5000/api/interact \
  -F "audio=@sample.wav" \
  -F "frames=@frame.jpg" \
  -F "context=We are discussing a recent trip."
```

The interaction stream emits `transcript`, `text`, and `audio` events, followed
by `done` (or `error` if processing fails). Audio event data contains a
base64-encoded WAV chunk. The `frames` and `context` fields are optional.

## Configuration and data

Settings are read from environment variables by [`config.py`](config.py).
These commonly used options can be set in the shell or a `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_MODE` | `local` | Use `local` for Ollama or `api` for a remote compatible service |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.1` | Local model name |
| `API_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API endpoint |
| `API_KEY` | empty | API credential; keep it private |
| `API_MODEL` | `gpt-4o-mini` | Remote model name |
| `STT_BACKEND` | `whisper` | Speech-to-text backend |
| `WHISPER_MODEL` | `tiny.en` | Whisper model |
| `TTS_BACKEND` | `edge` | Speech output backend (`edge`, `kokoro`, or `xtts`) |
| `DEVICE` | `auto` | Inference device (`auto`, `cpu`, or `cuda`) |
| `HOST` / `PORT` | `0.0.0.0` / `5000` | Flask server bind address |

### Trained artifacts

Place the trained files in `./artifacts/`; they are not included in the
repository:

| File | Source | Configuration variable |
|---|---|---|
| `best_cavet_seed42.pth` | CAVET training notebook | `CAVET_WEIGHTS` |
| `audio_norm_stats.pt` | CAVET training notebook | `AUDIO_STATS` |
| `prosody_regressor.pth` | Prosody notebook | `PROSODY_WEIGHTS` |
| `prosody_scaler.pkl` | Prosody notebook | `PROSODY_SCALER` |

The feature-extraction settings in `config.py` must match those used to prepare
the trained features. In particular, keep the HuBERT model/layers and audio
normalization statistics consistent with training.

## Contributing and support

Report bugs or ask questions through the repository's
[GitHub Issues](https://github.com/pritamkr1/Conversational-AI/issues). When
reporting a bug, include steps to reproduce it, relevant logs, and your
environment details, but do not include API keys or other secrets.

Changes can be proposed as pull requests. Please describe the problem being
solved and include reproduction or verification steps where applicable.
