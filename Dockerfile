FROM python:3.10-slim

# System deps: espeak-ng (kokoro), ffmpeg/libsndfile (audio), libgl (opencv)
RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng ffmpeg libsndfile1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Artifacts mount at /app/artifacts (CAVET weights, audio stats, prosody model)
ENV CAVET_WEIGHTS=artifacts/best_cavet_seed42.pth \
    AUDIO_STATS=artifacts/audio_norm_stats.pt \
    PROSODY_WEIGHTS=artifacts/prosody_regressor.pth \
    PROSODY_SCALER=artifacts/prosody_scaler.pkl \
    LLM_MODE=local \
    OLLAMA_HOST=http://host.docker.internal:11434 \
    PORT=5000

EXPOSE 5000

# gunicorn with 1 worker + threads (models are heavy; SSE needs threads).
# --timeout 0 so long streaming responses aren't killed.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", \
     "--threads", "8", "--timeout", "0", "server:app"]
