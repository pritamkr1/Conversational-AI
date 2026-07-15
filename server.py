"""
server.py — Resonance Flask server.

Endpoints:
  GET  /              web UI
  GET  /api/health    active backends + device
  POST /api/interact  multipart: audio + frames[] + context
                      SSE: transcript → text → audio → emotion → done
"""
import io, base64, json, wave, threading
import numpy as np
import torch
from flask import Flask, request, Response, render_template, jsonify

from config import cfg
from pipeline import Pipeline

# emotion cache — /api/interact starts LLM immediately using last turn's emotion
# while HuBERT runs in the background for the current turn
_emo_lock = threading.Lock()
LAST_EMOTION = {
    "emotion":    "neutral",
    "conf":       0.5,
    "tts_params": {"speed": 1.0, "pitch_shift": 0.0, "pitch_std": 20.0, "energy_scale": 1.0}
}


def _resolve_device():
    if cfg.DEVICE == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(cfg.DEVICE)


app = Flask(__name__)
DEVICE = _resolve_device()
PIPE = None


def get_pipe():
    global PIPE
    if PIPE is None:
        PIPE = Pipeline(cfg, DEVICE)
    return PIPE


# ── audio helpers ────────────────────────────────────────────────────────────

def _pcm16_wav_b64(audio_f32, sr):
    pcm = np.clip(audio_f32, -1, 1)
    pcm = (pcm * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _read_audio(file_storage):
    import soundfile as sf, librosa
    data, sr = sf.read(io.BytesIO(file_storage.read()), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    return data.astype(np.float32)


def _read_frames(files):
    import cv2
    frames = []
    for f in files:
        arr = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames


def _apply_prosody(audio: np.ndarray, params: dict, sr: int) -> np.ndarray:
    """Apply pitch shift and energy scale to synthesised audio."""
    if not params:
        return audio
    pitch = float(params.get("pitch_shift", 0.0))
    energy = float(params.get("energy_scale", 1.0))
    if abs(pitch) > 0.3:
        import librosa
        audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=pitch)
    audio = audio * np.clip(energy, 0.5, 2.0)
    return np.clip(audio, -1.0, 1.0)


def _check_audio(wav):
    if len(wav) < 3200:
        return "audio too short — speak for at least 0.2 s"
    if np.mean(np.abs(wav)) < 0.008:
        return "audio too quiet — no speech detected"
    cs = 1600
    chunks = [np.mean(np.abs(wav[i:i+cs])) for i in range(0, len(wav), cs)]
    if chunks and sum(1 for c in chunks if c > 0.003) < len(chunks) * 0.3:
        return "mostly silence — please speak more clearly"
    return None


# ── routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "ok": True, "device": str(DEVICE),
        "stt": cfg.STT_BACKEND, "llm_mode": cfg.LLM_MODE,
        "tts": cfg.TTS_BACKEND,
        "llm_model": cfg.OLLAMA_MODEL if cfg.LLM_MODE == "local" else cfg.API_MODEL
    })


@app.route("/api/interact", methods=["POST"])
def interact():
    try:
        if "audio" not in request.files:
            return jsonify({"error": "no audio"}), 400
        wav = _read_audio(request.files["audio"])
        err = _check_audio(wav)
        if err:
            return jsonify({"error": err}), 400
        frames      = _read_frames(request.files.getlist("frames"))
        context     = request.form.get("context", "")
        use_prosody = request.form.get("use_prosody", "1") == "1"
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    pipe = get_pipe()

    def event_stream():
        # ── emotion detection runs in background ─────────────────────────────
        emo_result, emo_done = {}, threading.Event()

        def run_emotion():
            try:
                emo_result.update(pipe.emotion.predict(wav, frames))
            except Exception:
                pass
            finally:
                emo_done.set()

        threading.Thread(target=run_emotion, daemon=True).start()

        # ── Whisper transcription ─────────────────────────────────────────────
        try:
            transcript = pipe.stt.transcribe(wav)
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
            return

        if not transcript or not transcript.strip():
            yield f"event: error\ndata: {json.dumps({'error': 'no speech detected'})}\n\n"
            return

        # use cached emotion from last turn — no HuBERT wait
        with _emo_lock:
            emotion    = LAST_EMOTION["emotion"]
            conf       = LAST_EMOTION["conf"]
            tts_params = LAST_EMOTION["tts_params"]  # speed always from regressor
            pitch_std  = tts_params.get("pitch_std", 20.0)

        yield f"event: transcript\ndata: {json.dumps({'transcript': transcript, 'emotion': emotion, 'conf': conf})}\n\n"

        # ── LLM + TTS streaming ───────────────────────────────────────────────
        MIN_SAMPLES = int(0.3 * pipe.tts.sample_rate)
        audio_buf, buf_len = [], 0

        def flush():
            nonlocal audio_buf, buf_len
            if audio_buf:
                combined = np.concatenate(audio_buf)
                if use_prosody:
                    combined = _apply_prosody(combined, tts_params, pipe.tts.sample_rate)
                ev = f"event: audio\ndata: {json.dumps({'chunk': _pcm16_wav_b64(combined, pipe.tts.sample_rate)})}\n\n"
                audio_buf, buf_len = [], 0
                return ev
            return None

        try:
            _ps = pitch_std if use_prosody else 20.0
            for kind, payload in pipe.converse_stream(transcript, emotion, conf, tts_params, context, _ps):
                if kind == "text":
                    ev = flush()
                    if ev: yield ev
                    yield f"event: text\ndata: {json.dumps({'text': payload})}\n\n"
                else:
                    audio_buf.append(payload)
                    buf_len += len(payload)
                    if buf_len >= MIN_SAMPLES:
                        ev = flush()
                        if ev: yield ev
            ev = flush()
            if ev: yield ev
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
            return

        # ── update emotion cache for next turn ────────────────────────────────
        if emo_done.is_set() and emo_result:
            tts_p = pipe.prosody.predict(emo_result.get("raw_audio"))
            with _emo_lock:
                LAST_EMOTION.update({
                    "emotion":    emo_result["emotion"],
                    "conf":       emo_result["conf"],
                    "tts_params": tts_p
                })
            yield f"event: emotion\ndata: {json.dumps({'emotion': emo_result['emotion'], 'conf': emo_result['conf']})}\n\n"
        else:
            def _cache_emotion():
                emo_done.wait(timeout=120)
                if emo_result:
                    tts_p = pipe.prosody.predict(emo_result.get("raw_audio"))
                    with _emo_lock:
                        LAST_EMOTION.update({
                            "emotion":    emo_result["emotion"],
                            "conf":       emo_result["conf"],
                            "tts_params": tts_p
                        })
            threading.Thread(target=_cache_emotion, daemon=True).start()

        yield "event: done\ndata: {}\n\n"

    return Response(event_stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    app.run(host=cfg.HOST, port=cfg.PORT, threaded=True)
