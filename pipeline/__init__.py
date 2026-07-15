"""
pipeline/__init__.py — builds all stages and exposes the streaming orchestrator.

converse_stream() is the real-time core: it consumes LLM tokens, buffers them
into sentences, and the moment a sentence completes it streams that sentence
through TTS — so the user hears chunk 1 while the LLM is still writing chunk 2.
"""
import re, queue, threading
from concurrent.futures import ThreadPoolExecutor
from .stt import build_stt
from .emotion import build_emotion
from .llm import build_llm
from .prosody import build_prosody
from .tts import build_tts

# sentence boundaries only — comma-splitting breaks Kokoro prosody
_SENT_END = re.compile(r"[.!?]\s|\n")


class Pipeline:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.stt     = build_stt(cfg)
        self.emotion = build_emotion(cfg, device)
        self.llm     = build_llm(cfg)
        self.prosody = build_prosody(cfg, device)
        self.tts     = build_tts(cfg)

    # ── stage 1: audio+frames -> emotion + transcript ───────────────────────
    def perceive(self, wav, frames):
        # run emotion and STT in parallel — both read the same wav, no dependency
        with ThreadPoolExecutor(max_workers=2) as ex:
            emo_f = ex.submit(self.emotion.predict, wav, frames)
            stt_f = ex.submit(self.stt.transcribe, wav)
        emo        = emo_f.result()
        transcript = stt_f.result()

        if not transcript or not transcript.strip():
            raise ValueError("No speech detected - please speak clearly")

        params = self.prosody.predict(emo.get("raw_audio"))
        return {"emotion": emo["emotion"], "conf": emo["conf"],
                "transcript": transcript, "tts_params": params}

    # ── stage 2: streaming reply -> sentence-chunked TTS ────────────────────
    def converse_stream(self, transcript, emotion, conf, tts_params, context="", pitch_std=20.0):
        """
        LLM and TTS run in parallel threads via a sentence queue.

        LLM thread  : generates tokens → accumulates sentences → puts in queue
        TTS thread  : consumes sentences from queue → synthesizes → puts audio in out_q
        Main thread : drains out_q and yields events

        This means LLM is never blocked waiting for TTS to finish a sentence.
        """
        sent_q = queue.Queue()   # sentences from LLM → TTS
        out_q  = queue.Queue()   # (kind, payload) events → caller

        def llm_worker():
            buf = ""
            try:
                for token in self.llm.generate_stream(transcript, emotion, conf, context, pitch_std):
                    buf += token
                    if _SENT_END.search(buf):
                        parts = _SENT_END.split(buf, maxsplit=1)
                        sentence = parts[0].strip()
                        buf = parts[1] if len(parts) > 1 else ""
                        if sentence:
                            sent_q.put(sentence)
                tail = buf.strip()
                if tail:
                    sent_q.put(tail)
            finally:
                sent_q.put(None)  # sentinel

        def tts_worker():
            try:
                while True:
                    sentence = sent_q.get()
                    if sentence is None:
                        break
                    out_q.put(("text", sentence))
                    for chunk in self.tts.synthesize_stream(sentence, emotion, tts_params):
                        out_q.put(("audio", chunk))
            finally:
                out_q.put(None)  # sentinel

        t_llm = threading.Thread(target=llm_worker, daemon=True)
        t_tts = threading.Thread(target=tts_worker, daemon=True)
        t_llm.start(); t_tts.start()

        while True:
            item = out_q.get()
            if item is None:
                break
            yield item

        t_llm.join(); t_tts.join()
