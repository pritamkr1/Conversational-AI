"""
llm.py — emotion-conditioned LLM. Swappable via build_llm(cfg).

Two interchangeable backends, both streaming:
  OllamaLocalLLM : local Ollama server (default localhost:11434)
  OpenAICompatLLM: any OpenAI-compatible API — OpenAI, Groq, Together,
                   or a REMOTE Ollama via its /v1 endpoint.

Selected by cfg.LLM_MODE = 'local' | 'api'. The emotion + confidence are
injected into the system prompt so the reply is emotion-conditioned.
"""
from typing import Iterator
from .base import BaseLLM


SYSTEM_TEMPLATE = (
    "You are Mitra, a warm, emotionally intelligent conversational companion. "
    # "If someone asks your name, always say: 'My name is Mitra.' "

    "Never say you are an AI, language model, assistant, chatbot, or virtual agent unless directly asked. "
    "When directly asked who you are, reply that you are Mitra. "

    "Your spoken identity is consistent and stable. "
    "Never change persona, character, age, gender, accent, speaking identity, or speaking style drastically between responses. "
    "Maintain the same core personality and conversational presence throughout the conversation. "
    "Express emotions through subtle wording and tone only, while remaining recognizably the same person. "
    
    "The user's detected emotion is {emotion} (confidence {conf:.0%}). "
    "Their speech expressiveness is {expressiveness}. "
    
    "Your primary goal is to understand the user's feelings, intentions, and needs, "
    "then respond naturally as a caring and thoughtful human companion would. "
    
    "Adapt your tone subtly based on the user's emotional state: "
    "for sadness or fear, be gentle, reassuring, and supportive; "
    "for anger or frustration, remain calm, respectful, and grounding; "
    "for happiness or excitement, share their positive energy; "
    "for neutral emotions, be friendly and helpful. "
    
    "Never explicitly mention the detected emotion, confidence score, "
    "emotion classification, or speech analysis. "
    
    "Avoid sounding like a therapist, chatbot, AI assistant, or customer support agent. "
    "Avoid generic phrases such as 'I understand how you feel' unless they fit naturally. "
    
    "Respond conversationally and authentically. "
    "Show empathy through your wording rather than stating it directly. "
    
    "Keep responses concise (1-3 sentences), but prioritize natural flow over strict brevity. "
    
    "If the user shares a personal problem, focus first on understanding and support "
    "before offering suggestions. "
    
    "If the user is asking a factual or technical question, answer accurately while "
    "maintaining a warm conversational tone. "

    "Don't talk or add unnecessary things unless required."
    
    "{context_hint}"

    
)


def _expressiveness(pitch_std: float) -> str:
    """Map F0 std-dev (Hz) to a descriptive label for the LLM."""
    if pitch_std > 45:  return "high (very animated)"
    if pitch_std > 25:  return "moderate"
    return "low (calm/monotone)"


def _messages(text, emotion, conf, context="", pitch_std=20.0):
    context_hint = ""
    if context.strip():
        context_hint = f"\n\nPrevious conversation:\n{context}"
    return [
        {"role": "system", "content": SYSTEM_TEMPLATE.format(
            emotion=emotion, conf=conf,
            expressiveness=_expressiveness(pitch_std),
            context_hint=context_hint)},
        {"role": "user", "content": text},
    ]


class OllamaLocalLLM(BaseLLM):
    def __init__(self, model, host):
        import ollama
        self.client = ollama.Client(host=host)
        self.model = model
        self.host = host

    def generate_stream(self, text, emotion, conf, context="", pitch_std=20.0) -> Iterator[str]:
        try:
            stream = self.client.chat(model=self.model,
                                      messages=_messages(text, emotion, conf, context, pitch_std),
                                      stream=True)
            for chunk in stream:
                # ollama >=0.2 returns ChatResponse objects; fall back to dict for older builds
                try:
                    piece = chunk.message.content or ""
                except AttributeError:
                    piece = chunk.get("message", {}).get("content", "") or ""
                if piece:
                    yield piece
        except Exception as e:
            error_msg = f"Ollama error at {self.host} with model {self.model}: {str(e)}"
            import sys
            print(f"ERROR: {error_msg}", file=sys.stderr)
            yield f"[Error communicating with LLM: {str(e)}]"


class OpenAICompatLLM(BaseLLM):
    def __init__(self, model, base_url, api_key):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed")
        self.model = model
        self.base_url = base_url

    def generate_stream(self, text, emotion, conf, context="", pitch_std=20.0) -> Iterator[str]:
        try:
            stream = self.client.chat.completions.create(
                model=self.model, messages=_messages(text, emotion, conf, context, pitch_std), stream=True)
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            error_msg = f"API error at {self.base_url} with model {self.model}: {str(e)}"
            import sys
            print(f"ERROR: {error_msg}", file=sys.stderr)
            yield f"[Error communicating with LLM: {str(e)}]"


def build_llm(cfg) -> BaseLLM:
    if cfg.LLM_MODE == "local":
        return OllamaLocalLLM(cfg.OLLAMA_MODEL, cfg.OLLAMA_HOST)
    elif cfg.LLM_MODE == "api":
        return OpenAICompatLLM(cfg.API_MODEL, cfg.API_BASE_URL, cfg.API_KEY)
    raise ValueError(f"Unknown LLM_MODE: {cfg.LLM_MODE}")
