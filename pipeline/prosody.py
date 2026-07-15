"""
prosody.py — learned prosody params from audio. Swappable via build_prosody(cfg).
Reuses the raw HuBERT features produced by the emotion stage (no 2nd pass).
"""
import torch
import joblib
from .base import BaseProsody
from models.prosody_model import ProsodicRegressor, to_tts_params


class LearnedProsody(BaseProsody):
    def __init__(self, cfg, device):
        self.device = device
        lo, hi = cfg.HUBERT_LAYERS
        self.model = ProsodicRegressor(num_layers=hi - lo, hidden=cfg.AUDIO_DIM * 2).to(device)
        self.model.load_state_dict(torch.load(cfg.PROSODY_WEIGHTS, map_location=device))
        self.model.eval()
        self.scaler = joblib.load(cfg.PROSODY_SCALER)
       
        
    def predict(self, raw_audio) -> dict:
        if raw_audio is None:
            return {"speed": 1.0, "pitch_shift": 0.0, "pitch_std": 20.0, "energy_scale": 1.0}
        feats = self.model.predict(raw_audio, self.scaler, device=self.device)
        tts_params = to_tts_params(feats)
        print(f"[prosody] {tts_params}", flush=True)
        return tts_params


class NeutralProsody(BaseProsody):
    """Fallback when no prosody model is available."""
    def predict(self, raw_audio) -> dict:
        return {"speed": 1.0, "pitch_shift": 0.0, "pitch_std": 20.0, "energy_scale": 1.0}


def build_prosody(cfg, device) -> BaseProsody:
    import os, sys
    if os.path.exists(cfg.PROSODY_WEIGHTS) and os.path.exists(cfg.PROSODY_SCALER):
        try:
            return LearnedProsody(cfg, device)
        except Exception as e:
            print(f"WARNING: prosody model failed to load ({e}), using neutral prosody", file=sys.stderr)
    return NeutralProsody()
