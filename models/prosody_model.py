"""
prosody_model.py — ProsodicRegressor (importable for inference)
================================================================
Architecture matches your trained model (hidden=2048, mean+std time pooling).
The CRITICAL FIX vs the previous version is to_tts_params — the mapping had
mis-calibrated neutrals that produced speed=1.20 and pitch=+22Hz on an
average-of-the-dataset prediction, making every utterance sound rushed and
pitched up. Now neutral input maps to speed=1.0, pitch=0.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROSODY_FEATURES = ['f0_mean', 'f0_std', 'speaking_rate', 'energy_rms', 'duration_s']


class ProsodicRegressor(nn.Module):
    """Input [B, LAYERS, 2*DIM] (time mean+std pooled HuBERT) -> [B, 5]."""
    def __init__(self, num_layers=19, hidden=2048, mlp_dim=384, out_dim=5, drop=0.2):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(num_layers))
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, mlp_dim), nn.GELU(), nn.Dropout(drop),
            nn.Linear(mlp_dim, mlp_dim // 2), nn.GELU(), nn.Dropout(drop),
            nn.Linear(mlp_dim // 2, out_dim),
        )

    def forward(self, x):                          # [B, L, 2*D]
        w = F.softmax(self.layer_w, dim=0)
        x = (x * w[None, :, None]).sum(dim=1)
        return self.head(x)

    @torch.no_grad()
    def predict(self, audio_feat, scaler, device='cpu'):
        """audio_feat: [1, LAYERS, T, DIM] raw HuBERT features."""
        self.eval()
        af = audio_feat.squeeze(0)                                # [L, T, D]
        # per-layer z-score (matches the training-time normalisation)
        m = af.mean(dim=(1, 2), keepdim=True)
        s = af.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        af = (af - m) / s
        af_mean = af.mean(dim=1)
        af_std  = af.std(dim=1).clamp(min=1e-6)
        af = torch.cat([af_mean, af_std], dim=-1).unsqueeze(0).float().to(device)
        pred_norm = self(af).cpu().numpy()
        raw = scaler.inverse_transform(pred_norm)[0]
        return {k: float(v) for k, v in zip(PROSODY_FEATURES, raw)}


# CALIBRATED TTS-param mapping --------------------------------------------------
# NEUTRALS = CREMA-D dataset means (from your own R^2 report):
#   speaking_rate = 0.443 (voiced-frame ratio - NOT speech tempo)
#   f0_mean       = 188.7 Hz
#   energy_rms    = 0.041
# Average prediction now produces NO adjustment (speed=1.0, pitch=0).
PROSODY_NEUTRALS = {
    'speaking_rate': 0.44,
    'f0_mean':       188.0,
    'energy_rms':    0.041,
}

def to_tts_params(p, neutrals=None,
                  speed_range=(0.92, 1.10),
                  pitch_range=(-3.0, 3.0),
                  energy_range=(0.80, 1.25)):
    """
    Predicted prosody  ->  small, perceptually-natural TTS adjustments.

    Mapping:
      neutral input  -> speed 1.0,  pitch 0,   energy 1.0
      faster speech  -> +5-10%      slightly higher pitch
      slower speech  -> -5-10%      slightly lower pitch
    """
    n = neutrals or PROSODY_NEUTRALS

    rate_ratio = p['speaking_rate'] / max(n['speaking_rate'], 1e-6)
    speed = float(np.clip(0.7 + 0.3 * rate_ratio, *speed_range))

    pitch_shift = float(np.clip(
        12 * np.log2(max(p['f0_mean'], 50) / n['f0_mean']),
        *pitch_range))

    energy_scale = float(np.clip(
        p['energy_rms'] / max(n['energy_rms'], 1e-6),
        *energy_range))

    return {'speed': speed,
            'pitch_shift': pitch_shift,
            'pitch_std': p['f0_std'],            # passed through (Edge TTS ignores it)
            'energy_scale': energy_scale}