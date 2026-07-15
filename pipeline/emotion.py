"""
emotion.py — CAVET emotion detector. Swappable via build_emotion(cfg).

Replicates training preprocessing EXACTLY:
  audio : HuBERT-large layers 6-24 -> global-norm (audio_norm_stats) -> pool 32
  video : MediaPipe face crop -> HSEmotion AffectNet features [16, D]
Returns the raw (pre-norm) audio too, so the prosody stage can reuse it
without a second HuBERT pass.
"""
import os, urllib.request
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp

from .base import BaseEmotion
from models.cavet_model import CAVET


def _build_face_detector(path="blaze_face_short_range.tflite"):
    if not os.path.exists(path):
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/1/blaze_face_short_range.tflite", path)
    BO  = mp.tasks.BaseOptions
    FD  = mp.tasks.vision.FaceDetector
    FDO = mp.tasks.vision.FaceDetectorOptions
    RM  = mp.tasks.vision.RunningMode
    return FD.create_from_options(FDO(
        base_options=BO(model_asset_path=path),
        running_mode=RM.IMAGE, min_detection_confidence=0.3))


def _face_crop(frame_rgb, det, margin=0.25):
    h, w = frame_rgb.shape[:2]
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb))
    if res.detections:
        bb = res.detections[0].bounding_box
        x1 = max(0, int(bb.origin_x - margin*bb.width))
        y1 = max(0, int(bb.origin_y - margin*bb.height))
        x2 = min(w, int(bb.origin_x + bb.width *(1+margin)))
        y2 = min(h, int(bb.origin_y + bb.height*(1+margin)))
        crop = frame_rgb[y1:y2, x1:x2]
        if crop.size:
            return crop
    return frame_rgb


class CAVETEmotion(BaseEmotion):
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        lo, hi = cfg.HUBERT_LAYERS
        self.keep_layers = list(range(lo, hi))

        # audio: HuBERT
        from transformers import HubertModel
        self.hubert = HubertModel.from_pretrained(cfg.HUBERT_MODEL).eval()

        # audio norm stats (from training)
        stats = torch.load(cfg.AUDIO_STATS, map_location="cpu")
        self.audio_mean, self.audio_std = stats["mean"], stats["std"]

        # video: HSEmotion (timm<1.0 must be installed)
        _orig = torch.load
        # force map_location so GPU-saved HSEmotion weights load on CPU machines
        torch.load = lambda *a, **k: _orig(*a, **{"map_location": str(device), "weights_only": False, **k})
        try:
            from hsemotion.facial_emotions import HSEmotionRecognizer
            self.fer = HSEmotionRecognizer(model_name=cfg.HSEMOTION_MODEL,
                                           device=str(device))
        finally:
            torch.load = _orig
        self.video_dim = int(np.asarray(
            self.fer.extract_features(np.zeros((224,224,3), np.uint8))).shape[-1])

        self.detector = _build_face_detector()

        # CAVET
        self.model = CAVET(num_classes=len(cfg.EMOTIONS), feat_dim=cfg.FEAT_DIM,
                           audio_layers=len(self.keep_layers),
                           audio_dim=cfg.AUDIO_DIM, video_dim=self.video_dim).to(device)
        sd = torch.load(cfg.CAVET_WEIGHTS, map_location=device)
        # checkpoint saved via SWA/DataParallel — strip 'module.' prefix and n_averaged
        if any(k.startswith("module.") for k in sd):
            sd = {k[len("module."):]: v for k, v in sd.items() if k != "n_averaged"}
        self.model.load_state_dict(sd)
        self.model.eval()

    def _audio_raw(self, wav):
        wav = wav[:3 * 16000]
        wt = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out = self.hubert(wt, output_hidden_states=True)
            hidden = torch.stack([out.hidden_states[i] for i in self.keep_layers], 1)
        return hidden.float()                       # [1, L, T, 1024]

    def _audio_for_cavet(self, raw):
        af = raw.squeeze(0)
        af = (af - self.audio_mean) / self.audio_std
        af = F.adaptive_avg_pool1d(af.permute(0,2,1), self.cfg.AUDIO_T_DIM).permute(0,2,1)
        return af.unsqueeze(0)

    def _video(self, frames):
        feats = []
        for fr in frames[-self.cfg.NUM_FRAMES:]:
            f = np.asarray(self.fer.extract_features(_face_crop(fr, self.detector)),
                           dtype=np.float32).ravel()
            feats.append(torch.from_numpy(f))
        if not feats:
            return torch.zeros(1, self.cfg.NUM_FRAMES, self.video_dim)
        while len(feats) < self.cfg.NUM_FRAMES:
            feats.append(torch.zeros_like(feats[0]))
        return torch.stack(feats[:self.cfg.NUM_FRAMES]).unsqueeze(0)

    def predict(self, wav: np.ndarray, frames: list) -> dict:
        raw = self._audio_raw(wav)
        af  = self._audio_for_cavet(raw).to(self.device)
        vf  = self._video(frames).to(self.device)
        with torch.no_grad():
            lm, _, _, _, _ = self.model(af, vf)
        p = torch.softmax(lm, -1)[0]
        i = int(p.argmax())
        return {"emotion": self.cfg.EMOTIONS[i],
                "conf": float(p[i]),
                "raw_audio": raw}


def build_emotion(cfg, device) -> BaseEmotion:
    return CAVETEmotion(cfg, device)
