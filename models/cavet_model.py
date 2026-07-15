"""
cavet_model.py — CAVET architecture (importable for training AND inference)
============================================================================
This is the EXACT architecture used in cavet-full-pipeline.ipynb. Keep this
file in sync with the notebook — if you change the model there, change it here,
or saved .pth weights will fail to load.

Usage (inference):
    from cavet_model import CAVET
    model = CAVET(num_classes=6, feat_dim=512,
                  audio_layers=19, audio_dim=1024, video_dim=1408)
    model.load_state_dict(torch.load('best_cavet_seed42.pth', map_location='cpu'))
    model.eval()

NOTE on dims — these MUST match what you trained with:
    audio_layers=19, audio_dim=1024   (HuBERT-large layers 6-24)
    video_dim=1408                    (HSEmotion enet_b2 AffectNet features)
    feat_dim=512
If you trained with the ImageNet EfficientNet-B4 features instead, set
video_dim=1792.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAudioEncoder(nn.Module):
    def __init__(self, num_layers, hidden, feat_dim, drop=0.2):
        super().__init__()
        self.layer_w = nn.Parameter(torch.ones(num_layers))
        with torch.no_grad():
            self.layer_w.data = torch.linspace(0.5, 2.0, num_layers)
        self.proj = nn.Sequential(
            nn.Linear(hidden, feat_dim), nn.LayerNorm(feat_dim),
            nn.GELU(), nn.Dropout(drop))
        self.tsa  = nn.MultiheadAttention(feat_dim, num_heads=8,
                                          dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(feat_dim)
        self.drop = nn.Dropout(drop)
        self.pool = nn.Linear(feat_dim, 1)

    def forward(self, x):                            # [B, L, T, D]
        w = F.softmax(self.layer_w, dim=0)
        x = (x * w[None, :, None, None]).sum(1)      # [B, T, D]
        x = self.proj(x)
        sa, _ = self.tsa(x, x, x)
        x = self.norm(x + self.drop(sa))
        return (torch.softmax(self.pool(x), 1) * x).sum(1)   # [B, F]


class FeatureChannelAttention(nn.Module):
    def __init__(self, C, r=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(C, C // r, bias=False), nn.ReLU(),
            nn.Linear(C // r, C, bias=False), nn.Sigmoid())
    def forward(self, x): return x * self.fc(x.mean(1)).unsqueeze(1)


class BidirectionalCMA(nn.Module):
    def __init__(self, dim, heads=8, drop=0.2):
        super().__init__()
        self.v2a = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.a2v = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.gv  = nn.Sequential(nn.Linear(dim*2, dim), nn.Sigmoid())
        self.ga  = nn.Sequential(nn.Linear(dim*2, dim), nn.Sigmoid())
        self.nv  = nn.LayerNorm(dim); self.na = nn.LayerNorm(dim)
        self.d   = nn.Dropout(drop)
    def forward(self, vf, af):
        cv, _ = self.v2a(vf, af, af)
        vo    = self.nv(vf + self.d(self.gv(torch.cat([vf, cv], -1)) * cv))
        ca, _ = self.a2v(af, vf, vf)
        ao    = self.na(af + self.d(self.ga(torch.cat([af, ca], -1)) * ca))
        return vo, ao


class TemporalTransformer(nn.Module):
    def __init__(self, dim, num_layers=3, heads=8, drop=0.2, max_T=32):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_T, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim*4,
            dropout=drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=num_layers)
    def forward(self, x): return self.enc(x + self.pos[:, :x.size(1)])


class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.s = nn.Linear(dim, 1)
    def forward(self, x):
        return (torch.softmax(self.s(x), 1) * x).sum(1)


class EvidenceFusion(nn.Module):
    def __init__(self, feat_dim, num_classes, drop=0.3):
        super().__init__()
        self.audio_head = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(drop),
            nn.Linear(feat_dim, num_classes))
        self.video_head = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(drop),
            nn.Linear(feat_dim, num_classes))
        self.audio_unc  = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 1), nn.Softplus())
        self.video_unc  = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 1), nn.Softplus())
        self.multi_head = nn.Sequential(
            nn.Linear(feat_dim*2, feat_dim),
            nn.LayerNorm(feat_dim), nn.GELU(), nn.Dropout(drop),
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(), nn.Dropout(drop),
            nn.Linear(feat_dim // 2, num_classes))
    def forward(self, af, vf):
        an = F.normalize(af, -1, eps=1e-6)
        vn = F.normalize(vf, -1, eps=1e-6)
        la = self.audio_head(an); lv = self.video_head(vn)
        wa = 1.0 / (self.audio_unc(an) + 1e-3)
        wv = 1.0 / (self.video_unc(vn) + 1e-3)
        le = (wa/(wa+wv))*la + (wv/(wa+wv))*lv
        lm = self.multi_head(torch.cat([an, vn], dim=-1))
        return lm, la, lv, le


class PrototypeMemory(nn.Module):
    def __init__(self, num_classes, feat_dim, momentum=0.95):
        super().__init__()
        self.register_buffer('proto', torch.zeros(num_classes, feat_dim))
        self.register_buffer('init',  torch.zeros(num_classes, dtype=torch.bool))
        self.mom   = momentum
        self.scale = nn.Parameter(torch.tensor(10.0))
    @torch.no_grad()
    def update(self, features, labels):
        for c in labels.unique():
            mask  = labels == c
            new_c = F.normalize(features[mask].detach().mean(0), dim=0, eps=1e-6)
            if not self.init[c]:
                self.proto[c] = new_c; self.init[c] = True
            else:
                self.proto[c] = F.normalize(
                    self.mom*self.proto[c] + (1-self.mom)*new_c, dim=0, eps=1e-6)
    def logits(self, features):
        return torch.matmul(features, self.proto.T) * self.scale


class CAVET(nn.Module):
    """
    Cross-Attention Video-Emotion Transformer.

    Args (MUST match training config):
        num_classes  : 6 for CREMA-D
        feat_dim     : 512
        audio_layers : 19  (HuBERT-large layers kept)
        audio_dim    : 1024
        video_dim    : 1408 (HSEmotion enet_b2) or 1792 (EfficientNet-B4)
    """
    def __init__(self, num_classes, feat_dim=512,
                 audio_layers=19, audio_dim=1024, video_dim=1408):
        super().__init__()
        self.audio_enc  = TemporalAudioEncoder(audio_layers, audio_dim, feat_dim, drop=0.2)
        self.video_ca   = FeatureChannelAttention(video_dim, r=16)
        self.video_proj = nn.Sequential(
            nn.Linear(video_dim, feat_dim),
            nn.LayerNorm(feat_dim), nn.GELU(), nn.Dropout(0.2))
        self.cross1   = BidirectionalCMA(feat_dim, heads=8, drop=0.2)
        self.cross2   = BidirectionalCMA(feat_dim, heads=8, drop=0.2)
        self.temporal = TemporalTransformer(feat_dim, num_layers=3, heads=8, drop=0.2)
        self.pool     = AttentionPool(feat_dim)
        self.fusion   = EvidenceFusion(feat_dim, num_classes, drop=0.3)
        self.protomem = PrototypeMemory(num_classes, feat_dim * 2)
        self.feat_dim = feat_dim

    def forward(self, audio_feat, video_feat):
        af = self.audio_enc(audio_feat).unsqueeze(1)   # [B,1,F]
        vf = self.video_ca(video_feat)
        vf = self.video_proj(vf)                       # [B,16,F]
        vf, af = self.cross1(vf, af)
        vf, af = self.cross2(vf, af)
        vf = self.temporal(vf); vf = self.pool(vf)    # [B,F]
        af = af.squeeze(1)                             # [B,F]
        af = af.float(); vf = vf.float()
        fused_norm = F.normalize(torch.cat([af, vf], dim=-1), dim=-1, eps=1e-6)
        lm, la, lv, le = self.fusion(af, vf)
        return lm, la, lv, le, fused_norm



# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# ## Step 6 — CAVET Model  (v3: sequence-level audio-visual fusion)
# # Drop-in replacement for your existing Step 6 cell.
# # Interface unchanged:  forward(audio_feat[B,L,T,D], video_feat[B,SEQ_LEN,VIDEO_DIM])
# #                       returns  lm, la, lv, le, fused_norm
# # Key change vs v2:  audio is kept as a [B, AUDIO_T_DIM, F] sequence through BOTH
# #                    cross-attention blocks instead of being pooled to one token
# #                    BEFORE fusion. Video can now attend to audio temporal structure
# #                    and vice-versa. Pooling happens AFTER fusion, per modality.

# class TemporalAudioEncoder(nn.Module):
#     
#     def __init__(self, num_layers=AUDIO_LAYERS, hidden=AUDIO_DIM,
#                  feat_dim=FEAT_DIM, drop=0.2):
#         super().__init__()
#         self.layer_w = nn.Parameter(torch.ones(num_layers))
#         with torch.no_grad():
#             # bias init toward later (more semantic) HuBERT layers
#             self.layer_w.data = torch.linspace(0.5, 2.0, num_layers)
#         self.proj = nn.Sequential(
#             nn.Linear(hidden, feat_dim), nn.LayerNorm(feat_dim),
#             nn.GELU(), nn.Dropout(drop))
#         self.tsa  = nn.MultiheadAttention(feat_dim, num_heads=8,
#                                           dropout=drop, batch_first=True)
#         self.norm = nn.LayerNorm(feat_dim)
#         self.drop = nn.Dropout(drop)

#     def forward(self, x):
#         w = F.softmax(self.layer_w, dim=0)
#         x = (x * w[None, :, None, None]).sum(1)        # [B,T,D]
#         x = self.proj(x)                               # [B,T,F]
#         sa, _ = self.tsa(x, x, x)
#         x = self.norm(x + self.drop(sa))               # [B,T,F]  <-- sequence kept
#         return x


# class FeatureChannelAttention(nn.Module):
#     def __init__(self, C=VIDEO_DIM, r=16):
#         super().__init__()
#         self.fc = nn.Sequential(
#             nn.Linear(C, C // r, bias=False), nn.ReLU(),
#             nn.Linear(C // r, C, bias=False), nn.Sigmoid())
#     def forward(self, x):
#         return x * self.fc(x.mean(1)).unsqueeze(1)


# class BidirectionalCMA(nn.Module):
#     """Symmetric cross-attention; handles asymmetric sequence lengths."""
#     def __init__(self, dim, heads=8, drop=0.2):
#         super().__init__()
#         self.v2a = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
#         self.a2v = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
#         self.gv  = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
#         self.ga  = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
#         self.nv  = nn.LayerNorm(dim); self.na = nn.LayerNorm(dim)
#         self.d   = nn.Dropout(drop)
#     def forward(self, vf, af):
#         cv, _ = self.v2a(vf, af, af)                      # video queries audio
#         vo    = self.nv(vf + self.d(self.gv(torch.cat([vf, cv], -1)) * cv))
#         ca, _ = self.a2v(af, vf, vf)                      # audio queries video
#         ao    = self.na(af + self.d(self.ga(torch.cat([af, ca], -1)) * ca))
#         return vo, ao


# class TemporalTransformer(nn.Module):
#     def __init__(self, dim, num_layers=3, heads=8, drop=0.2, max_T=32):
#         super().__init__()
#         self.pos = nn.Parameter(torch.zeros(1, max_T, dim))
#         nn.init.trunc_normal_(self.pos, std=0.02)
#         enc = nn.TransformerEncoderLayer(
#             d_model=dim, nhead=heads, dim_feedforward=dim * 4,
#             dropout=drop, batch_first=True, norm_first=True)
#         self.enc = nn.TransformerEncoder(enc, num_layers=num_layers)
#     def forward(self, x):
#         return self.enc(x + self.pos[:, :x.size(1)])


# class AttentionPool(nn.Module):
#     def __init__(self, dim):
#         super().__init__(); self.s = nn.Linear(dim, 1)
#     def forward(self, x):
#         return (torch.softmax(self.s(x), 1) * x).sum(1)


# class EvidenceFusion(nn.Module):
#     def __init__(self, feat_dim, num_classes, drop=0.3):
#         super().__init__()
#         self.audio_head = nn.Sequential(
#             nn.LayerNorm(feat_dim), nn.Dropout(drop),
#             nn.Linear(feat_dim, num_classes))
#         self.video_head = nn.Sequential(
#             nn.LayerNorm(feat_dim), nn.Dropout(drop),
#             nn.Linear(feat_dim, num_classes))
#         self.audio_unc  = nn.Sequential(
#             nn.Linear(feat_dim, 128), nn.GELU(), nn.Dropout(drop),
#             nn.Linear(128, 1), nn.Softplus())
#         self.video_unc  = nn.Sequential(
#             nn.Linear(feat_dim, 128), nn.GELU(), nn.Dropout(drop),
#             nn.Linear(128, 1), nn.Softplus())
#         self.multi_head = nn.Sequential(
#             nn.Linear(feat_dim * 2, feat_dim),
#             nn.LayerNorm(feat_dim), nn.GELU(), nn.Dropout(drop),
#             nn.Linear(feat_dim, feat_dim // 2),
#             nn.GELU(), nn.Dropout(drop),
#             nn.Linear(feat_dim // 2, num_classes))
#     def forward(self, af, vf):
#         an = F.normalize(af, -1, eps=1e-6)
#         vn = F.normalize(vf, -1, eps=1e-6)
#         la = self.audio_head(an);  lv = self.video_head(vn)
#         wa = 1.0 / (self.audio_unc(an) + 1e-3)
#         wv = 1.0 / (self.video_unc(vn) + 1e-3)
#         le = (wa / (wa + wv)) * la + (wv / (wa + wv)) * lv
#         lm = self.multi_head(torch.cat([an, vn], dim=-1))
#         return lm, la, lv, le


# class PrototypeMemory(nn.Module):
#     def __init__(self, num_classes, feat_dim, momentum=PROTO_MOM):
#         super().__init__()
#         self.register_buffer('proto', torch.zeros(num_classes, feat_dim))
#         self.register_buffer('init',  torch.zeros(num_classes, dtype=torch.bool))
#         self.mom   = momentum
#         self.scale = nn.Parameter(torch.tensor(10.0))
#     @torch.no_grad()
#     def update(self, features, labels):
#         for c in labels.unique():
#             mask  = labels == c
#             new_c = F.normalize(features[mask].detach().mean(0), dim=0, eps=1e-6)
#             if not self.init[c]:
#                 self.proto[c] = new_c; self.init[c] = True
#             else:
#                 self.proto[c] = F.normalize(
#                     self.mom * self.proto[c] + (1 - self.mom) * new_c,
#                     dim=0, eps=1e-6)
#     def logits(self, features):
#         return torch.matmul(features, self.proto.T) * self.scale


# class CAVET(nn.Module):
#     def __init__(self, num_classes, feat_dim=FEAT_DIM):
#         super().__init__()
#         self.audio_enc  = TemporalAudioEncoder(feat_dim=feat_dim, drop=0.2)
#         self.video_ca   = FeatureChannelAttention(VIDEO_DIM, r=16)
#         self.video_proj = nn.Sequential(
#             nn.Linear(VIDEO_DIM, feat_dim),
#             nn.LayerNorm(feat_dim), nn.GELU(), nn.Dropout(0.2))
#         self.cross1   = BidirectionalCMA(feat_dim, heads=8, drop=0.2)
#         self.cross2   = BidirectionalCMA(feat_dim, heads=8, drop=0.2)
#         self.temporal = TemporalTransformer(feat_dim, num_layers=3, heads=8,
#                                             drop=0.2, max_T=SEQ_LEN)
#         self.pool_v   = AttentionPool(feat_dim)        # pool video AFTER fusion
#         self.pool_a   = AttentionPool(feat_dim)        # pool audio AFTER fusion
#         self.fusion   = EvidenceFusion(feat_dim, num_classes, drop=0.3)
#         self.protomem = PrototypeMemory(num_classes, feat_dim * 2)
#         self.feat_dim = feat_dim

#     def forward(self, audio_feat, video_feat):
#         af = self.audio_enc(audio_feat)                # [B, AUDIO_T_DIM, F]  (sequence)
#         vf = self.video_ca(video_feat)
#         vf = self.video_proj(vf)                       # [B, SEQ_LEN, F]
#         vf, af = self.cross1(vf, af)                   # both sequences now
#         vf, af = self.cross2(vf, af)
#         vf = self.temporal(vf)                         # temporal model on video
#         vf = self.pool_v(vf)                           # [B, F]
#         af = self.pool_a(af)                           # [B, F]

#         fused      = torch.cat([af, vf], dim=-1)       # [B, 2F]
#         fused_norm = F.normalize(fused, dim=-1, eps=1e-6)

#         lm, la, lv, le = self.fusion(af, vf)
#         return lm, la, lv, le, fused_norm

