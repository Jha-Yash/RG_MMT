"""
Re-implementation of the base paper:

  F. Safavi, V. R. Venkannagari, D. Parikh, R. K. Vinjamuri,
  "Deep Fusion of Neurophysiological and Facial Features for Enhanced Emotion Detection,"
  IEEE Access, vol. 13, pp. 67434-67445, 2025. doi:10.1109/ACCESS.2025.3555934

Details taken from the paper (Sec. IV-V):
  * 1-s samples. EEG input (40, 128): 32 EEG + 8 peripheral channels at 128 Hz,
    3-s baseline subtracted. Permuted to (128, 40): time steps are 'words',
    channels are the 'embedding'. Linear projection, NO positional encoding,
    2 encoder layers, 6 heads, dropout 0.1, ReLU. Flatten -> linear -> 64 features.
  * Face input (5, 3, 64, 64): 5 frames per second, landmark-cropped 64x64.
    4-layer CNN (3x3 conv + ReLU + 2x2 max-pool for the first three; last conv 3x3
    stride 3, padding 1) -> (768, 2, 2) = 3072 -> LSTM(hidden 128) -> FC -> 16 features.
  * Fusion: concatenation (64 + 16) -> MLP -> sigmoid (BCE, threshold 0.5).
  * Adam, lr 1e-3, batch 64, 10 epochs.

Where the paper is silent we choose and document:
  * d_model = 48 (must be divisible by the 6 heads). Paper does not state it.
  * Convs 1-3 are unpadded; with 64x64 input this is the only way the stated
    final shape (768, 2, 2) comes out, so we infer it.
  * Their face CNN was pre-trained on AFEW-VA; those weights are not public, so we
    train it from scratch (stated as a deviation in the report).
  * For 4-class tasks the sigmoid/BCE head becomes softmax/CE (same thing for 2 classes).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EEGTransformer(nn.Module):
    def __init__(self, n_ch: int = 40, n_t: int = 128, d: int = 48, heads: int = 6,
                 layers: int = 2, out_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_ch, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="relu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(n_t * d, out_dim)

    def forward(self, x):                      # x: (B, C, 128)
        h = self.enc(self.proj(x.transpose(1, 2)))
        return self.out(h.flatten(1))


class FaceCNNLSTM(nn.Module):
    def __init__(self, out_dim: int = 16, hidden: int = 128):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3), nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.cnn = nn.Sequential(block(3, 64), block(64, 128), block(128, 256),
                                 nn.Conv2d(256, 768, 3, stride=3, padding=1), nn.ReLU(inplace=True))
        self.lstm = nn.LSTM(768 * 2 * 2, hidden, batch_first=True)
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, x):                      # x: (B, 5, 3, 64, 64) float in [0,1]
        B, T = x.shape[:2]
        f = self.cnn(x.flatten(0, 1)).flatten(1).view(B, T, -1)
        _, (h, _) = self.lstm(f)
        return self.out(h[-1])


class SafaviFusion(nn.Module):
    def __init__(self, n_classes: int = 2, n_ch: int = 40, use_eeg: bool = True, use_face: bool = True):
        super().__init__()
        self.use_eeg, self.use_face = use_eeg, use_face
        self.eeg = EEGTransformer(n_ch=n_ch)
        self.face = FaceCNNLSTM()
        d_in = 64 * use_eeg + 16 * use_face
        self.cls = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, n_classes))

    def forward(self, eeg, face):
        feats = []
        if self.use_eeg:
            feats.append(self.eeg(eeg))
        if self.use_face:
            feats.append(self.face(face))
        return self.cls(torch.cat(feats, -1))
