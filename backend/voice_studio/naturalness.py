"""自然さの自動推定（UTMOS22 strong、東大 猿渡・小山研、MIT）。

人の評価の代わりではない。抑揚の不自然さやアクセントの誤りはほとんど見分けられず、本人の好みとも
一致しなかった（TEST_RESULTS.md）。雑音や声の崩れで大きく悪化した候補を落とすためだけに使う。
"""
from __future__ import annotations

import re

import numpy as np

from .paths import MODELS

UTMOS = MODELS / "utmos22" / "utmos22_strong_step7459_v1.pt"
_RENAMES = [
    (r"^feature_extractor\.conv_layers\.0\.2\.", "feature_extractor.conv_layers.0.layer_norm."),
    (r"^feature_extractor\.conv_layers\.(\d)\.0\.", r"feature_extractor.conv_layers.\1.conv."),
    (r"^post_extract_proj\.", "feature_projection.projection."),
    (r"^layer_norm\.", "feature_projection.layer_norm."),
    (r"^encoder\.pos_conv\.0\.bias", "encoder.pos_conv_embed.conv.bias"),
    (r"^encoder\.pos_conv\.0\.weight_g", "encoder.pos_conv_embed.conv.parametrizations.weight.original0"),
    (r"^encoder\.pos_conv\.0\.weight_v", "encoder.pos_conv_embed.conv.parametrizations.weight.original1"),
    (r"\.self_attn\.", ".attention."), (r"\.self_attn_layer_norm\.", ".layer_norm."),
    (r"\.fc1\.", ".feed_forward.intermediate_dense."), (r"\.fc2\.", ".feed_forward.output_dense."),
    (r"^mask_emb$", "masked_spec_embed"),
]


def _encoder(state: dict):
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    renamed = {}
    for key, value in state.items():
        if key.startswith(("quantizer", "project_q", "final_proj")):
            continue
        for pattern, target in _RENAMES:
            key = re.sub(pattern, target, key)
        renamed[key] = value.float()
    model = Wav2Vec2Model(Wav2Vec2Config())
    missing, unexpected = model.load_state_dict(renamed, strict=False)
    if unexpected or [k for k in missing if k != "masked_spec_embed"]:
        raise RuntimeError(f"評価モデルの重みの形が想定と違います: {missing[:3]} {unexpected[:3]}")
    return model


class Overall:
    """UTMOS22 strong。1～5の推定値。"""

    def __init__(self, device: str = "cpu"):
        import torch
        from torch import nn

        state = torch.load(UTMOS, map_location="cpu", weights_only=True)
        self.device = device
        self.encoder = _encoder({k[9:]: v for k, v in state.items() if k.startswith("wav2vec2.")}).eval().to(device)
        self.rnn = nn.LSTM(1024, 512, batch_first=True, bidirectional=True)
        self.rnn.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("blstm.")})
        self.head = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Linear(2048, 1))
        self.head.load_state_dict({k[11:]: v for k, v in state.items() if k.startswith("projection.")})
        self.rnn, self.head = self.rnn.eval().to(device), self.head.eval().to(device)
        self.extra = torch.cat([state["domain_emb"], state["judge_emb"]], dim=1).to(device)

    def score(self, audio: np.ndarray) -> float:
        """audioは16kHz。"""
        import torch

        with torch.no_grad():
            hidden = self.encoder(torch.from_numpy(audio)[None].to(self.device)).last_hidden_state
            joined = torch.cat([hidden, self.extra[:, None].expand(1, hidden.shape[1], -1)], dim=2)
            return float(self.head(self.rnn(joined)[0]).mean()) * 2 + 3
