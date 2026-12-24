"""Inference for the Large temporal head with calibrated clip probabilities."""
from __future__ import annotations

from collections.abc import Sequence
import json
import os

import torch
from torch import nn

DEFAULT_BACKBONE = "google/siglip2-so400m-patch14-384"


class NotSoSafetyVideoMIL(nn.Module):
    """Lightweight sliding-window temporal MIL head over image model frame embeddings + logits."""

    def __init__(
        self,
        *,
        feature_dim: int,
        labels: Sequence[str],
        hidden_dim: int | None = None,
        num_layers: int = 2,
        num_heads: int | None = None,
        window_size: int = 16,
        window_stride: int = 8,
        dropout: float = 0.1,
        stage1_backbone: str = DEFAULT_BACKBONE,
        use_logit_context: bool = False,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.labels = list(labels)
        self.hidden_dim = int(hidden_dim if hidden_dim is not None else (384 if feature_dim >= 1024 else 256))
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads if num_heads is not None else (6 if self.hidden_dim >= 384 else 4))
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(f"hidden_dim={self.hidden_dim} must be divisible by num_heads={self.num_heads}")
        self.window_size = max(1, int(window_size))
        self.window_stride = max(1, int(window_stride))
        self.dropout_p = float(dropout)
        self.stage1_backbone = str(stage1_backbone)
        self.use_logit_context = bool(use_logit_context)
        n_labels = len(self.labels)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, self.hidden_dim),
        )
        if self.use_logit_context:
            self.attn_s1_weight = nn.Parameter(torch.ones(n_labels))
        else:
            self.attn_s1_weight = None
        self.pos_embed = nn.Parameter(torch.empty(1, self.window_size, self.hidden_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.dt_proj = nn.Sequential(
            nn.Linear(2, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.motion_dw = nn.Conv1d(
            self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1, groups=self.hidden_dim
        )
        self.motion_act = nn.GELU()
        self.motion_pw = nn.Linear(self.hidden_dim, self.hidden_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=self.hidden_dim * 2,
            dropout=self.dropout_p,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=self.num_layers, enable_nested_tensor=False)

        attn_dim = max(64, self.hidden_dim // 2)
        self.attn_v = nn.Linear(self.hidden_dim, attn_dim)
        self.attn_u = nn.Linear(self.hidden_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, n_labels)

        self.mil_weight = nn.Parameter(torch.empty(n_labels, self.hidden_dim))
        nn.init.normal_(self.mil_weight, std=0.01)
        self.mil_bias = nn.Parameter(torch.zeros(n_labels))
        # Zero-initialized residual gate guarantees exact image model identity at step 0.
        self.res_scale = nn.Parameter(torch.zeros(n_labels))

        self.register_buffer("temperature", torch.ones(n_labels, dtype=torch.float32))

    def _window_starts(self, seq_len: int) -> list[int]:
        if seq_len <= self.window_size:
            return [0]
        starts = list(range(0, seq_len - self.window_size + 1, self.window_stride))
        tail = seq_len - self.window_size
        if not starts or starts[-1] != tail:
            starts.append(tail)
        return starts

    def _forward_window(
        self,
        emb: torch.Tensor,
        s1_logits: torch.Tensor,
        dt: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # emb: [W, Tw, D], s1_logits: [W, Tw, L], dt: [W, Tw], mask: [W, Tw] bool
        tw = emb.shape[1]
        neg_inf = -1e4
        base_logit = s1_logits.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values

        h = self.in_proj(emb) + self.pos_embed[:, :tw, :]
        dt_clamped = dt.clamp(min=0.0)
        dt_feat = torch.stack([torch.log1p(dt_clamped), dt_clamped.clamp(max=10.0) / 10.0], dim=-1)
        h = h + self.dt_proj(dt_feat)

        if tw > 1:
            diff = torch.zeros_like(h)
            prev_valid = (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1).to(h.dtype)
            diff[:, 1:] = (h[:, 1:] - h[:, :-1]) * prev_valid
        else:
            diff = torch.zeros_like(h)
        mot = self.motion_pw(self.motion_act(self.motion_dw(diff.transpose(1, 2)).transpose(1, 2)))
        h = h + mot

        h = self.encoder(h, src_key_padding_mask=~mask)
        a_logits = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h)))
        if self.attn_s1_weight is not None:
            a_logits = a_logits + self.attn_s1_weight.view(1, 1, -1) * s1_logits.to(a_logits.dtype)
        a_logits = a_logits.masked_fill(~mask.unsqueeze(-1), neg_inf)
        attn = torch.softmax(a_logits, dim=1)
        ctx = torch.einsum("wtl,wth->wlh", attn, h)
        delta = (ctx * self.mil_weight.unsqueeze(0)).sum(dim=-1) + self.mil_bias.unsqueeze(0)
        # Gate temporal delta to 0 when only 1 valid frame is present (exact image model identity for T=1).
        valid_count = mask.to(emb.dtype).sum(dim=1, keepdim=True)
        multi_gate = (valid_count > 1.5).to(emb.dtype)
        return base_logit + multi_gate * self.res_scale.unsqueeze(0) * delta

    def forward(
        self,
        embeddings: torch.Tensor,
        stage1_logits: torch.Tensor,
        dt: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute video-level calibrated-input logits [B, L] from [B, T, D] sequences."""
        bsz, seq_len, _ = embeddings.shape
        device = embeddings.device
        dtype = embeddings.dtype
        if dt is None:
            dt = torch.ones((bsz, seq_len), device=device, dtype=dtype)
        if mask is None:
            mask = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
        else:
            mask = mask.to(dtype=torch.bool)

        starts = self._window_starts(seq_len)
        win_len = min(seq_len, self.window_size)
        win_outs: list[torch.Tensor] = []
        win_valid: list[torch.Tensor] = []
        for s in starts:
            e = s + win_len
            wm = mask[:, s:e]
            has_any = wm.any(dim=1)
            # Ensure src_key_padding_mask never masks out an entire row (avoids NaN in softmax).
            safe_wm = wm.clone()
            empty_rows = ~has_any
            if empty_rows.any():
                safe_wm[empty_rows, 0] = True
            w_logit = self._forward_window(
                embeddings[:, s:e, :],
                stage1_logits[:, s:e, :],
                dt[:, s:e],
                safe_wm,
            )
            win_outs.append(w_logit)
            win_valid.append(has_any)

        stacked = torch.stack(win_outs, dim=1)  # [B, n_win, L]
        valid = torch.stack(win_valid, dim=1).unsqueeze(-1)  # [B, n_win, 1]
        return stacked.masked_fill(~valid, -1e4).max(dim=1).values

    @torch.no_grad()
    def calibrated_probs(
        self,
        embeddings: torch.Tensor,
        stage1_logits: torch.Tensor,
        dt: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward(embeddings, stage1_logits, dt=dt, mask=mask).float() / self.temperature)

    @classmethod
    def load(cls, model_dir: str, map_location: str = "cpu") -> NotSoSafetyVideoMIL:
        from safetensors.torch import load_file

        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        m = cls(
            feature_dim=cfg["feature_dim"],
            labels=cfg["labels"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            window_size=cfg["window_size"],
            window_stride=cfg["window_stride"],
            dropout=cfg.get("dropout", 0.1),
            stage1_backbone=cfg.get("stage1_backbone", DEFAULT_BACKBONE),
            use_logit_context=bool(cfg.get("use_logit_context", False)),
        )
        state = load_file(os.path.join(model_dir, "model.safetensors"), device=str(map_location))
        m.load_state_dict(state)
        return m
