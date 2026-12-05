"""
Word-level attention over image regions (DAMSM-inspired).

For each word t, alpha_{t,i} = softmax_i( cos(w_t, v_i) / temperature ).
Context image vector for word t: c_t = sum_i alpha_{t,i} * v_i.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=dim, keepdim=True) + eps)


class WordImageAttention(nn.Module):
    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        spatial_feat: torch.Tensor,
        word_feat: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        spatial_feat: (B, D, H, W)
        word_feat: (B, T, D)
        word_mask: (B, T) True where word is valid (exclude PAD; typically exclude SOS/EOS in loss)

        Returns:
            context_vectors: (B, T, D) — image context per word
            attn: (B, T, R) attention over R = H*W regions
        """
        b, d, h, w = spatial_feat.shape
        regions = spatial_feat.flatten(2).transpose(1, 2)  # (B, R, D)
        regions = _l2norm(regions, dim=-1)
        words = _l2norm(word_feat, dim=-1)

        # (B, T, R)
        sim = torch.bmm(words, regions.transpose(1, 2)) / self.temperature
        attn = F.softmax(sim, dim=-1)

        pad_exp = (~word_mask).unsqueeze(-1)
        attn = attn.masked_fill(pad_exp, 0.0)

        context = torch.bmm(attn, regions)  # (B, T, D)
        return context, attn


def attention_rollout_weights(attn: torch.Tensor, word_mask: torch.Tensor) -> torch.Tensor:
    """Aggregate (B, T, R) -> (B, R) mean over valid words for visualization."""
    mask = word_mask.float().unsqueeze(-1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (attn * mask).sum(dim=1) / denom
