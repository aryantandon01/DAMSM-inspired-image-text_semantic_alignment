"""
Full DAMSM-inspired matcher assembling encoders, attention, and experiment modes.

Modes:
  A — global image + sentence text
  B — spatial mean-pooled image + sentence text (no word attention)
  C — spatial + word-level attention (local + global)
  D — same as C; loss uses contrastive NT-Xent globally (configured in loss module)
"""
from __future__ import annotations

from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attention.word_image_attention import WordImageAttention
from src.encoders.image_encoder import ImageFeatures, InceptionV3Encoder
from src.encoders.text_encoder import BiLSTMCaptionEncoder


class ExperimentMode(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"


class DAMSMMatcher(nn.Module):
    def __init__(
        self,
        image_encoder: InceptionV3Encoder,
        text_encoder: BiLSTMCaptionEncoder,
        attention: WordImageAttention,
        mode: str = "A",
    ) -> None:
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.attention = attention
        self.mode = ExperimentMode(mode)

    def _pool_spatial(self, spatial: torch.Tensor) -> torch.Tensor:
        """(B, D, H, W) -> (B, D) L2-normalized mean pool."""
        v = spatial.flatten(2).mean(dim=-1)
        return F.normalize(v, dim=-1)

    def forward(
        self,
        images: torch.Tensor | None,
        caption_ids: torch.Tensor,
        caption_mask: torch.Tensor,
        cached: ImageFeatures | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if cached is not None:
            img_global, spatial = cached.global_feat, cached.spatial_feat
        else:
            assert images is not None
            cached_feats = self.image_encoder(images)
            img_global, spatial = cached_feats.global_feat, cached_feats.spatial_feat

        word_feat, sent_feat = self.text_encoder(caption_ids, caption_mask)

        # Content word mask: drop padding (index 0 in mask is SOS — keep for context, mask only pad)
        word_mask = caption_mask.clone()

        if self.mode == ExperimentMode.A:
            img_vec = img_global
        elif self.mode == ExperimentMode.B:
            img_vec = self._pool_spatial(spatial)
            # Still expose global pathway for global loss — use pooled spatial as "global" for mode B
            img_global = img_vec
        else:
            img_vec = img_global

        context, attn = None, None
        if self.mode in (ExperimentMode.C, ExperimentMode.D):
            context, attn = self.attention(spatial, word_feat, word_mask)

        return {
            "img_global": img_global,
            "img_spatial": spatial,
            "txt_sent": sent_feat,
            "word_feat": word_feat,
            "word_mask": word_mask,
            "context": context,
            "attn": attn,
            "img_repr": img_vec,
        }

    def encode_image(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.image_encoder(images)
        img_global, spatial = feats.global_feat, feats.spatial_feat
        if self.mode == ExperimentMode.B:
            img_global = self._pool_spatial(spatial)
        return {"img_global": img_global, "img_spatial": spatial}

    def encode_text(
        self, caption_ids: torch.Tensor, caption_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        word_feat, sent_feat = self.text_encoder(caption_ids, caption_mask)
        word_mask = caption_mask.clone()
        out: dict[str, torch.Tensor] = {
            "txt_sent": sent_feat,
            "word_feat": word_feat,
            "word_mask": word_mask,
        }
        return out

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
