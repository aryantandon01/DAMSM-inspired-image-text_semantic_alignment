"""
BiLSTM caption encoder with GloVe embeddings and shared-space projection.

Outputs:
- word_features: (B, T, embed_dim) contextualized word vectors (valid tokens only masked downstream)
- sent_feature: (B, embed_dim) last valid BiLSTM state (both directions)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMCaptionEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        glove_weights: torch.Tensor,
        hidden_dim: int = 256,
        embed_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, glove_weights.shape[1])
        self.embedding.weight.data.copy_(glove_weights)
        if freeze_embeddings:
            self.embedding.weight.requires_grad = False

        self.rnn = nn.LSTM(
            input_size=glove_weights.shape[1],
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        rnn_out = hidden_dim * 2
        self.word_proj = nn.Linear(rnn_out, embed_dim)
        self.sent_proj = nn.Linear(rnn_out, embed_dim)

    def forward(
        self,
        caption_ids: torch.Tensor,
        caption_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        caption_ids: (B, T), caption_mask: (B, T) True = valid token
        """
        emb = self.embedding(caption_ids)
        lengths = caption_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.clamp(min=1), batch_first=True, enforce_sorted=False
        )
        outputs, (h_n, _) = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            outputs,
            batch_first=True,
            total_length=caption_ids.size(1),
        )

        word_feat = self.word_proj(outputs)

        # Sentence: concat final forward/backward hidden states
        h_forward = h_n[-2]
        h_backward = h_n[-1]
        sent = torch.cat([h_forward, h_backward], dim=-1)
        sent_feat = self.sent_proj(sent)
        return word_feat, sent_feat
