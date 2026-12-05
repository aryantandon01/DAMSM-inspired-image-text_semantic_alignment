"""Shape tests for attention and matching loss."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attention.word_image_attention import WordImageAttention
from src.losses.matching import DAMSMMatchingLoss


def test_attention_padding():
    b, t, d, h, w = 2, 12, 64, 8, 8
    attn = WordImageAttention()
    spatial = torch.randn(b, d, h, w)
    words = torch.randn(b, t, d)
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[:, 8:] = False
    ctx, weights = attn(spatial, words, mask)
    assert ctx.shape == (b, t, d)
    assert weights.shape == (b, t, h * w)
    assert torch.allclose(weights[0, 9].sum(), torch.tensor(0.0), atol=1e-5)


def test_bilstm_word_length_matches_mask():
    """pad_packed_sequence must be padded to caption length for word-level attention."""
    from src.encoders.text_encoder import BiLSTMCaptionEncoder

    vocab, t, d = 100, 25, 32
    glove = torch.randn(vocab, 50)
    enc = BiLSTMCaptionEncoder(vocab, glove, hidden_dim=32, embed_dim=d)
    ids = torch.randint(4, vocab, (2, t))
    mask = torch.ones(2, t, dtype=torch.bool)
    mask[:, 22:] = False  # max valid len 22 in batch; padded to t=25
    word_feat, _ = enc(ids, mask)
    assert word_feat.shape[1] == t


def test_loss_modes():
    b, d, t = 4, 32, 10
    loss_fn = DAMSMMatchingLoss()
    img_g = torch.randn(b, d)
    txt = torch.randn(b, d)
    ctx = torch.randn(b, t, d)
    words = torch.randn(b, t, d)
    mask = torch.ones(b, t, dtype=torch.bool)

    out_a = loss_fn(img_g, txt, None, None, None, "A")
    assert out_a["total"].ndim == 0
    out_c = loss_fn(img_g, txt, ctx, words, mask, "C")
    assert "local" in out_c
