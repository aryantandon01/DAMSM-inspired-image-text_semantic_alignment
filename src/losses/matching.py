"""
DAMSM-inspired image-text matching losses (simplified).

Original DAMSM (AttnGAN):
- Uses bidirectional max-over-words and max-over-regions similarities with smoothed labels.

Our simplifications:
- Cosine similarity in learned shared space.
- Global loss: symmetric contrastive softmax over batch (image-text).
- Local loss: per-word cosine(context_word, word); aggregate via max and contrastive softmax.
- Optional NT-Xent (Experiment D) on global vectors instead of cross-entropy.

We do NOT claim equivalence to the paper's R-precision training objective.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _l2norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.normalize(x, dim=dim)


def cosine_sim_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: (B, D), b: (B, D) -> (B, B) pairwise cosine."""
    a = _l2norm(a)
    b = _l2norm(b)
    return a @ b.t()


class DAMSMMatchingLoss(nn.Module):
    def __init__(
        self,
        lambda_global: float = 1.0,
        lambda_local: float = 1.0,
        use_nt_xent: bool = False,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.lambda_global = lambda_global
        self.lambda_local = lambda_local
        self.use_nt_xent = use_nt_xent
        self.temperature = temperature

    def _nt_xent(self, z_i: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        z_i = _l2norm(z_i)
        z_t = _l2norm(z_t)
        logits = (z_i @ z_t.t()) / self.temperature
        labels = torch.arange(z_i.size(0), device=z_i.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_i2t + loss_t2i)

    def _symmetric_ce(self, sim: torch.Tensor) -> torch.Tensor:
        labels = torch.arange(sim.size(0), device=sim.device)
        return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))

    def global_loss(self, img_global: torch.Tensor, txt_sent: torch.Tensor) -> torch.Tensor:
        if self.use_nt_xent:
            return self._nt_xent(img_global, txt_sent)
        sim = cosine_sim_matrix(img_global, txt_sent)
        return self._symmetric_ce(sim)

    def local_loss(
        self,
        context: torch.Tensor,
        word_feat: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Bidirectional-inspired: match each word to its context vector; build (B, B) via sentence aggregate.
        Aggregate word-level similarity scores with max over valid words (text-to-image direction proxy).
        """
        ctx = _l2norm(context)
        words = _l2norm(word_feat)
        # per-sample scalar: max_t cos(c_t, w_t)
        per_word = (ctx * words).sum(dim=-1)
        per_word = per_word.masked_fill(~word_mask, float("-inf"))
        local_scores = per_word.max(dim=1).values  # (B,)

        # For contrastive batch structure we need (B, B): use outer product approximation
        # s_local[i,j] = local alignment score if we paired image i with caption j's words only
        # Simplification: use diagonal from batch-local max word score for positive pair,
        # negatives from shuffled caption words within batch.
        b = word_feat.size(0)
        sim_matrix = torch.zeros(b, b, device=word_feat.device)
        for i in range(b):
            for j in range(b):
                pw = (ctx[i : i + 1] * words[j : j + 1]).sum(dim=-1)
                pw = pw.masked_fill(~word_mask[j : j + 1], float("-inf"))
                sim_matrix[i, j] = pw.max(dim=1).values
        return self._symmetric_ce(sim_matrix)

    def forward(
        self,
        img_global: torch.Tensor,
        txt_sent: torch.Tensor,
        context: torch.Tensor | None,
        word_feat: torch.Tensor | None,
        word_mask: torch.Tensor | None,
        mode: str,
    ) -> dict[str, torch.Tensor]:
        losses: dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=img_global.device)

        if mode in ("A", "B", "C", "D"):
            lg = self.global_loss(img_global, txt_sent)
            losses["global"] = lg
            total = total + self.lambda_global * lg

        if mode in ("C", "D") and self.lambda_local > 0 and context is not None:
            assert word_feat is not None and word_mask is not None
            ll = self.local_loss(context, word_feat, word_mask)
            losses["local"] = ll
            total = total + self.lambda_local * ll

        losses["total"] = total
        return losses
