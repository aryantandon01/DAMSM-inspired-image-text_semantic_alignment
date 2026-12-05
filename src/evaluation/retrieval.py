"""
Image↔text retrieval on CUB test split.

Metrics reported (NOT identical to AttnGAN R-precision):
  R@1, R@5, R@10, MRR, mean rank.

Uses all 10 captions per test image; ground-truth pairing by image_id.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.datasets.cub import resolve_image_id
from src.models.damsm_matcher import DAMSMMatcher
from src.utils.vocab import Vocabulary, tokenize_caption
from src.utils.vocab import EOS_TOKEN, SOS_TOKEN

logger = logging.getLogger(__name__)


class TestCaptionGallery(Dataset):
    """One row per (image, caption_idx) for test images."""

    def __init__(
        self,
        samples: list[tuple[str, list[str]]],
        vocab: Vocabulary,
        max_len: int,
        path_to_id: dict[str, int] | None = None,
    ) -> None:
        self.rows: list[tuple[int, str, str, int]] = []
        path_to_id = path_to_id or {}
        for img_idx, (rel, caps) in enumerate(samples):
            img_id = resolve_image_id(rel, path_to_id)
            for ci, cap in enumerate(caps):
                self.rows.append((img_idx, rel, cap, img_id))

        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def _encode(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = [SOS_TOKEN] + tokenize_caption(caption) + [EOS_TOKEN]
        ids = self.vocab.encode(tokens)[: self.max_len]
        length = len(ids)
        if length < self.max_len:
            ids = ids + [self.vocab.pad_idx] * (self.max_len - length)
        cap = torch.tensor(ids, dtype=torch.long)
        mask = torch.zeros(self.max_len, dtype=torch.bool)
        mask[:length] = True
        return cap, mask

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_idx, rel, cap, img_id = self.rows[idx]
        c, m = self._encode(cap)
        return {
            "image_idx": img_idx,
            "image_path": rel,
            "image_id": img_id,
            "caption_ids": c,
            "caption_mask": m,
            "caption_idx": idx,
        }


def expand_test_captions(dataset) -> list[tuple[str, list[str]]]:
    return [(dataset.samples[i][0], dataset.samples[i][1]) for i in range(len(dataset))]


def _matching_vector_image(model: DAMSMMatcher, spatial: torch.Tensor, img_global: torch.Tensor) -> torch.Tensor:
    """Retrieval embedding for an image (mode-dependent)."""
    if model.mode.value == "B":
        return F.normalize(img_global, dim=-1)
    return F.normalize(img_global, dim=-1)


@torch.no_grad()
def _encode_all_images(model: DAMSMMatcher, loader: DataLoader, device: torch.device) -> torch.Tensor:
    model.eval()
    feats = []
    for batch in tqdm(loader, desc="encode images"):
        images = batch["image"].to(device)
        enc = model.encode_image(images)
        vec = _matching_vector_image(model, enc["img_spatial"], enc["img_global"])
        feats.append(vec.cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def _encode_all_captions(model: DAMSMMatcher, gallery: DataLoader, device: torch.device) -> torch.Tensor:
    model.eval()
    feats = []
    for batch in tqdm(gallery, desc="encode captions"):
        out = model.encode_text(batch["caption_ids"].to(device), batch["caption_mask"].to(device))
        vec = F.normalize(out["txt_sent"], dim=-1)
        feats.append(vec.cpu())
    return torch.cat(feats, dim=0)


def _rank_metrics(ranks: np.ndarray) -> dict[str, float]:
    return {
        "R@1": float(np.mean(ranks < 1)),
        "R@5": float(np.mean(ranks < 5)),
        "R@10": float(np.mean(ranks < 10)),
        "MRR": float(np.mean(1.0 / (ranks + 1))),
        "mean_rank": float(np.mean(ranks)),
    }


def evaluate_retrieval(
    model: DAMSMMatcher,
    test_image_loader: DataLoader,
    caption_gallery_loader: DataLoader,
    num_images: int,
    gallery_meta: list[tuple[int, int]],
    device: torch.device,
) -> dict[str, Any]:
    """
    gallery_meta: list of (image_idx, image_id) per caption row in gallery order.
    """
    img_emb = _encode_all_images(model, test_image_loader, device)
    cap_emb = _encode_all_captions(model, caption_gallery_loader, device)

    sim_i2t = img_emb @ cap_emb.t()  # (N_img, N_cap)

    # Image -> text: for each image, best rank among its 10 captions vs all captions
    i2t_ranks = []
    cap_img_idx = np.array([g[0] for g in gallery_meta])
    for i in range(num_images):
        scores = sim_i2t[i]
        pos = np.where(cap_img_idx == i)[0]
        sorted_idx = np.argsort(-scores.numpy())
        rank = int(np.min([np.where(sorted_idx == p)[0][0] for p in pos]))
        i2t_ranks.append(rank)

    # Text -> image: each caption -> images
    sim_t2i = sim_i2t.t()
    t2i_ranks = []
    for c_idx, (img_idx, _) in enumerate(gallery_meta):
        scores = sim_t2i[c_idx]
        sorted_idx = np.argsort(-scores.numpy())
        rank = int(np.where(sorted_idx == img_idx)[0][0])
        t2i_ranks.append(rank)

    i2t = _rank_metrics(np.array(i2t_ranks))
    t2i = _rank_metrics(np.array(t2i_ranks))

    # similarity diagnostics on diagonal pairs (first caption per image)
    diag_sims = []
    for i in range(min(num_images, sim_i2t.size(0))):
        pos_caps = np.where(cap_img_idx == i)[0]
        if len(pos_caps):
            diag_sims.append(sim_i2t[i, pos_caps[0]].item())
    pos_mean = float(np.mean(diag_sims)) if diag_sims else 0.0

    # negative: mismatched
    neg = []
    for i in range(min(200, num_images)):
        j = (i + 17) % num_images
        if i != j:
            neg.append(sim_i2t[i, np.where(cap_img_idx == j)[0][0]].item())
    neg_mean = float(np.mean(neg)) if neg else 0.0

    return {
        "image_to_text": i2t,
        "text_to_image": t2i,
        "positive_pair_cosine_mean": pos_mean,
        "negative_pair_cosine_mean": neg_mean,
    }


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))
