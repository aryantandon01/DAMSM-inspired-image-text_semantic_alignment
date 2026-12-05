"""
Pretrained Inception-v3 feature extractor with optional disk cache.

Spatial: activation after Mixed_7c -> (B, 2048, H, W), default H=W=8 (64 regions).
Global: adaptive average pool -> (B, 2048).

Simplification vs AttnGAN: we use torchvision Inception-v3 ImageNet weights without
the AttnGAN-specific fine-tuned checkpoint.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import Inception_V3_Weights

logger = logging.getLogger(__name__)


class ImageFeatures(NamedTuple):
    global_feat: torch.Tensor  # (B, Dg)
    spatial_feat: torch.Tensor  # (B, Ds, H, W)


class InceptionV3Encoder(nn.Module):
    def __init__(self, freeze: bool = True, embed_dim: int = 256) -> None:
        super().__init__()
        weights = Inception_V3_Weights.IMAGENET1K_V1
        base = models.inception_v3(weights=weights, aux_logits=True)
        base.aux_logits = False
        base.fc = nn.Identity()
        base.dropout = nn.Identity()
        self.backbone = base
        self.global_dim = 2048
        self.spatial_dim = 2048

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        self.global_proj = nn.Linear(self.global_dim, embed_dim)
        self.spatial_proj = nn.Conv2d(self.spatial_dim, embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> ImageFeatures:
        """
        x: (B, 3, 299, 299), ImageNet-normalized.
        """
        if not self.training and all(not p.requires_grad for p in self.backbone.parameters()):
            with torch.no_grad():
                spatial = self._spatial_forward(x)
                g = F.adaptive_avg_pool2d(spatial, 1).flatten(1)
        else:
            spatial = self._spatial_forward(x)
            g = F.adaptive_avg_pool2d(spatial, 1).flatten(1)

        g = self.global_proj(g)
        s = self.spatial_proj(spatial)
        return ImageFeatures(global_feat=g, spatial_feat=s)

    def _spatial_forward(self, x: torch.Tensor) -> torch.Tensor:
        # Follow torchvision Inception3 forward until end of Mixed_7c (before pool/fc)
        x = self.backbone._transform_input(x)
        x = self.backbone.Conv2d_1a_3x3(x)
        x = self.backbone.Conv2d_2a_3x3(x)
        x = self.backbone.Conv2d_2b_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = self.backbone.Conv2d_3b_1x1(x)
        x = self.backbone.Conv2d_4a_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = self.backbone.Mixed_5b(x)
        x = self.backbone.Mixed_5c(x)
        x = self.backbone.Mixed_5d(x)
        x = self.backbone.Mixed_6a(x)
        x = self.backbone.Mixed_6b(x)
        x = self.backbone.Mixed_6c(x)
        x = self.backbone.Mixed_6d(x)
        x = self.backbone.Mixed_6e(x)
        x = self.backbone.Mixed_7a(x)
        x = self.backbone.Mixed_7b(x)
        x = self.backbone.Mixed_7c(x)
        return x

    @torch.no_grad()
    def extract_and_cache(
        self,
        loader,
        cache_path: Path,
        device: torch.device,
        max_batches: int | None = None,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Return map image_path -> (global, spatial flattened metadata). Save to .pt file."""
        self.eval()
        cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for bi, batch in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            paths = batch["image_path"]
            if isinstance(batch["image"], torch.Tensor):
                imgs = batch["image"].to(device)
            else:
                continue
            feats = self.forward(imgs)
            for i, p in enumerate(paths):
                cache[p] = (
                    feats.global_feat[i].cpu(),
                    feats.spatial_feat[i].cpu(),
                )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_path)
        logger.info("Cached %d image feature entries -> %s", len(cache), cache_path)
        return cache


def cache_key_for_config(cfg: dict) -> str:
    raw = str(cfg.get("data", {})) + str(cfg.get("encoder", {}))
    return hashlib.md5(raw.encode()).hexdigest()[:12]


class CachedImageFeatures(nn.Module):
    """Lookup precomputed features; optional projection applied in InceptionV3Encoder style."""

    def __init__(
        self,
        cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
        global_proj: nn.Linear,
        spatial_proj: nn.Conv2d,
        embed_dim: int,
    ) -> None:
        super().__init__()
        self.cache = cache
        self.global_proj = global_proj
        self.spatial_proj = spatial_proj
        self.embed_dim = embed_dim

    def forward_by_paths(self, paths: list[str], device: torch.device) -> ImageFeatures:
        globals_list = []
        spatial_list = []
        for p in paths:
            g, s = self.cache[p]
            globals_list.append(g)
            spatial_list.append(s)
        g = torch.stack(globals_list, dim=0).to(device)
        s = torch.stack(spatial_list, dim=0).to(device)
        if g.ndim == 1:
            g = g.unsqueeze(0)
        if s.ndim == 3:
            s = s.unsqueeze(0)
        g = self.global_proj(g)
        s = self.spatial_proj(s)
        return ImageFeatures(global_feat=g, spatial_feat=s)
