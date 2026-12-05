"""Overlay word–region attention on bird images."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def save_attention_heatmap(
    image: Image.Image,
    attn_weights: torch.Tensor,
    grid_hw: tuple[int, int],
    out_path: Path,
    title: str = "",
) -> None:
    """
    attn_weights: (R,) tensor, softmax over regions (aggregated over words).
    """
    h, w = grid_hw
    attn = attn_weights.detach().cpu().numpy().reshape(h, w)
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)

    img = np.asarray(image.resize((224, 224))) / 255.0
    attn_up = np.array(Image.fromarray((attn * 255).astype(np.uint8)).resize((224, 224))) / 255.0

    plt.figure(figsize=(6, 4))
    plt.imshow(img)
    plt.imshow(attn_up, cmap="jet", alpha=0.45)
    plt.axis("off")
    if title:
        plt.title(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
