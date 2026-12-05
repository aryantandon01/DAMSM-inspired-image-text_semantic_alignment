#!/usr/bin/env python3
"""Precompute and cache Inception-v3 features for CUB images."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.cub import CUBCaptionDataset, build_vocab_from_dataset
from src.encoders.image_encoder import InceptionV3Encoder, cache_key_for_config
from src.utils.config import load_config
from src.utils.device import select_device
from src.utils.transforms import inception_transform

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", default=[str(ROOT / "configs/base.yaml")])
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(*args.config)
    device = select_device(cfg.get("device", "auto"))
    vocab = build_vocab_from_dataset(Path(cfg["data"]["captions_file"]), args.synthetic)
    transform = inception_transform(cfg["data"]["image_size"])

    def collate(batch):
        images = torch.stack([b["image"] for b in batch])
        return {
            "image": images,
            "image_path": [b["image_path"] for b in batch],
        }

    for split in ("train", "test"):
        ds = CUBCaptionDataset(
            split,
            Path(cfg["data"]["cub_root"]),
            Path(cfg["data"]["captions_file"]),
            vocab,
            max_len=cfg["data"]["max_caption_len"],
            image_transform=transform,
            synthetic=args.synthetic,
        )
        loader = DataLoader(ds, batch_size=cfg["training"]["batch_size"], collate_fn=collate)
        enc = InceptionV3Encoder(freeze=True, embed_dim=cfg["encoder"]["embed_dim"]).to(device)
        key = cache_key_for_config(cfg)
        out = Path(cfg["features"]["cache_dir"]) / f"{split}_{key}.pt"
        enc.extract_and_cache(loader, out, device, max_batches=args.max_batches)
        logger.info("Split %s cached at %s", split, out)


if __name__ == "__main__":
    main()
