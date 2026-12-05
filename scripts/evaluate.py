#!/usr/bin/env python3
"""Retrieval evaluation for a trained checkpoint."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attention.word_image_attention import WordImageAttention
from src.datasets.cub import CUBCaptionDataset, build_vocab_from_dataset
from src.encoders.image_encoder import InceptionV3Encoder
from src.encoders.text_encoder import BiLSTMCaptionEncoder
from src.evaluation.retrieval import TestCaptionGallery, evaluate_retrieval, save_metrics
from src.models.damsm_matcher import DAMSMMatcher
from src.utils.config import load_config
from src.utils.device import select_device
from src.utils.transforms import inception_transform
from src.utils.vocab import load_glove_embeddings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    cfg = load_config(*args.config)
    device = select_device(cfg.get("device", "auto"))
    vocab = build_vocab_from_dataset(Path(cfg["data"]["captions_file"]), args.synthetic)
    transform = inception_transform(cfg["data"]["image_size"])

    test_ds = CUBCaptionDataset(
        "test",
        Path(cfg["data"]["cub_root"]),
        Path(cfg["data"]["captions_file"]),
        vocab,
        max_len=cfg["data"]["max_caption_len"],
        image_transform=transform,
        synthetic=args.synthetic,
    )
    image_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    gallery = TestCaptionGallery(
        test_ds.samples, vocab, cfg["data"]["max_caption_len"], path_to_id=test_ds.path_to_id
    )
    gallery_loader = DataLoader(gallery, batch_size=args.batch_size, shuffle=False)
    gallery_meta = [(row[0], row[3]) for row in gallery.rows]

    glove = load_glove_embeddings(Path(cfg["data"]["glove_path"]), vocab, cfg["data"]["glove_dim"])
    enc = cfg["encoder"]
    text = cfg["text"]
    model = DAMSMMatcher(
        InceptionV3Encoder(freeze=True, embed_dim=enc["embed_dim"]),
        BiLSTMCaptionEncoder(
            len(vocab),
            glove,
            hidden_dim=text["hidden_dim"],
            embed_dim=enc["embed_dim"],
        ),
        WordImageAttention(cfg["attention"]["temperature"]),
        mode=cfg["experiment"]["mode"],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    metrics = evaluate_retrieval(
        model, image_loader, gallery_loader, len(test_ds), gallery_meta, device
    )
    out = Path(cfg["output"]["dir"]) / cfg["experiment"]["name"] / "retrieval_metrics.json"
    save_metrics(metrics, out)
    logger.info("Wrote metrics to %s", out)
    logger.info("%s", metrics)


if __name__ == "__main__":
    main()
