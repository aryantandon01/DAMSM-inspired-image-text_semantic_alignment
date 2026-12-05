#!/usr/bin/env python3
"""Train a single experiment configuration."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attention.word_image_attention import WordImageAttention
from src.datasets.cub import build_dataloaders, build_vocab_from_dataset
from src.encoders.image_encoder import InceptionV3Encoder
from src.encoders.text_encoder import BiLSTMCaptionEncoder
from src.losses.matching import DAMSMMatchingLoss
from src.models.damsm_matcher import DAMSMMatcher
from src.training.trainer import Trainer
from src.utils.config import load_config, save_config
from src.utils.device import select_device
from src.utils.seed import set_seed
from src.utils.transforms import inception_transform
from src.utils.vocab import load_glove_embeddings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_model(cfg: dict, vocab, device) -> DAMSMMatcher:
    enc_cfg = cfg["encoder"]
    text_cfg = cfg["text"]
    glove = load_glove_embeddings(
        Path(cfg["data"]["glove_path"]),
        vocab,
        cfg["data"]["glove_dim"],
    )
    image_enc = InceptionV3Encoder(freeze=enc_cfg["freeze_backbone"], embed_dim=enc_cfg["embed_dim"]).to(
        device
    )
    text_enc = BiLSTMCaptionEncoder(
        len(vocab),
        glove,
        hidden_dim=text_cfg["hidden_dim"],
        embed_dim=enc_cfg["embed_dim"],
        num_layers=text_cfg["num_layers"],
        dropout=text_cfg["dropout"],
    ).to(device)
    attn = WordImageAttention(temperature=cfg["attention"]["temperature"]).to(device)
    mode = cfg["experiment"]["mode"]
    return DAMSMMatcher(image_enc, text_enc, attn, mode=mode).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", default=[str(ROOT / "configs/base.yaml")])
    parser.add_argument("--synthetic", action="store_true", help="Smoke test without CUB files")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(*args.config)
    if args.epochs is not None:
        cfg["training"]["num_epochs"] = args.epochs

    set_seed(cfg["seed"])
    device = select_device(cfg.get("device", "auto"))
    logger.info("Using device: %s", device)

    out_dir = Path(cfg["output"]["dir"]) / cfg["experiment"]["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    vocab = build_vocab_from_dataset(Path(cfg["data"]["captions_file"]), args.synthetic)
    transform = inception_transform(cfg["data"]["image_size"])
    train_loader, _ = build_dataloaders(cfg, vocab, transform, synthetic=args.synthetic)

    model = build_model(cfg, vocab, device)
    loss_cfg = cfg["loss"]
    loss_fn = DAMSMMatchingLoss(
        lambda_global=loss_cfg["lambda_global"],
        lambda_local=loss_cfg["lambda_local"],
        use_nt_xent=loss_cfg.get("use_contrastive_nt_xent", False),
        temperature=loss_cfg.get("temperature", 0.07),
    )
    optim = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    trainer = Trainer(
        model,
        loss_fn,
        optim,
        device,
        cfg["experiment"]["mode"],
        out_dir,
        grad_clip=cfg["training"]["grad_clip"],
    )
    trainer.run(train_loader, cfg, cfg["training"]["num_epochs"], cfg["training"]["checkpoint_every"])


if __name__ == "__main__":
    main()
