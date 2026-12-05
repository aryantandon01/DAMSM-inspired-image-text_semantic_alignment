"""Dataset loader smoke tests."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.cub import (
    CUBCaptionDataset,
    build_dataloaders,
    build_vocab_from_dataset,
    load_image_path_to_id,
    resolve_image_id,
)
from src.utils.transforms import inception_transform


def test_synthetic_dataset_batch():
    cfg = {
        "data": {
            "cub_root": "data/CUB_200_2011",
            "captions_file": "data/x.pkl",
            "max_caption_len": 25,
            "image_size": 299,
        },
        "training": {"batch_size": 4, "num_workers": 0, "caption_sampling": "random_one"},
    }
    vocab = build_vocab_from_dataset(Path("missing.pkl"), synthetic=True)
    transform = inception_transform(299)
    train_loader, test_loader = build_dataloaders(cfg, vocab, transform, synthetic=True)
    batch = next(iter(train_loader))
    assert batch["caption_ids"].shape[0] <= 4
    assert batch["caption_mask"].dtype == torch.bool


def test_cub_image_id_from_images_txt():
    cub = Path("archive/CUB_200_2011")
    if not (cub / "images.txt").exists():
        return
    path_to_id = load_image_path_to_id(cub)
    rel = "001.Black_footed_Albatross/Black_Footed_Albatross_0046_18.jpg"
    assert resolve_image_id(rel, path_to_id) == 1


def test_caption_mask_length():
    vocab = build_vocab_from_dataset(Path("missing.pkl"), synthetic=True)
    ds = CUBCaptionDataset(
        "train",
        Path("data"),
        Path("x.pkl"),
        vocab,
        max_len=20,
        synthetic=True,
    )
    item = ds[0]
    assert item["caption_ids"].shape[0] == 20
    assert item["caption_mask"].sum() > 0
    assert len(item["all_captions"]) == 10
