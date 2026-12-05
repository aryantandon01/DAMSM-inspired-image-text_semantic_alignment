"""
CUB-200-2011 image–caption dataset with official train/test split.

Expects AttnGAN-style caption pickle (train/test lists of image path + 10 captions)
and CUB image files under cub_root/images/...

Simplification vs full AttnGAN preprocessing: we trust the pickle paths but
verify image IDs against CUB images.txt + train_test_split.txt when available.
"""
from __future__ import annotations

import logging
import pickle
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.utils.vocab import EOS_TOKEN, SOS_TOKEN, Vocabulary, tokenize_caption

logger = logging.getLogger(__name__)


def load_image_path_to_id(cub_root: Path) -> dict[str, int]:
    """Map relative image path (images.txt column 2) to official CUB image id (1–11788)."""
    mapping: dict[str, int] = {}
    images_txt = cub_root / "images.txt"
    if not images_txt.exists():
        return mapping
    with images_txt.open() as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            img_id, rel = parts
            mapping[rel] = int(img_id)
    return mapping


def resolve_image_id(rel_path: str, path_to_id: dict[str, int]) -> int:
    if rel_path in path_to_id:
        return path_to_id[rel_path]
    rel_lower = rel_path.lower()
    for rel, img_id in path_to_id.items():
        if rel.lower() == rel_lower:
            return img_id
    return -1


def load_official_split_ids(cub_root: Path) -> tuple[set[int], set[int]]:
    """Load train/test image IDs from CUB_200_2011 official files."""
    images_txt = cub_root / "images.txt"
    split_txt = cub_root / "train_test_split.txt"
    if not images_txt.exists() or not split_txt.exists():
        logger.warning("Official CUB split files not found under %s", cub_root)
        return set(), set()

    id_to_is_train: dict[int, int] = {}
    with split_txt.open() as f:
        for line in f:
            img_id, is_train = map(int, line.strip().split())
            id_to_is_train[img_id] = is_train

    train_ids = {i for i, t in id_to_is_train.items() if t == 1}
    test_ids = {i for i, t in id_to_is_train.items() if t == 0}
    return train_ids, test_ids


def _load_pickle_captions(path: Path) -> dict[str, list[tuple[str, list[str]]]]:
    with path.open("rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "train" in data:
        return {"train": data["train"], "test": data["test"]}
    raise ValueError(f"Unexpected pickle format at {path}")


class CUBCaptionDataset(Dataset):
    """
    One sample = one image with one selected caption (training) or all captions (eval mode).
    """

    def __init__(
        self,
        split: str,
        cub_root: Path,
        captions_file: Path,
        vocab: Vocabulary,
        max_len: int = 25,
        image_transform=None,
        caption_mode: str = "random_one",
        synthetic: bool = False,
    ) -> None:
        assert split in ("train", "test")
        self.split = split
        self.cub_root = Path(cub_root)
        self.max_len = max_len
        self.vocab = vocab
        self.image_transform = image_transform
        self.caption_mode = caption_mode
        self.synthetic = synthetic
        self.samples: list[tuple[str, list[str]]] = []
        self.path_to_id = load_image_path_to_id(self.cub_root)

        if synthetic:
            self.samples = [
                ("synthetic/0001.jpg", [f"a small bird on a branch {i}" for i in range(10)])
                for _ in range(32 if split == "train" else 16)
            ]
        else:
            if not captions_file.exists():
                raise FileNotFoundError(
                    f"Captions file not found: {captions_file}. "
                    "See README for download instructions or use --synthetic for smoke tests."
                )
            data = _load_pickle_captions(captions_file)
            self.samples = data[split]

        train_ids, test_ids = load_official_split_ids(self.cub_root)
        official = train_ids if split == "train" else test_ids
        if official:
            filtered = []
            for rel, caps in self.samples:
                img_id = resolve_image_id(rel, self.path_to_id)
                if img_id in official:
                    filtered.append((rel, caps))
                else:
                    logger.debug("Dropping sample id=%s not in official %s split", img_id, split)
            dropped = len(self.samples) - len(filtered)
            if dropped:
                logger.info("Filtered %d samples not in official CUB %s split", dropped, split)
            self.samples = filtered

        for _, caps in self.samples:
            if len(caps) != 10:
                logger.warning("Expected 10 captions per image; got %d for one sample", len(caps))

    def __len__(self) -> int:
        return len(self.samples)

    def _encode_caption(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = [SOS_TOKEN] + tokenize_caption(caption) + [EOS_TOKEN]
        ids = self.vocab.encode(tokens)[: self.max_len]
        length = len(ids)
        if length < self.max_len:
            ids = ids + [self.vocab.pad_idx] * (self.max_len - length)
        cap_tensor = torch.tensor(ids, dtype=torch.long)
        mask = torch.zeros(self.max_len, dtype=torch.bool)
        mask[:length] = True
        return cap_tensor, mask

    def _load_image(self, rel_path: str) -> Image.Image:
        if self.synthetic:
            # Deterministic color patch from path hash
            h = hash(rel_path) % 256
            arr = Image.new("RGB", (299, 299), (h, (h * 2) % 256, (h * 3) % 256))
            return arr
        full = self.cub_root / "images" / rel_path
        if not full.exists():
            full = self.cub_root / rel_path
        return Image.open(full).convert("RGB")

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rel, captions = self.samples[idx]
        if self.caption_mode == "all":
            cap_list = captions
        else:
            cap_list = [random.choice(captions)]

        cap_tensor, cap_mask = self._encode_caption(cap_list[0])
        image = self._load_image(rel)
        if self.image_transform:
            image = self.image_transform(image)

        return {
            "image": image,
            "caption_ids": cap_tensor,
            "caption_mask": cap_mask,
            "image_path": rel,
            "image_id": resolve_image_id(rel, self.path_to_id),
            "raw_caption": cap_list[0],
            "all_captions": captions,
        }


def build_vocab_from_dataset(captions_file: Path, synthetic: bool) -> Vocabulary:
    vocab = Vocabulary()
    if synthetic:
        vocab.build_from_captions(["a small bird on a branch"] * 50, min_freq=1)
        return vocab
    data = _load_pickle_captions(captions_file)
    all_caps = [c for split in ("train", "test") for _, caps in data[split] for c in caps]
    vocab.build_from_captions(all_caps, min_freq=2)
    return vocab


def build_dataloaders(
    cfg: dict[str, Any],
    vocab: Vocabulary,
    image_transform=None,
    synthetic: bool = False,
) -> tuple[DataLoader, DataLoader]:
    data_cfg = cfg["data"]
    train_ds = CUBCaptionDataset(
        "train",
        Path(data_cfg["cub_root"]),
        Path(data_cfg["captions_file"]),
        vocab,
        max_len=data_cfg["max_caption_len"],
        image_transform=image_transform,
        caption_mode=cfg["training"].get("caption_sampling", "random_one"),
        synthetic=synthetic,
    )
    test_ds = CUBCaptionDataset(
        "test",
        Path(data_cfg["cub_root"]),
        Path(data_cfg["captions_file"]),
        vocab,
        max_len=data_cfg["max_caption_len"],
        image_transform=image_transform,
        caption_mode="random_one",
        synthetic=synthetic,
    )
    batch_size = cfg["training"]["batch_size"]
    kw = dict(batch_size=batch_size, num_workers=cfg["training"].get("num_workers", 0))
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **kw)
    return train_loader, test_loader
