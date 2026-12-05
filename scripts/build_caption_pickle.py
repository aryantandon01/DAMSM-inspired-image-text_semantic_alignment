#!/usr/bin/env python3
"""
Build AttnGAN-style cub_icml.pkl from archive/cvpr2016_cub/text_c10 + CUB official split.

Output: data/captions/cub_icml.pkl with keys train, test — each a list of (rel_path, [10 captions]).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path


def load_train_test_ids(cub_root: Path) -> dict[int, int]:
    id_split: dict[int, int] = {}
    with (cub_root / "train_test_split.txt").open() as f:
        for line in f:
            img_id, is_train = map(int, line.strip().split())
            id_split[img_id] = is_train
    return id_split


def find_caption_file(text_root: Path, rel_image: str) -> Path | None:
    parent = Path(rel_image).parent
    stem = Path(rel_image).stem
    folder = text_root / parent
    if not folder.is_dir():
        return None
    exact = folder / f"{stem}.txt"
    if exact.exists():
        return exact
    matches = list(folder.glob(f"{stem}*.txt"))
    if len(matches) == 1:
        return matches[0]
    for m in matches:
        if m.stem.lower() == stem.lower():
            return m
    return matches[0] if matches else None


def read_captions(path: Path) -> list[str]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    lines = [ln for ln in lines if ln]
    return lines


def build(cub_root: Path, text_c10_root: Path) -> dict[str, list]:
    id_split = load_train_test_ids(cub_root)
    train: list = []
    test: list = []
    skipped = 0

    with (cub_root / "images.txt").open() as f:
        for line in f:
            img_id_str, rel = line.strip().split(maxsplit=1)
            img_id = int(img_id_str)
            cap_path = find_caption_file(text_c10_root, rel)
            if cap_path is None:
                skipped += 1
                continue
            caps = read_captions(cap_path)
            if len(caps) != 10:
                raise ValueError(f"Expected 10 captions for {rel}, got {len(caps)} in {cap_path}")
            row = (rel, caps)
            if id_split[img_id] == 1:
                train.append(row)
            else:
                test.append(row)

    if skipped:
        print(f"Warning: skipped {skipped} images with no caption file")
    print(f"train={len(train)} test={len(test)}")
    return {"train": train, "test": test}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cub-root",
        type=Path,
        default=Path("archive/CUB_200_2011"),
    )
    parser.add_argument(
        "--text-c10",
        type=Path,
        default=Path("archive/cvpr2016_cub/text_c10"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/captions/cub_icml.pkl"),
    )
    args = parser.parse_args()

    data = build(args.cub_root.resolve(), args.text_c10.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        pickle.dump(data, f)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()