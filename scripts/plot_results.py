#!/usr/bin/env python3
"""Plot training losses and retrieval metrics across experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4))
    for exp_dir in sorted(args.outputs.iterdir()):
        loss_file = exp_dir / "train_losses.jsonl"
        if not loss_file.exists():
            continue
        epochs, totals = [], []
        for line in loss_file.read_text().strip().splitlines():
            row = json.loads(line)
            epochs.append(row["epoch"])
            totals.append(row["total"])
        ax.plot(epochs, totals, label=exp_dir.name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    fig.savefig(args.outputs / "train_loss_comparison.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
