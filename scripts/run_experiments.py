#!/usr/bin/env python3
"""Run experiments A–D sequentially with shared seed and hyperparameters."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = {
    "A": ROOT / "configs/experiment_a.yaml",
    "B": ROOT / "configs/experiment_b.yaml",
    "C": ROOT / "configs/experiment_c.yaml",
    "D": ROOT / "configs/experiment_d.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--only", choices=list(EXPERIMENTS), nargs="*", default=None)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    names = args.only or list(EXPERIMENTS)
    for key in names:
        cfg_paths = [str(ROOT / "configs/base.yaml"), str(EXPERIMENTS[key])]
        train_cmd = [sys.executable, str(ROOT / "scripts/train.py"), "--config", *cfg_paths]
        if args.synthetic:
            train_cmd.append("--synthetic")
        if args.epochs:
            train_cmd.extend(["--epochs", str(args.epochs)])

        if not args.skip_train:
            subprocess.run(train_cmd, check=True, cwd=str(ROOT))

        import yaml

        with open(EXPERIMENTS[key]) as f:
            exp = yaml.safe_load(f)
        exp_name = exp["experiment"]["name"]
        ckpt = ROOT / "checkpoints" / exp_name / "last.pt"
        if not ckpt.exists():
            ckpt = ROOT / "checkpoints" / exp_name / "epoch_5.pt"

        eval_cmd = [
            sys.executable,
            str(ROOT / "scripts/evaluate.py"),
            "--config",
            *cfg_paths,
            "--checkpoint",
            str(ckpt),
        ]
        if args.synthetic:
            eval_cmd.append("--synthetic")
        subprocess.run(eval_cmd, check=True, cwd=str(ROOT))


if __name__ == "__main__":
    main()
