"""Training loop with checkpointing and logging."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.losses.matching import DAMSMMatchingLoss
from src.models.damsm_matcher import DAMSMMatcher
from src.utils.device import memory_summary

logger = logging.getLogger(__name__)


class Trainer:
    def __init__(
        self,
        model: DAMSMMatcher,
        loss_fn: DAMSMMatchingLoss,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        mode: str,
        output_dir: Path,
        grad_clip: float = 5.0,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.mode = mode
        self.output_dir = Path(output_dir)
        self.grad_clip = grad_clip
        self.history: list[dict] = []

    def train_epoch(self, loader: DataLoader, epoch: int) -> dict[str, float]:
        self.model.train()
        # Keep frozen backbone in eval if present
        for m in self.model.modules():
            if hasattr(m, "backbone"):
                m.backbone.eval()

        totals = {"total": 0.0, "global": 0.0, "local": 0.0}
        n = 0
        pbar = tqdm(loader, desc=f"train epoch {epoch}")
        for batch in pbar:
            images = batch["image"]
            if isinstance(images, torch.Tensor):
                images = images.to(self.device)
            caps = batch["caption_ids"].to(self.device)
            mask = batch["caption_mask"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            out = self.model(images, caps, mask)
            losses = self.loss_fn(
                out["img_global"],
                out["txt_sent"],
                out["context"],
                out["word_feat"],
                out["word_mask"],
                self.mode,
            )
            losses["total"].backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            bs = caps.size(0)
            n += bs
            for k in totals:
                if k in losses:
                    totals[k] += losses[k].item() * bs
            pbar.set_postfix(total=totals["total"] / max(n, 1))

        return {k: totals[k] / max(n, 1) for k in totals}

    def save_checkpoint(self, path: Path, epoch: int, cfg: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "history": self.history,
                "config": cfg,
            },
            path,
        )
        logger.info("Saved checkpoint %s", path)

    def run(
        self,
        train_loader: DataLoader,
        cfg: dict,
        num_epochs: int,
        checkpoint_every: int,
    ) -> None:
        ckpt_dir = Path(cfg["output"]["checkpoint_dir"]) / cfg["experiment"]["name"]
        meta = {
            "trainable_params": self.model.count_trainable_params(),
            "device": str(self.device),
            "memory": memory_summary(self.device),
        }
        (self.output_dir / "experiment_metadata.json").write_text(json.dumps(meta, indent=2))

        for epoch in range(1, num_epochs + 1):
            metrics = self.train_epoch(train_loader, epoch)
            row = {"epoch": epoch, **metrics}
            self.history.append(row)
            log_path = self.output_dir / "train_losses.jsonl"
            with log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

            if epoch % checkpoint_every == 0:
                self.save_checkpoint(ckpt_dir / f"epoch_{epoch}.pt", epoch, cfg)

        self.save_checkpoint(ckpt_dir / "last.pt", num_epochs, cfg)
