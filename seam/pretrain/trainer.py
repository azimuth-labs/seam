"""Pretraining loop for SEAM.

Handles:
- AdamW optimizer with linear warmup + cosine decay
- Gradient clipping
- Checkpointing (best val loss + periodic)
- TensorBoard logging (loss curves, learning rate, gradient norms)
- Early stopping on validation loss
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from seam.config import PretrainConfig
from seam.pretrain.objectives import PretrainLoss


def _warmup_cosine_schedule(
    warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.01
):
    """Returns a lambda for LambdaLR: linear warmup then cosine decay."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
            1.0 + math.cos(math.pi * progress)
        )

    return lr_lambda


class PretrainTrainer:
    """Self-supervised pretraining loop."""

    def __init__(
        self,
        loss_fn: PretrainLoss,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: PretrainConfig,
        device: torch.device,
    ):
        self.loss_fn = loss_fn.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        # Optimizer
        self.optimizer = AdamW(
            loss_fn.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Scheduler
        total_steps = config.max_epochs * len(train_loader)
        self.scheduler = LambdaLR(
            self.optimizer,
            _warmup_cosine_schedule(config.warmup_steps, total_steps),
        )

        # Logging
        self.writer = SummaryWriter(log_dir=config.log_dir)
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        # Checkpoints
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def _move_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        moved = {}
        for k, v in batch.items():
            # MPS does not support float64 — cast to float32
            if v.dtype == torch.float64:
                v = v.float()
            moved[k] = v.to(self.device)
        return moved

    def train_epoch(self) -> dict[str, float]:
        """Run one training epoch. Returns dict of average losses."""
        self.loss_fn.train()
        running = {}
        n_batches = 0

        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for batch in pbar:
            batch = self._move_batch(batch)
            self.optimizer.zero_grad()

            result = self.loss_fn(batch)
            loss = result["loss"]
            loss.backward()

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.loss_fn.parameters(), self.config.gradient_clip
            )

            self.optimizer.step()
            self.scheduler.step()
            self.global_step += 1

            # Accumulate losses
            for k, v in result.items():
                if isinstance(v, torch.Tensor):
                    running[k] = running.get(k, 0.0) + v.item()
            n_batches += 1

            # Log to TensorBoard
            if self.global_step % self.config.log_every_n_steps == 0:
                self.writer.add_scalar(
                    "train/loss", loss.item(), self.global_step
                )
                self.writer.add_scalar(
                    "train/grad_norm", grad_norm.item(), self.global_step
                )
                self.writer.add_scalar(
                    "train/lr",
                    self.optimizer.param_groups[0]["lr"],
                    self.global_step,
                )
                for k, v in result.items():
                    if k != "loss" and isinstance(v, torch.Tensor):
                        self.writer.add_scalar(
                            f"train/{k}", v.item(), self.global_step
                        )

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return {k: v / max(n_batches, 1) for k, v in running.items()}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Run validation. Returns dict of average losses."""
        self.loss_fn.eval()
        running = {}
        n_batches = 0

        for batch in tqdm(self.val_loader, desc="Validating", leave=False):
            batch = self._move_batch(batch)
            result = self.loss_fn(batch)

            for k, v in result.items():
                if isinstance(v, torch.Tensor):
                    running[k] = running.get(k, 0.0) + v.item()
            n_batches += 1

        avg = {k: v / max(n_batches, 1) for k, v in running.items()}

        # Log to TensorBoard
        for k, v in avg.items():
            self.writer.add_scalar(f"val/{k}", v, self.global_step)

        return avg

    def train(self) -> dict[str, float]:
        """Full training loop with early stopping. Returns best val metrics."""
        best_metrics = {}

        for epoch in range(self.config.max_epochs):
            print(f"\n--- Epoch {epoch + 1}/{self.config.max_epochs} ---")

            train_metrics = self.train_epoch()
            print(f"  Train loss: {train_metrics.get('loss', 0):.4f}")

            val_metrics = self.validate()
            val_loss = val_metrics.get("loss", float("inf"))
            print(f"  Val loss:   {val_loss:.4f}")

            # Checkpoint
            self.save_checkpoint(
                Path(self.config.checkpoint_dir) / f"epoch_{epoch + 1}.pt"
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                best_metrics = val_metrics
                self.save_checkpoint(
                    Path(self.config.checkpoint_dir) / "best.pt",
                    is_best=True,
                )
                print("  ** New best model saved **")
            else:
                self.patience_counter += 1
                print(
                    f"  No improvement ({self.patience_counter}/{self.config.patience})"
                )

            if self.patience_counter >= self.config.patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

        self.writer.close()
        return best_metrics

    def save_checkpoint(self, path: Path, is_best: bool = False) -> None:
        """Save model, optimizer, and scheduler state."""
        torch.save(
            {
                "model_state_dict": self.loss_fn.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "global_step": self.global_step,
                "best_val_loss": self.best_val_loss,
                "is_best": is_best,
            },
            path,
        )

    def load_checkpoint(self, path: Path) -> None:
        """Restore from a checkpoint."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.loss_fn.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.global_step = ckpt["global_step"]
        self.best_val_loss = ckpt["best_val_loss"]
