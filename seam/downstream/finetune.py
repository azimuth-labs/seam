"""Fine-tuning loop for downstream tasks on pretrained SEAM embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from seam.config import DownstreamConfig, EncoderConfig
from seam.downstream.heads import (
    ChurnClassificationHead,
    NextEventHead,
    RetentionRegressionHead,
)
from seam.encoder import EventSequenceEncoder


def build_head(
    task: str, config: EncoderConfig
) -> nn.Module:
    """Build the appropriate task head."""
    dim = config.embedding_dim
    if task == "next_event":
        return NextEventHead(dim, config.vocab_size)
    elif task == "churn":
        return ChurnClassificationHead(dim)
    elif task == "retention":
        return RetentionRegressionHead(dim)
    else:
        raise ValueError(f"Unknown task: {task}. Choose from: next_event, churn, retention")


class FineTuneTrainer:
    """Fine-tuning trainer for downstream tasks."""

    def __init__(
        self,
        encoder: EventSequenceEncoder,
        head: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: DownstreamConfig,
        enc_config: EncoderConfig,
        device: torch.device,
    ):
        self.encoder = encoder.to(device)
        self.head = head.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.task = config.task

        # Freeze encoder if requested
        if config.freeze_encoder:
            for param in encoder.parameters():
                param.requires_grad = False

        # Optimizer only on trainable parameters
        params = list(head.parameters())
        if not config.freeze_encoder:
            params += list(encoder.parameters())
        self.optimizer = AdamW(params, lr=config.learning_rate)

        self.writer = SummaryWriter(log_dir="./runs/finetune")
        self.global_step = 0

    def _move_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        moved = {}
        for k, v in batch.items():
            if v.dtype == torch.float64:
                v = v.float()
            moved[k] = v.to(self.device)
        return moved

    def _compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        seq_embs: torch.Tensor,
    ) -> torch.Tensor:
        if self.task == "next_event":
            return self.head.compute_loss(
                seq_embs, batch["event_name_ids"], batch["padding_mask"]
            )
        elif self.task == "churn":
            # Use last non-padded embedding per sequence
            seq_lens = batch["seq_len"]
            last_embs = torch.stack([
                seq_embs[i, seq_lens[i] - 1] for i in range(seq_embs.shape[0])
            ])
            # Generate pseudo-labels: actors with short sequences → churned
            labels = (seq_lens > seq_lens.float().median()).float()
            return self.head.compute_loss(last_embs, labels)
        elif self.task == "retention":
            seq_lens = batch["seq_len"]
            last_embs = torch.stack([
                seq_embs[i, seq_lens[i] - 1] for i in range(seq_embs.shape[0])
            ])
            targets = seq_lens.float()
            return self.head.compute_loss(last_embs, targets)
        raise ValueError(f"Unknown task: {self.task}")

    def train_epoch(self) -> float:
        if self.config.freeze_encoder:
            self.encoder.eval()
        else:
            self.encoder.train()
        self.head.train()

        total_loss = 0.0
        n_batches = 0

        for batch in tqdm(self.train_loader, desc="Fine-tuning", leave=False):
            batch = self._move_batch(batch)
            self.optimizer.zero_grad()

            if self.config.freeze_encoder:
                with torch.no_grad():
                    seq_embs = self.encoder(
                        batch["categorical_ids"],
                        batch["numeric_values"],
                        batch["duration_bins"],
                        batch["padding_mask"],
                    )
            else:
                seq_embs = self.encoder(
                    batch["categorical_ids"],
                    batch["numeric_values"],
                    batch["duration_bins"],
                    batch["padding_mask"],
                )

            loss = self._compute_loss(batch, seq_embs)
            loss.backward()
            self.optimizer.step()
            self.global_step += 1

            total_loss += loss.item()
            n_batches += 1

            self.writer.add_scalar("finetune/loss", loss.item(), self.global_step)

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate(self) -> float:
        self.encoder.eval()
        self.head.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in self.val_loader:
            batch = self._move_batch(batch)
            seq_embs = self.encoder(
                batch["categorical_ids"],
                batch["numeric_values"],
                batch["duration_bins"],
                batch["padding_mask"],
            )
            loss = self._compute_loss(batch, seq_embs)
            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train(self) -> float:
        best_val_loss = float("inf")
        for epoch in range(self.config.epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            print(
                f"  Epoch {epoch + 1}/{self.config.epochs} — "
                f"Train: {train_loss:.4f}, Val: {val_loss:.4f}"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss

        self.writer.close()
        return best_val_loss
