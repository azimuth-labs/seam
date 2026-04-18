"""Downstream task heads for fine-tuning pretrained SEAM embeddings.

These heads operate on the output of EventSequenceEncoder:
- NextEventHead: predict event_name at position i+1
- ChurnClassificationHead: binary — will actor return within N days?
- RetentionRegressionHead: predict event count in next N days
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NextEventHead(nn.Module):
    """Predict the next event type from a sequence embedding.

    At position i, predict the event_name hash index at position i+1.
    Linear probe: single linear layer from embedding_dim to num_event_types.
    """

    def __init__(self, embedding_dim: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(embedding_dim, vocab_size)

    def forward(self, sequence_embeddings: torch.Tensor) -> torch.Tensor:
        """(B, S, dim) → (B, S, vocab_size) logits."""
        return self.proj(sequence_embeddings)

    def compute_loss(
        self,
        sequence_embeddings: torch.Tensor,
        event_name_ids: torch.LongTensor,
        padding_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        """Predict event_name_ids[i+1] from sequence_embeddings[i]."""
        logits = self.forward(sequence_embeddings[:, :-1])  # (B, S-1, V)
        targets = event_name_ids[:, 1:]  # (B, S-1)
        mask = ~padding_mask[:, :-1] & ~padding_mask[:, 1:]

        if mask.any():
            return F.cross_entropy(logits[mask], targets[mask])
        return torch.tensor(0.0, device=sequence_embeddings.device)


class ChurnClassificationHead(nn.Module):
    """Binary classification: will the actor produce events in next N days?

    Takes the last non-padded sequence embedding per actor.
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, last_embeddings: torch.Tensor) -> torch.Tensor:
        """(B, dim) → (B, 1) logits."""
        return self.head(last_embeddings)

    def compute_loss(
        self,
        last_embeddings: torch.Tensor,
        labels: torch.FloatTensor,
    ) -> torch.Tensor:
        """Binary cross-entropy loss. labels: (B,) with 0=churned, 1=retained."""
        logits = self.forward(last_embeddings).squeeze(-1)  # (B,)
        return F.binary_cross_entropy_with_logits(logits, labels)


class RetentionRegressionHead(nn.Module):
    """Predict number of events in next N days (LTV proxy).

    Same input as churn — last non-padded embedding per actor.
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, last_embeddings: torch.Tensor) -> torch.Tensor:
        """(B, dim) → (B, 1) predicted count."""
        return self.head(last_embeddings)

    def compute_loss(
        self,
        last_embeddings: torch.Tensor,
        targets: torch.FloatTensor,
    ) -> torch.Tensor:
        """MSE loss. targets: (B,) event counts."""
        preds = self.forward(last_embeddings).squeeze(-1)
        return F.mse_loss(preds, targets)
