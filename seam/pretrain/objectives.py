"""Self-supervised pretraining objectives for SEAM.

Three objectives, inspired by the GLEAM paper:
  1. MaskedEventModeling — mask entire events, reconstruct from context
  2. MultiHorizonForecasting — predict future event summaries at multiple time scales
  3. DurationPrediction — predict inter-event duration to next event
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from seam.config import (
    ColumnConfig,
    DurationBinConfig,
    EncoderConfig,
    PretrainConfig,
)
from seam.encoder import EventSequenceEncoder

# ---------------------------------------------------------------------------
# 1. Masked Event Modeling (MEM)
# ---------------------------------------------------------------------------


class MaskedEventModeling(nn.Module):
    """Mask random events in a sequence, predict their content.

    Masking strategy (80/10/10 following BERT):
    - 15% of non-padded events selected for prediction
    - 80% replaced with learned [MASK] embedding
    - 10% replaced with random event embedding
    - 10% left unchanged

    Prediction targets:
    - Categorical columns: cross-entropy per column
    - Numeric columns: MSE
    - Duration bin: cross-entropy
    """

    def __init__(
        self,
        config: EncoderConfig,
        columns: ColumnConfig,
        duration_config: DurationBinConfig,
    ):
        super().__init__()
        dim = config.embedding_dim

        # Learned mask embedding replaces masked event embeddings
        self.mask_embedding = nn.Parameter(torch.randn(dim))

        # Prediction heads
        self.categorical_heads = nn.ModuleDict({
            col: nn.Linear(dim, config.vocab_size)
            for col in columns.categorical
        })
        self.numeric_head = nn.Linear(dim, max(len(columns.numeric), 1))
        self.duration_head = nn.Linear(dim, duration_config.num_bins + 2)

        self.columns = columns

    def create_masks(
        self,
        batch_size: int,
        seq_len: int,
        padding_mask: torch.BoolTensor,
        mask_prob: float,
    ) -> tuple[torch.BoolTensor, torch.LongTensor]:
        """Create event-level masks.

        Returns:
            mask_positions: (B, S) True where an event is selected for prediction
            mask_types: (B, S) 0=MASK, 1=RANDOM, 2=KEEP (only valid where mask_positions is True)
        """
        device = padding_mask.device
        # Sample mask positions: uniform random, excluding padding
        rand = torch.rand(batch_size, seq_len, device=device)
        mask_positions = (rand < mask_prob) & ~padding_mask

        # Ensure at least one mask per non-empty sequence
        seq_lens = (~padding_mask).sum(dim=1)
        for i in range(batch_size):
            if seq_lens[i] > 0 and not mask_positions[i].any():
                # Force-mask a random valid position
                valid_idx = (~padding_mask[i]).nonzero(as_tuple=True)[0]
                pick = valid_idx[torch.randint(len(valid_idx), (1,))]
                mask_positions[i, pick] = True

        # Assign mask types: 80% MASK, 10% RANDOM, 10% KEEP
        type_rand = torch.rand(batch_size, seq_len, device=device)
        mask_types = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
        mask_types[type_rand > 0.8] = 1  # random
        mask_types[type_rand > 0.9] = 2  # keep

        return mask_positions, mask_types

    def apply_masks(
        self,
        event_embeddings: torch.Tensor,
        mask_positions: torch.BoolTensor,
        mask_types: torch.LongTensor,
    ) -> torch.Tensor:
        """Replace masked event embeddings according to mask types."""
        masked = event_embeddings.clone()
        B, S, D = masked.shape

        # Type 0 (MASK): replace with learned mask embedding
        replace_mask = mask_positions & (mask_types == 0)
        masked[replace_mask] = self.mask_embedding

        # Type 1 (RANDOM): replace with random embedding from the batch
        random_mask = mask_positions & (mask_types == 1)
        n_random = random_mask.sum().item()
        if n_random > 0:
            # Sample random positions from the batch
            rand_b = torch.randint(B, (n_random,), device=masked.device)
            rand_s = torch.randint(S, (n_random,), device=masked.device)
            masked[random_mask] = event_embeddings[rand_b, rand_s].detach()

        # Type 2 (KEEP): no change
        return masked

    def compute_loss(
        self,
        sequence_embeddings: torch.Tensor,
        mask_positions: torch.BoolTensor,
        categorical_ids: torch.LongTensor,
        numeric_values: torch.FloatTensor,
        duration_bins: torch.LongTensor,
    ) -> dict[str, torch.Tensor]:
        """Compute reconstruction losses at masked positions.

        Args:
            sequence_embeddings: (B, S, dim) encoder output on masked input
            mask_positions: (B, S) True at masked positions
            categorical_ids: (B, S, num_cat) original values
            numeric_values: (B, S, num_num) original values
            duration_bins: (B, S) original values
        """
        device = sequence_embeddings.device
        masked_embs = sequence_embeddings[mask_positions]  # (N_masked, dim)

        if masked_embs.shape[0] == 0:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return {
                "mem_loss": zero,
                "mem_cat_loss": zero,
                "mem_num_loss": zero,
                "mem_dur_loss": zero,
            }

        # Categorical losses
        cat_loss = torch.tensor(0.0, device=device)
        for i, col in enumerate(self.columns.categorical):
            logits = self.categorical_heads[col](masked_embs)
            targets = categorical_ids[:, :, i][mask_positions]
            cat_loss = cat_loss + F.cross_entropy(logits, targets)
        if len(self.columns.categorical) > 0:
            cat_loss = cat_loss / len(self.columns.categorical)

        # Numeric loss
        num_pred = self.numeric_head(masked_embs)
        num_targets = numeric_values[mask_positions]
        num_loss = F.mse_loss(num_pred[:, : num_targets.shape[1]], num_targets)

        # Duration loss
        dur_logits = self.duration_head(masked_embs)
        dur_targets = duration_bins[mask_positions]
        dur_loss = F.cross_entropy(dur_logits, dur_targets)

        total = cat_loss + num_loss + dur_loss
        return {
            "mem_loss": total,
            "mem_cat_loss": cat_loss,
            "mem_num_loss": num_loss,
            "mem_dur_loss": dur_loss,
        }


# ---------------------------------------------------------------------------
# 2. Multi-Horizon Forecasting (MHF)
# ---------------------------------------------------------------------------


class MultiHorizonForecasting(nn.Module):
    """Predict aggregated future event context at multiple time scales.

    For each position i and horizon h (e.g. 5min, 30min, 2hr, 1day),
    predict an embedding that summarizes events within [t_i, t_i + h].

    Target = mean of event-level embeddings in the time window.
    Loss = 1 - cosine similarity between prediction and target.
    """

    def __init__(self, config: EncoderConfig, pretrain_config: PretrainConfig):
        super().__init__()
        dim = config.embedding_dim
        self.horizons = pretrain_config.forecast_horizons  # in minutes

        self.horizon_heads = nn.ModuleDict({
            f"h_{h}": nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
            for h in self.horizons
        })

    def compute_targets(
        self,
        event_embeddings: torch.Tensor,
        timestamps: torch.Tensor,
        padding_mask: torch.BoolTensor,
    ) -> dict[str, tuple[torch.Tensor, torch.BoolTensor]]:
        """Compute target embeddings for each horizon.

        Args:
            event_embeddings: (B, S, dim) from EventEncoder (not sequence encoder)
            timestamps: (B, S) in seconds since epoch
            padding_mask: (B, S) True where padded

        Returns:
            Dict mapping horizon name to (target_embedding, valid_mask)
            where valid_mask is True at positions with at least one future event in window.
        """
        B, S, D = event_embeddings.shape
        device = event_embeddings.device
        targets = {}

        for h_minutes in self.horizons:
            h_seconds = h_minutes * 60.0
            target_embs = torch.zeros(B, S, D, device=device)
            valid = torch.zeros(B, S, dtype=torch.bool, device=device)

            for b in range(B):
                ts = timestamps[b]  # (S,)
                pad = padding_mask[b]  # (S,)

                for i in range(S):
                    if pad[i]:
                        continue
                    t_i = ts[i]
                    # Find future events within [t_i, t_i + h]
                    in_window = (
                        ~pad
                        & (ts > t_i)
                        & (ts <= t_i + h_seconds)
                    )
                    if in_window.any():
                        target_embs[b, i] = event_embeddings[b][in_window].mean(dim=0)
                        valid[b, i] = True

            targets[f"h_{h_minutes}"] = (target_embs.detach(), valid)

        return targets

    def compute_loss(
        self,
        sequence_embeddings: torch.Tensor,
        targets: dict[str, tuple[torch.Tensor, torch.BoolTensor]],
    ) -> dict[str, torch.Tensor]:
        """Compute cosine similarity loss for each horizon."""
        device = sequence_embeddings.device
        losses = {}
        total = torch.tensor(0.0, device=device)

        for h_name, (target_emb, valid_mask) in targets.items():
            head = self.horizon_heads[h_name]
            pred = head(sequence_embeddings)  # (B, S, dim)

            if valid_mask.any():
                pred_valid = pred[valid_mask]  # (N, dim)
                target_valid = target_emb[valid_mask]  # (N, dim)

                # Cosine similarity loss: want similarity close to 1
                cos_sim = F.cosine_similarity(pred_valid, target_valid, dim=-1)
                loss = (1.0 - cos_sim).mean()
            else:
                loss = torch.tensor(0.0, device=device)

            losses[f"mhf_{h_name}"] = loss
            total = total + loss

        if len(self.horizons) > 0:
            total = total / len(self.horizons)

        losses["mhf_loss"] = total
        return losses


# ---------------------------------------------------------------------------
# 3. Duration Prediction (auxiliary)
# ---------------------------------------------------------------------------


class DurationPrediction(nn.Module):
    """Predict the duration bin until the next event.

    At position i, predict how long until event i+1 occurs.
    Loss: cross-entropy over duration bins.
    """

    def __init__(self, config: EncoderConfig, duration_config: DurationBinConfig):
        super().__init__()
        dim = config.embedding_dim
        self.head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, duration_config.num_bins + 2),
        )

    def compute_loss(
        self,
        sequence_embeddings: torch.Tensor,
        duration_bins: torch.LongTensor,
        padding_mask: torch.BoolTensor,
    ) -> dict[str, torch.Tensor]:
        """Predict duration_bins[i+1] from sequence_embeddings[i].

        Excludes the last valid position (no next event to predict).
        """
        device = sequence_embeddings.device
        B, S, _ = sequence_embeddings.shape

        # Shift: predict position i+1's duration from position i's embedding
        pred_logits = self.head(sequence_embeddings[:, :-1])  # (B, S-1, bins)
        targets = duration_bins[:, 1:]  # (B, S-1)
        mask = ~padding_mask[:, :-1] & ~padding_mask[:, 1:]  # both positions valid

        if mask.any():
            loss = F.cross_entropy(
                pred_logits[mask],
                targets[mask],
            )
        else:
            loss = torch.tensor(0.0, device=device)

        return {"dur_loss": loss}


# ---------------------------------------------------------------------------
# 4. Combined Pretraining Loss
# ---------------------------------------------------------------------------


class PretrainLoss(nn.Module):
    """Wraps all pretraining objectives into a single forward pass."""

    def __init__(
        self,
        encoder: EventSequenceEncoder,
        config: EncoderConfig,
        columns: ColumnConfig,
        duration_config: DurationBinConfig,
        pretrain_config: PretrainConfig,
    ):
        super().__init__()
        self.encoder = encoder
        self.mem = MaskedEventModeling(config, columns, duration_config)
        self.mhf = MultiHorizonForecasting(config, pretrain_config)
        self.dur = DurationPrediction(config, duration_config)

        self.mask_prob = pretrain_config.mem_mask_prob
        self.weights = {
            "mem": pretrain_config.mem_weight,
            "mhf": pretrain_config.mhf_weight,
            "dur": pretrain_config.dur_weight,
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run encoder with masking, compute all objectives.

        Args:
            batch: dict with keys from EventSequenceDataset.__getitem__

        Returns:
            Dict with "loss" (total) and per-objective loss breakdowns.
        """
        cat_ids = batch["categorical_ids"]
        num_vals = batch["numeric_values"]
        dur_bins = batch["duration_bins"]
        pad_mask = batch["padding_mask"]
        timestamps = batch["timestamps"]
        B, S = cat_ids.shape[:2]

        # 1. Get clean event embeddings (no grad) for MHF targets
        with torch.no_grad():
            clean_event_embs = self.encoder.event_encoder(
                cat_ids, num_vals, dur_bins, pad_mask
            )

        # 2. Create and apply MEM masks
        mask_positions, mask_types = self.mem.create_masks(
            B, S, pad_mask, self.mask_prob
        )

        # Get event embeddings then apply masking at the embedding level
        event_embs = self.encoder.event_encoder(cat_ids, num_vals, dur_bins, pad_mask)
        masked_event_embs = self.mem.apply_masks(event_embs, mask_positions, mask_types)

        # 3. Run sequence encoder on masked embeddings
        seq_embs = self.encoder.forward_from_event_embeddings(
            masked_event_embs, pad_mask
        )

        # 4. Compute all losses
        mem_losses = self.mem.compute_loss(
            seq_embs, mask_positions, cat_ids, num_vals, dur_bins
        )

        mhf_targets = self.mhf.compute_targets(
            clean_event_embs, timestamps, pad_mask
        )
        mhf_losses = self.mhf.compute_loss(seq_embs, mhf_targets)

        dur_losses = self.dur.compute_loss(seq_embs, dur_bins, pad_mask)

        # 5. Weighted total
        total_loss = (
            self.weights["mem"] * mem_losses["mem_loss"]
            + self.weights["mhf"] * mhf_losses["mhf_loss"]
            + self.weights["dur"] * dur_losses["dur_loss"]
        )

        result = {"loss": total_loss}
        result.update(mem_losses)
        result.update(mhf_losses)
        result.update(dur_losses)
        return result
