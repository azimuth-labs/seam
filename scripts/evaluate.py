"""CLI entry point for evaluating pretrained SEAM embeddings.

Usage:
    uv run python -m scripts.evaluate \
        --checkpoint checkpoints/best.pt --data data.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from seam.config import ColumnConfig, DurationBinConfig, EncoderConfig, PretrainConfig
from seam.encoder import EventSequenceEncoder
from seam.evaluate.metrics import (
    compute_clustering_coherence,
    compute_embedding_isotropy,
    compute_nearest_neighbor_quality,
    compute_temporal_coherence,
)
from seam.evaluate.visualize import plot_umap_projection
from seam.pretrain.objectives import PretrainLoss
from seam.utils import get_device, seed_everything


def main():
    parser = argparse.ArgumentParser(description="Evaluate SEAM embeddings")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("--data", required=True, help="Path to parquet data")
    parser.add_argument(
        "--config", default=None, help="JSON config (auto-detected from checkpoint dir)"
    )
    parser.add_argument("--output-dir", default="./eval_output", help="Output directory")
    parser.add_argument("--max-actors", type=int, default=200)
    args = parser.parse_args()

    seed_everything(42)
    device = get_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    config_path = args.config
    if config_path is None:
        # Try to find config.json next to checkpoint
        config_path = Path(args.checkpoint).parent / "config.json"
    if Path(config_path).exists():
        with open(config_path) as f:
            overrides = json.load(f)
    else:
        overrides = {}

    columns = ColumnConfig(**overrides.get("columns", {}))
    enc_config = EncoderConfig(**overrides.get("encoder", {}))
    dur_config = DurationBinConfig(**overrides.get("duration", {}))
    pre_config = PretrainConfig(**overrides.get("pretrain", {}))
    rename_columns = overrides.get("rename_columns", None)

    # Load model
    encoder = EventSequenceEncoder(enc_config, columns, dur_config)
    loss_fn = PretrainLoss(encoder, enc_config, columns, dur_config, pre_config)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    loss_fn.load_state_dict(ckpt["model_state_dict"])
    loss_fn.eval()
    print(f"Loaded checkpoint from {args.checkpoint}")

    # Load data
    df = pd.read_parquet(args.data)
    if rename_columns:
        df = df.rename(columns=rename_columns)

    # Limit actors
    actors = df[columns.actor].unique()[: args.max_actors]
    df = df[df[columns.actor].isin(actors)]
    print(f"Evaluating on {len(actors)} actors, {len(df)} events")

    # Encode all actors
    embeddings_by_actor = encoder.encode_progressive_from_dataframe(df)

    # Flatten for metrics
    all_embs = []
    all_labels = []
    for actor_id, embs in embeddings_by_actor.items():
        all_embs.append(embs.numpy())
        # Use the last embedding's "step" as a proxy label (actor_id)
        all_labels.extend([actor_id] * len(embs))

    all_embs_np = np.concatenate(all_embs, axis=0)
    all_labels_np = np.array(all_labels)
    print(f"Total embeddings: {all_embs_np.shape}")

    # Metrics
    print("\n--- Embedding Quality Metrics ---")

    isotropy = compute_embedding_isotropy(all_embs_np)
    print(f"  Isotropy (avg cosine sim, lower=better): {isotropy:.4f}")

    temporal = compute_temporal_coherence(embeddings_by_actor)
    print(f"  Temporal coherence (higher=better): {temporal:.4f}")

    n_unique_labels = len(set(all_labels))
    if n_unique_labels >= 2:
        n_clusters = min(n_unique_labels, 20)
        clustering = compute_clustering_coherence(
            all_embs_np, all_labels_np, n_clusters=n_clusters
        )
        print(f"  Silhouette score: {clustering['silhouette_score']:.4f}")
        print(f"  K-means inertia: {clustering['inertia']:.2f}")

        knn_acc = compute_nearest_neighbor_quality(
            all_embs_np, all_labels_np, k=5
        )
        print(f"  k-NN label accuracy (k=5): {knn_acc:.4f}")

    # UMAP visualization
    print("\nGenerating UMAP projection...")
    plot_umap_projection(
        all_embs_np,
        labels=all_labels_np,
        title="SEAM Pretrained Embeddings",
        save_path=str(output_dir / "umap_projection.png"),
    )
    print(f"  Saved to {output_dir / 'umap_projection.png'}")


if __name__ == "__main__":
    main()
