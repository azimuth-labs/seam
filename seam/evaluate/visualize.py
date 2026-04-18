"""Visualization utilities for SEAM embeddings."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter


def log_embeddings_to_tensorboard(
    embeddings_per_actor: dict[str, list[torch.Tensor]],
    metadata_per_actor: dict[str, list[list[str]]],
    metadata_header: list[str],
    log_dir: str = "./runs",
) -> None:
    """Write per-actor and combined embeddings to TensorBoard projector."""
    writer = SummaryWriter(log_dir=log_dir)

    for actor, embeddings in embeddings_per_actor.items():
        embedding_tensor = torch.cat(embeddings, dim=0)
        metadata = metadata_per_actor[actor]
        writer.add_embedding(
            mat=embedding_tensor,
            metadata=metadata,
            metadata_header=metadata_header,
            tag=f"EventEmbeddings_actor_{actor}",
        )

    # Combined view
    all_embeddings = []
    all_metadata = []
    for actor, embeddings in embeddings_per_actor.items():
        all_embeddings.extend(embeddings)
        all_metadata.extend(metadata_per_actor[actor])

    if all_embeddings:
        embedding_tensor = torch.cat(all_embeddings, dim=0)
        writer.add_embedding(
            mat=embedding_tensor,
            metadata=all_metadata,
            metadata_header=metadata_header,
            tag="EventEmbeddings_all_actors",
        )

    writer.close()


def plot_umap_projection(
    embeddings: np.ndarray,
    labels: np.ndarray | None = None,
    title: str = "UMAP Projection",
    save_path: str | None = None,
) -> None:
    """Create a UMAP 2D projection of embeddings, colored by labels."""
    from umap import UMAP

    reducer = UMAP(n_components=2, random_state=42, n_neighbors=15)
    projection = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    if labels is not None:
        unique_labels = np.unique(labels)
        for lab in unique_labels[:20]:  # Limit legend entries
            mask = labels == lab
            ax.scatter(
                projection[mask, 0], projection[mask, 1],
                label=str(lab), alpha=0.5, s=8,
            )
        ax.legend(fontsize=8, markerscale=3)
    else:
        ax.scatter(projection[:, 0], projection[:, 1], alpha=0.5, s=8)

    ax.set_title(title)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(
    train_losses: list[float],
    val_losses: list[float],
    title: str = "Pretraining Loss",
    save_path: str | None = None,
) -> None:
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(train_losses, label="Train", linewidth=1.5)
    ax.plot(val_losses, label="Validation", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
