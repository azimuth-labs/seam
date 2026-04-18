"""Embedding quality metrics for evaluating pretrained SEAM models."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def compute_clustering_coherence(
    embeddings: np.ndarray,
    labels: np.ndarray,
    n_clusters: int = 10,
) -> dict[str, float]:
    """Evaluate clustering quality via K-means + silhouette score.

    Args:
        embeddings: (N, dim) numpy array
        labels: (N,) ground-truth labels for comparison
        n_clusters: number of K-means clusters

    Returns:
        Dict with silhouette_score and inertia.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(embeddings)

    sil = silhouette_score(embeddings, cluster_ids, sample_size=min(5000, len(embeddings)))

    return {
        "silhouette_score": float(sil),
        "inertia": float(kmeans.inertia_),
    }


def compute_nearest_neighbor_quality(
    embeddings: np.ndarray,
    labels: np.ndarray,
    k: int = 10,
) -> float:
    """k-NN label accuracy: fraction of k nearest neighbors sharing the same label.

    Higher values indicate that similar embeddings correspond to similar events.
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    nn.fit(embeddings)
    _, indices = nn.kneighbors(embeddings)

    # Exclude self (first neighbor)
    neighbor_indices = indices[:, 1:]
    neighbor_labels = labels[neighbor_indices]
    matches = (neighbor_labels == labels[:, None]).mean()
    return float(matches)


def compute_embedding_isotropy(embeddings: np.ndarray) -> float:
    """Measure how uniformly embeddings use the vector space.

    Returns average pairwise cosine similarity. Lower = more isotropic.
    A collapsed embedding space (all vectors similar) scores ~1.0.
    A well-distributed space scores closer to 0.
    """
    # Sample for efficiency
    n = min(2000, len(embeddings))
    idx = np.random.choice(len(embeddings), n, replace=False)
    sample = embeddings[idx]

    # Normalize
    norms = np.linalg.norm(sample, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    normed = sample / norms

    # Average pairwise cosine similarity (excluding diagonal)
    sim_matrix = normed @ normed.T
    np.fill_diagonal(sim_matrix, 0.0)
    avg_sim = sim_matrix.sum() / (n * (n - 1))
    return float(avg_sim)


def compute_temporal_coherence(
    embeddings_by_actor: dict[str, torch.Tensor],
    max_actors: int = 100,
) -> float:
    """Measure smoothness of embedding trajectories over time.

    For each actor, adjacent embeddings should be more similar than
    distant ones. Returns the average correlation between temporal
    distance and embedding distance.
    """
    correlations = []
    actors = list(embeddings_by_actor.keys())[:max_actors]

    for actor in actors:
        embs = embeddings_by_actor[actor]
        if isinstance(embs, torch.Tensor):
            embs = embs.detach().cpu().numpy()
        if len(embs) < 4:
            continue

        # Normalize
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        normed = embs / norms

        n = len(normed)
        # Adjacent similarity vs. distant similarity
        adjacent_sims = []
        distant_sims = []
        for i in range(n - 1):
            adjacent_sims.append(float(normed[i] @ normed[i + 1]))
        for i in range(n):
            for j in range(i + 3, min(i + 6, n)):
                distant_sims.append(float(normed[i] @ normed[j]))

        if adjacent_sims and distant_sims:
            # Higher = more temporally coherent
            correlations.append(np.mean(adjacent_sims) - np.mean(distant_sims))

    return float(np.mean(correlations)) if correlations else 0.0
