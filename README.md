# SEAM — Sequence Embedding Analytics Model

A self-supervised transformer encoder that learns dense user representations from raw product event streams, replacing hand-crafted feature pipelines for churn prediction and behavioral segmentation.

Inspired by [Foundation AI Models for Product Analytics](https://motifanalytics.medium.com/foundation-ai-models-for-product-analytics-8905ed524fb2) (Motif Analytics / GLEAM).

## The Problem

Traditional product analytics requires manually engineering features from raw event data before any ML model can use them. This creates an information bottleneck: analysts must decide upfront which aggregations matter (e.g., "number of logins in the last 7 days"), discarding the sequential structure and temporal patterns in user behavior. Every new hypothesis requires a new round of feature engineering.

## How SEAM Solves It

SEAM encodes raw event sequences directly into fixed-length vector representations using a two-stage architecture:

1. **Event Encoder** — Each event (a row of categorical, numeric, and temporal features) is independently embedded and fused via multi-head self-attention into a single 256-dimensional vector.
2. **Sequence Encoder** — A transformer encoder processes the ordered sequence of event embeddings, capturing dependencies across a user's full behavioral history. Mean pooling produces a single embedding per sequence step.

The result is a dense embedding for each user at each point in their event history. These embeddings can be used directly for downstream tasks — clustering, classification, nearest-neighbor retrieval, or visualization — without any manual feature engineering.

### Key design choices

- **Deterministic hashing** for categorical tokenization (SHA-256 mod vocab size) — no fitted tokenizer required
- **Sinusoidal temporal encoding** preserves continuous time information
- **Zero dropout** for deterministic, reproducible embeddings
- **Configurable columns** — bring your own categorical, numeric, and temporal fields

## Installation

```bash
pip install poetry
poetry install
```

## Usage

### 1. Prepare your data

SEAM expects a pandas DataFrame with an `actor` column (user ID), a timestamp column, and any mix of categorical/numeric features.

```python
import pandas as pd

df = pd.read_parquet("Motiflix extended.parquet")
df = df.rename(columns={"name": "event_name", "ts": "timestamp"})
```

### 2. Define your columns

```python
categorical_columns = [
    "event_name", "browser", "app", "country", "language",
    "experiment", "variant", "category", "video_quality",
    "subtitles", "title",
]

numeric_columns = [
    "movies_number", "position", "rating", "movie_duration",
    "volume", "search_results",
]

temporal_columns = ["timestamp"]  # optional, omit if not using temporal encoding
```

### 3. Encode sequences

```python
from encoder_v2 import EventSequenceEncoder, log_embeddings_to_tensorboard

encoder = EventSequenceEncoder(
    categorical_columns=categorical_columns,
    numeric_columns=numeric_columns,
    embedding_dim=256,
    num_layers=2,
    num_heads=4,
)

embeddings, metadata, metadata_header = encoder.encode_all_progressive_sequences(df)
```

### 4. Visualize with TensorBoard

```python
log_embeddings_to_tensorboard(embeddings, metadata, metadata_header, log_dir="./runs")
```

```bash
tensorboard --logdir=runs
```

Open the **Projector** tab to explore user embeddings in 2D/3D (PCA, t-SNE, UMAP).

## Architecture

```
Raw Event (pd.Series)
    │
    ├── Categorical features ──► SHA-256 hash ──► nn.Embedding(10000, 256)
    ├── Numeric features ──────► nn.Linear(n, 256)
    └── Temporal features ─────► Sinusoidal encoding ──► nn.Linear(64, 256)
                                        │
                                        ▼
                              Multi-Head Self-Attention (fusion)
                                        │
                                        ▼
                              Event Embedding (256-d)
                                        │
                            ┌───────────┼───────────┐
                            │     Sequence of N      │
                            │    event embeddings     │
                            └───────────┬───────────┘
                                        │
                                        ▼
                              Transformer Encoder
                              (2 layers, 4 heads)
                                        │
                                        ▼
                                Mean Pooling
                                        │
                                        ▼
                            Sequence Embedding (256-d)
```
