# SEAM — Sequence Embedding Analytics Model

A self-supervised transformer encoder that learns dense user representations from raw product event streams, replacing hand-crafted feature pipelines for churn prediction, behavioral segmentation, and more.

Inspired by [Foundation AI Models for Product Analytics](https://motifanalytics.medium.com/foundation-ai-models-for-product-analytics-8905ed524fb2) (Motif Analytics / GLEAM).

## How It Works

SEAM encodes raw event sequences into fixed-length vector representations using a two-stage architecture, then learns meaningful structure through three self-supervised pretraining objectives:

1. **Event Encoder** — Each event's categorical, numeric, and duration features are independently embedded and fused via multi-head self-attention into a single vector.
2. **Sequence Encoder** — A causal transformer processes the ordered sequence of event embeddings, producing one contextual embedding per position.
3. **Self-Supervised Pretraining** — Three objectives train the model without labeled data:
   - **Masked Event Modeling** — reconstruct randomly masked events from context
   - **Multi-Horizon Forecasting** — predict future event summaries at 5min, 30min, 2hr, and 1day horizons
   - **Duration Prediction** — predict the time gap until the next event

The result: dense embeddings that capture user behavioral patterns, temporal dynamics, and session structure — usable for clustering, classification, nearest-neighbor retrieval, or visualization without manual feature engineering.

## Installation

```bash
uv sync --all-extras
```

## Quick Start

### 1. Pretrain

SEAM expects a parquet file with an `actor` column (user ID), a timestamp column, and any mix of categorical/numeric features. If your columns have different names, use a config file with `rename_columns`.

```bash
# With defaults (works with the included Motiflix dataset)
uv run python -m scripts.pretrain \
    --data "Motiflix extended.parquet" \
    --config config.json

# Minimal run for testing
uv run python -m scripts.pretrain \
    --data "Motiflix extended.parquet" \
    --config config.json \
    --seed 42
```

Create a `config.json` to configure columns and hyperparameters:

```json
{
    "rename_columns": {"name": "event_name", "ts": "timestamp"},
    "columns": {
        "categorical": ["event_name", "browser", "app", "country", "language",
                         "experiment", "variant", "category", "video_quality",
                         "subtitles", "title"],
        "numeric": ["movies_number", "position", "rating", "movie_duration",
                     "volume", "search_results"],
        "temporal": ["timestamp"]
    },
    "encoder": {
        "embedding_dim": 256,
        "num_heads": 4,
        "num_layers": 2,
        "max_seq_len": 128
    },
    "duration": {
        "num_bins": 32
    },
    "pretrain": {
        "batch_size": 16,
        "max_seq_len": 128,
        "max_epochs": 50,
        "learning_rate": 1e-4,
        "forecast_horizons": [5, 30, 120, 1440],
        "log_dir": "./runs",
        "checkpoint_dir": "./checkpoints"
    }
}
```

Any field you omit uses the default from `seam/config.py`. Omit `rename_columns` entirely if your data already uses `event_name`, `timestamp`, and `actor` as column names.

Pretraining logs to TensorBoard:

```bash
tensorboard --logdir ./runs
```

### 2. Evaluate

After pretraining, evaluate embedding quality:

```bash
uv run python -m scripts.evaluate \
    --checkpoint checkpoints/best.pt \
    --data "Motiflix extended.parquet" \
    --output-dir ./eval_output \
    --max-actors 200
```

This computes:
- **Isotropy** — how uniformly embeddings use the vector space (lower = better)
- **Temporal coherence** — adjacent embeddings more similar than distant ones
- **Clustering coherence** — silhouette score and k-means inertia
- **k-NN label accuracy** — whether nearest neighbors share labels

It also generates a UMAP projection saved to `eval_output/umap_projection.png`.

The evaluate script auto-detects `config.json` from the checkpoint directory, or you can pass `--config` explicitly.

### 3. Fine-tune on downstream tasks

Use the pretrained encoder as a feature backbone for supervised tasks:

```bash
# Next-event prediction
uv run python -m scripts.finetune \
    --checkpoint checkpoints/best.pt \
    --task next_event \
    --data "Motiflix extended.parquet" \
    --epochs 20 \
    --freeze-encoder

# Churn classification
uv run python -m scripts.finetune \
    --checkpoint checkpoints/best.pt \
    --task churn \
    --data "Motiflix extended.parquet"

# Retention regression (event count prediction)
uv run python -m scripts.finetune \
    --checkpoint checkpoints/best.pt \
    --task retention \
    --data "Motiflix extended.parquet"
```

Available tasks:
| Task | Head | Loss | Input |
|------|------|------|-------|
| `next_event` | Linear(dim, vocab) | Cross-entropy | Per-position embedding |
| `churn` | MLP(dim, 1) | Binary CE | Last sequence embedding |
| `retention` | MLP(dim, 1) | MSE | Last sequence embedding |

## Using the encoder in Python

```python
import pandas as pd
from seam.config import ColumnConfig, EncoderConfig, DurationBinConfig
from seam.encoder import EventSequenceEncoder

# Configure
columns = ColumnConfig(
    categorical=["event_name", "browser", "country"],
    numeric=["rating", "movie_duration"],
)
config = EncoderConfig(embedding_dim=256)

# Build encoder and load pretrained weights
encoder = EventSequenceEncoder(config, columns)
# ... load checkpoint weights here ...

# Encode from a DataFrame
df = pd.read_parquet("your_data.parquet")
embeddings_by_actor = encoder.encode_progressive_from_dataframe(df)

# embeddings_by_actor["user_123"] is a (num_events, 256) tensor
```

## Architecture

```
Raw Event
    |
    +-- Categorical features --> SHA-256 hash --> nn.Embedding(10000, dim)
    +-- Numeric features -----> nn.Linear(n, dim)
    +-- Duration bin ----------> nn.Embedding(num_bins, dim)
                                      |
                                      v
                            Multi-Head Self-Attention (fusion)
                                      |
                                      v
                              LayerNorm + Projection
                                      |
                                      v
                            Event Embedding (dim-d)
                                      |
                          +-----------+-----------+
                          |   Sequence of N event  |
                          |      embeddings        |
                          +-----------+-----------+
                                      |
                                      v
                            Causal Transformer Encoder
                            (N layers, M heads)
                                      |
                                      v
                          Sequence Embeddings (dim-d)
                          one per position, i attends to 1..i

                              PRETRAINING OBJECTIVES
                          +---------------------------+
                          |                           |
                    Masked Event        Multi-Horizon        Duration
                    Modeling            Forecasting          Prediction
                    (reconstruct        (predict future      (predict time
                     masked events)      at 4 timescales)     to next event)
```

## Project Structure

```
seam/
    config.py           # Pydantic configuration models
    utils.py            # Hash, seed, device utilities
    duration.py         # Logarithmic inter-event duration binning
    encoder.py          # EventEncoder + EventSequenceEncoder
    dataset.py          # PyTorch Dataset, DataLoader, collation
    pretrain/
        objectives.py   # MEM, MHF, DurationPrediction, PretrainLoss
        trainer.py      # Training loop with checkpointing
    evaluate/
        metrics.py      # Clustering, k-NN, isotropy, temporal coherence
        visualize.py    # UMAP, TensorBoard, loss curves
    downstream/
        heads.py        # NextEvent, Churn, Retention task heads
        finetune.py     # Fine-tuning trainer
scripts/
    pretrain.py         # CLI: uv run python -m scripts.pretrain
    evaluate.py         # CLI: uv run python -m scripts.evaluate
    finetune.py         # CLI: uv run python -m scripts.finetune
tests/
    test_encoder.py     # Encoder shape, padding, causal masking
    test_dataset.py     # Dataset loading, splitting, collation
    test_duration.py    # Duration bin boundaries and assignment
    test_objectives.py  # Loss computation, gradient flow
```

## Development

```bash
# Install with dev dependencies
uv sync --all-extras

# Lint
uv run ruff check .

# Format
uv run ruff format .

# Test
uv run pytest
```

## Key Design Decisions

- **Deterministic hashing** (SHA-256 mod vocab) for categoricals — no fitted tokenizer, resilient to unseen values at inference
- **Logarithmic duration bins** (2.5x scaling) encode inter-event gaps from sub-second to multi-week on a compact 32-bin scale
- **Causal attention mask** replaces the original O(N^2) progressive re-encoding with a single O(N) forward pass
- **Event-level masking** (not field-level) prevents intra-event leakage during masked pretraining
- **Actor-level train/val split** prevents data leakage from seeing partial user histories in training
- **MPS-compatible** — runs on Apple Silicon (auto-detects MPS > CUDA > CPU)
