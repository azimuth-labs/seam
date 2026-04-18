"""Pydantic configuration models for SEAM."""

from pydantic import BaseModel, Field


class ColumnConfig(BaseModel):
    """Defines which DataFrame columns map to categorical, numeric, and temporal features."""

    categorical: list[str] = [
        "event_name",
        "browser",
        "app",
        "country",
        "language",
        "experiment",
        "variant",
        "category",
        "video_quality",
        "subtitles",
        "title",
    ]
    numeric: list[str] = [
        "movies_number",
        "position",
        "rating",
        "movie_duration",
        "volume",
        "search_results",
    ]
    temporal: list[str] = ["timestamp"]
    actor: str = "actor"
    timestamp: str = "timestamp"


class EncoderConfig(BaseModel):
    """Architecture hyperparameters for the event and sequence encoders."""

    embedding_dim: int = 256
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    vocab_size: int = 10_000
    max_seq_len: int = 512


class DurationBinConfig(BaseModel):
    """Logarithmic duration bin configuration as described in the GLEAM paper."""

    num_bins: int = 32
    min_seconds: float = 1.0
    max_seconds: float = 2_592_000.0  # 30 days
    scale_factor: float = 2.5


class PretrainConfig(BaseModel):
    """Pretraining hyperparameters."""

    # Data
    batch_size: int = 32
    max_seq_len: int = 512
    train_split: float = 0.8

    # Masked Event Modeling
    mem_mask_prob: float = 0.15

    # Multi-Horizon Forecasting (horizons in minutes)
    forecast_horizons: list[int] = Field(
        default_factory=lambda: [5, 30, 120, 1440]
    )

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    max_epochs: int = 50
    patience: int = 5
    gradient_clip: float = 1.0

    # Loss weights
    mem_weight: float = 1.0
    mhf_weight: float = 1.0
    dur_weight: float = 0.5

    # Logging
    log_dir: str = "./runs"
    checkpoint_dir: str = "./checkpoints"
    log_every_n_steps: int = 50
    eval_every_n_steps: int = 500


class DownstreamConfig(BaseModel):
    """Fine-tuning configuration for downstream tasks."""

    task: str = "next_event"
    learning_rate: float = 5e-5
    epochs: int = 20
    freeze_encoder: bool = True
    batch_size: int = 32
