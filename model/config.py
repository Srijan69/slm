"""
model/config.py
---------------
Central config dataclass. Loaded from YAML, passed everywhere.
Never hardcode hyperparameters in model files — always read from here.
"""

from dataclasses import dataclass
from typing import Optional
import yaml


@dataclass
class ModelConfig:
    # ── Architecture ────────────────────────────────────────────
    vocab_size: int = 8000
    context_length: int = 512
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2        # Grouped Query Attention heads
    ffn_hidden_mult: float = 2.667
    dropout: float = 0.0

    # ── Memory ──────────────────────────────────────────────────
    # Trade compute for memory: recompute activations in backward
    # instead of storing them. Essential for the 300M config on 15.7GB RAM.
    use_gradient_checkpointing: bool = False

    # ── Normalization ───────────────────────────────────────────
    rms_norm_eps: float = 1e-5

    # ── Positional Encoding ─────────────────────────────────────
    rope_theta: float = 10000.0

    # ── Derived (computed, do not set manually) ─────────────────
    @property
    def head_dim(self) -> int:
        """Dimension per attention head."""
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        return self.d_model // self.n_heads

    @property
    def ffn_hidden(self) -> int:
        """SwiGLU hidden size, rounded up to nearest multiple of 64 (hardware efficiency)."""
        raw = int(self.d_model * self.ffn_hidden_mult)
        return ((raw + 63) // 64) * 64

    @property
    def n_groups(self) -> int:
        """Number of query groups in GQA."""
        assert self.n_heads % self.n_kv_heads == 0, \
            f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
        return self.n_heads // self.n_kv_heads

    def validate(self):
        """Run sanity checks. Call this after loading from YAML."""
        _ = self.head_dim   # triggers the divisibility assert
        _ = self.n_groups   # triggers the divisibility assert
        assert self.n_kv_heads <= self.n_heads, \
            "n_kv_heads can't be greater than n_heads"
        print(f"[Config] Model: {self.param_count_str()}")

    def param_count_str(self) -> str:
        """Rough parameter estimate for display."""
        # Embedding + output projection
        embed = self.vocab_size * self.d_model * 2
        # Attention per layer: Q, K, V, O projections
        attn = (self.n_heads * self.head_dim * self.d_model      # Q
              + self.n_kv_heads * self.head_dim * self.d_model   # K
              + self.n_kv_heads * self.head_dim * self.d_model   # V
              + self.d_model * self.d_model)                     # O
        # FFN per layer: gate, up, down projections
        ffn = (self.d_model * self.ffn_hidden * 3)
        # RMSNorm: tiny, ignore
        total = embed + self.n_layers * (attn + ffn)
        if total >= 1e9:
            return f"{total/1e9:.1f}B params"
        elif total >= 1e6:
            return f"{total/1e6:.1f}M params"
        else:
            return f"{total/1e3:.1f}K params"


@dataclass
class TrainingConfig:
    batch_size: int = 32
    gradient_accumulation: int = 4
    max_steps: int = 10000
    eval_interval: int = 500
    save_interval: int = 1000
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    optimizer: str = "adamw"
    betas: tuple = (0.9, 0.95)
    eps: float = 1e-8


@dataclass
class DataConfig:
    dataset: str = "wikitext-tiny"        # key into data.download.DATASET_OPTIONS
    dataset_config: Optional[str] = None  # informational (encoded in DATASET_OPTIONS)
    train_split: str = "train"
    val_split: str = "validation"
    cache_dir: str = "./data/cache"
    processed_dir: str = "./data/processed"
    # Cap the number of corpus lines used to train the BPE tokenizer
    # (merge training is O(unique words × merges) — full corpus is overkill).
    tokenizer_train_lines: Optional[int] = None


@dataclass
class SLMConfig:
    """Top-level config that holds everything."""
    model: ModelConfig
    training: TrainingConfig
    data: DataConfig = None
    experiment_name: str = "slm-v1"
    seed: int = 42
    use_amp: bool = False
    use_wandb: bool = False
    tokenizer_path: str = "./checkpoints/tokenizer.json"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"

    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()

    @classmethod
    def from_yaml(cls, path: str) -> "SLMConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)

        model_cfg = ModelConfig(**raw.get("model", {}))
        train_cfg = TrainingConfig(**raw.get("training", {}))
        data_cfg = DataConfig(**(raw.get("data", {}) or {}))
        exp = raw.get("experiment", {})
        paths = raw.get("paths", {}) or {}

        cfg = cls(
            model=model_cfg,
            training=train_cfg,
            data=data_cfg,
            experiment_name=exp.get("name", "slm-v1"),
            seed=exp.get("seed", 42),
            use_amp=exp.get("use_amp", False),
            use_wandb=exp.get("use_wandb", False),
            tokenizer_path=paths.get("tokenizer_path", "./checkpoints/tokenizer.json"),
            checkpoint_dir=paths.get("checkpoint_dir", "./checkpoints"),
            log_dir=paths.get("log_dir", "./logs"),
        )
        cfg.model.validate()
        return cfg


# ── Quick test ───────────────────────────────────────────────
if __name__ == "__main__":
    cfg = ModelConfig()
    cfg.validate()
    print(f"  head_dim   : {cfg.head_dim}")
    print(f"  ffn_hidden : {cfg.ffn_hidden}")
    print(f"  n_groups   : {cfg.n_groups}")
