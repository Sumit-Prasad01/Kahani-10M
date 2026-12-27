from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

NormType = Literal["rmsnorm", "layernorm"]
PosType = Literal["rope", "learned", "sinusoidal"]
MLPType = Literal["swiglu", "gelu", "moe", "hybrid"]


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    context_len: int
    dropout: float = 0.0
    n_kv_heads: int | None = None
    norm: NormType = "rmsnorm"
    norm_eps: float = 1e-8
    pos: PosType = "rope"
    rope_base: float = 10000.0
    mlp: MLPType = "swiglu"
    tie_embeddings: bool = True
    bias: bool = False
    sliding_window: int | None = None
    attention_sink: int = 0
    moe_n_experts: int = 4
    moe_top_k: int = 1
    moe_aux_coef: float = 0.01
    moe_z_loss_coef: float = 0.001
    moe_router_jitter: float = 0.0
    moe_capacity_factor: float | None = 1.25
    moe_balance_bias_rate: float = 0.0
    hybrid_alpha: float = 0.5

    def __post_init__(self) -> None:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        self.validate()

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        head_dim = self.d_model // self.n_heads
        if self.pos == "rope" and head_dim % 2 != 0:
            raise ValueError("head_dim must be even when pos='rope'")
        if self.norm not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unsupported norm: {self.norm}")
        if self.pos not in ("rope", "learned", "sinusoidal"):
            raise ValueError(f"Unsupported pos: {self.pos}")
        if self.mlp not in ("swiglu", "gelu", "moe", "hybrid"):
            raise ValueError(f"Unsupported mlp: {self.mlp}")
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError("sliding_window must be positive or None")
        if self.attention_sink < 0:
            raise ValueError("attention_sink must be >= 0")
        if self.mlp in ("moe", "hybrid"):
            if not (1 <= self.moe_top_k <= self.moe_n_experts):
                raise ValueError("moe_top_k must be in [1, moe_n_experts]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DataConfig:
    repo_id: str
    train_filename: str
    valid_filename: str
    raw_dir: str
    interim_dir: str
    processed_dir: str
    manifest_path: str
    train_max_bytes: int
    val_max_bytes: int
    test_max_bytes: int
    download_margin_bytes: int
    story_separator: str
    seed: int
    unicode_norm: str = "NFC"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TokenizerConfig:
    vocab_size: int
    min_frequency: int
    special_tokens: list[str]
    output_dir: str
    train_text_path: str
    val_text_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    run_name: str
    model_config_path: str | None
    train_bin: str
    val_bin: str
    manifest_path: str
    tokenizer_type: Literal["bpe", "byte"]
    tokenizer_dir: str | None
    out_dir: str
    tracking_uri: str
    seed: int
    precision: Literal["bf16", "fp16", "fp32"]
    tf32: bool
    fused_adamw: bool
    gradient_checkpointing: bool
    micro_batch: int
    grad_accum: int
    epochs: int
    max_steps: int | None
    lr: float
    warmup_frac: float
    min_lr_ratio: float
    weight_decay: float
    beta1: float
    beta2: float
    eps: float
    grad_clip: float
    num_workers: int
    log_every: int
    eval_every: int
    eval_batches: int
    save_every: int
    early_stop_patience: int
    log_best_checkpoint: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
