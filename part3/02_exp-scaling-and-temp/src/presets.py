"""Model size presets and shared path helpers for Part 3 Exp 02 (Scaling + Overfitting + Temp).

Reuses the verified Korean Wiki BPE 32,768 dataset and `ModernGPT` architecture from
`part3/01_exp-ko-wiki-tf` so the ONLY controlled variable across Tiny / Medium / Large
is model capacity (width d_model, depth n_layers, heads n_heads, FFN d_ff), keeping
head_dim=64, vocab_size=32,768, block_size=256, and modern recipe components fixed.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

EXP02_DIR = Path(__file__).resolve().parents[1]
EXP01_DIR = EXP02_DIR.parent / "01_exp-ko-wiki-tf"
EXP01_SRC = EXP01_DIR / "src"

if str(EXP01_SRC) not in sys.path:
    sys.path.insert(0, str(EXP01_SRC))

from model_tf import ModernGPT, TransformerConfig  # noqa: E402

SHARED_DATASET_DIR = EXP01_DIR / "dataset"
SHARED_TOKENIZER_PATH = EXP01_DIR / "tokenizer" / "ko_wiki_bpe_32768.json"
MEDIUM_EXP01_CKPT_DIR = EXP01_DIR / "checkpoints" / "tf_exp01"
MEDIUM_EXP01_LOG_PATH = EXP01_DIR / "logs" / "tf_exp01" / "metrics.jsonl"


@dataclass(frozen=True)
class ModelPreset:
    name: str
    run_name: str
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    default_lr: float
    default_min_lr: float
    warmup_steps: int
    description: str

    def to_config(
        self,
        *,
        vocab_size: int = 32_768,
        block_size: int = 256,
        z_loss_coef: float = 1e-4,
    ) -> TransformerConfig:
        return TransformerConfig(
            vocab_size=vocab_size,
            block_size=block_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            tie_weights=True,
            z_loss_coef=z_loss_coef,
        )


PRESETS: dict[str, ModelPreset] = {
    "tiny": ModelPreset(
        name="tiny",
        run_name="tf_exp02_tiny",
        d_model=192,
        n_layers=6,
        n_heads=3,
        d_ff=512,
        default_lr=1.5e-3,
        default_min_lr=1.5e-4,
        warmup_steps=1000,
        description="Small capacity baseline (~8.95M total / ~2.66M non-emb) to observe underfitting.",
    ),
    "medium": ModelPreset(
        name="medium",
        run_name="tf_exp01",
        d_model=384,
        n_layers=12,
        n_heads=6,
        d_ff=1024,
        default_lr=1.0e-3,
        default_min_lr=1.0e-4,
        warmup_steps=1000,
        description="Completed Exp 01 reference (33.83M total / 21.24M non-emb).",
    ),
    "large": ModelPreset(
        name="large",
        run_name="tf_exp02_large",
        d_model=640,
        n_layers=14,
        n_heads=10,
        d_ff=1728,
        default_lr=6.0e-4,
        default_min_lr=6.0e-5,
        warmup_steps=1000,
        description="Scaled-up model (~90.4M total / ~69.4M non-emb) for scaling & overfitting study.",
    ),
}


def preset_summary() -> list[dict]:
    rows = []
    for key in ("tiny", "medium", "large"):
        p = PRESETS[key]
        cfg = p.to_config()
        model = ModernGPT(cfg)
        counts = model.parameter_breakdown()
        rows.append(
            {
                **asdict(p),
                "head_dim": cfg.head_dim,
                "total_params": counts["total"],
                "embedding_params": counts["embedding"],
                "non_embedding_params": counts["non_embedding"],
            }
        )
    return rows


if __name__ == "__main__":
    for row in preset_summary():
        print(
            f"{row['name']:6s} | d={row['d_model']:3d} L={row['n_layers']:2d} "
            f"H={row['n_heads']:2d} (hd={row['head_dim']}) ff={row['d_ff']:4d} | "
            f"total={row['total_params']:10,} ({row['total_params']/1e6:5.2f}M) | "
            f"non-emb={row['non_embedding_params']:10,} ({row['non_embedding_params']/1e6:5.2f}M) | "
            f"lr={row['default_lr']:.1e}"
        )
