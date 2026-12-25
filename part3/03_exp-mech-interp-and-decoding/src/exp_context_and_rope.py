"""Exp A2: Context Position-wise Loss (pos 0..255) & RoPE Length Extrapolation (256..512).

Evaluates Tiny (8.95M), Medium (33.83M), and Large (90.38M) on real continuous single
paragraphs from Korean Wikipedia `val.bin` (no mid-sequence `<bos>` resets):
1. In-context position loss `pos = 0..255` on single paragraphs of len >= 257
   (quantifies how much deeper context past Part 2's 8-token horizon reduces CE loss)
2. RoPE extrapolation `pos = 0..511` on single paragraphs of len >= 513 by dynamically
   extending `precompute_rope_freqs(512, ...)` with unchanged trained weights.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

EXP03_DIR = Path(__file__).resolve().parents[1]
PART3_DIR = EXP03_DIR.parent
EXP01_SRC = PART3_DIR / "01_exp-ko-wiki-tf" / "src"
if str(EXP01_SRC) not in sys.path:
    sys.path.insert(0, str(EXP01_SRC))

from data import BOS_ID, EOS_ID  # noqa: E402
from model_tf import ModernGPT, TransformerConfig, precompute_rope_freqs  # noqa: E402
from train import resolve_device  # noqa: E402

VAL_BIN_PATH = PART3_DIR / "01_exp-ko-wiki-tf/dataset/val.bin"
CHECKPOINTS = {
    "tiny": PART3_DIR / "02_exp-scaling-and-temp/checkpoints/tf_exp02_tiny/best.pt",
    "medium": PART3_DIR / "01_exp-ko-wiki-tf/checkpoints/tf_exp01/best.pt",
    "large": PART3_DIR / "02_exp-scaling-and-temp/checkpoints/tf_exp02_large/best.pt",
}


def extract_long_paragraphs(val_bin: Path, min_len: int, max_docs: int) -> np.ndarray:
    """Return array of shape (N, min_len) uint16 from continuous single paragraphs."""
    tokens = np.memmap(val_bin, dtype=np.uint16, mode="r")
    bos_positions = np.flatnonzero(tokens == BOS_ID)
    docs: list[np.ndarray] = []
    n_bos = len(bos_positions)
    for i in range(n_bos):
        start = int(bos_positions[i])
        end = int(bos_positions[i + 1]) if i + 1 < n_bos else len(tokens)
        span_len = end - start
        if span_len >= min_len:
            seg = np.array(tokens[start : start + min_len], dtype=np.int64)
            # Ensure no EOS/BOS inside input tokens [1:min_len-1]
            if not np.any((seg[1 : min_len - 1] == BOS_ID) | (seg[1 : min_len - 1] == EOS_ID)):
                docs.append(seg)
                if len(docs) >= max_docs:
                    break
    return np.stack(docs, axis=0) if docs else np.empty((0, min_len), dtype=np.int64)


@torch.no_grad()
def forward_arbitrary_len(model: ModernGPT, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = idx.size(1)
    x = model.tok_emb(idx)
    c = cos[:, :, :T, :]
    s = sin[:, :, :T, :]
    for blk in model.blocks:
        x = blk(x, c, s, attn_mask=None)
    x = model.final_norm(x)
    return model.lm_head(x)


def eval_position_losses(
    model: ModernGPT,
    docs: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> list[float]:
    cfg = model.cfg
    cos, sin = precompute_rope_freqs(seq_len, cfg.head_dim, cfg.rope_theta, device=device)
    loss_sum = torch.zeros(seq_len, dtype=torch.float64)
    n_docs = len(docs)

    for start in range(0, n_docs, batch_size):
        chunk = torch.from_numpy(docs[start : start + batch_size]).to(device)
        x = chunk[:, :seq_len]
        y = chunk[:, 1 : seq_len + 1]
        logits = forward_arbitrary_len(model, x, cos, sin)
        B = x.size(0)
        ce = F.cross_entropy(
            logits.float().reshape(-1, cfg.vocab_size),
            y.reshape(-1),
            reduction="none",
        ).view(B, seq_len)
        loss_sum += ce.sum(dim=0).cpu().double()

    return [round(float(v), 4) for v in (loss_sum / n_docs).tolist()]


def bin_average(vals: list[float], bin_size: int = 8) -> list[dict[str, float]]:
    out = []
    for i in range(0, len(vals), bin_size):
        chunk = vals[i : i + bin_size]
        out.append({"pos_mid": i + len(chunk) / 2.0, "ce": round(sum(chunk) / len(chunk), 4)})
    return out


def main() -> None:
    device = resolve_device("auto")
    print(f"[EXP A2] Device: {device}")

    docs_256 = extract_long_paragraphs(VAL_BIN_PATH, min_len=257, max_docs=256)
    docs_512 = extract_long_paragraphs(VAL_BIN_PATH, min_len=513, max_docs=128)
    print(f"[DATA] Extracted {len(docs_256)} single-paragraphs >=257 tok, {len(docs_512)} single-paragraphs >=513 tok")

    results: dict[str, Any] = {
        "meta": {
            "n_docs_256": int(len(docs_256)),
            "n_docs_512": int(len(docs_512)),
            "trained_ctx": 256,
            "extrapolation_ctx": 512,
        },
        "models": {},
    }

    for name, path in CHECKPOINTS.items():
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = TransformerConfig(**ckpt["config"])
        model = ModernGPT(cfg).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        bs_256 = 16 if name != "large" else 8
        bs_512 = 8 if name != "large" else 4

        pos_256 = eval_position_losses(model, docs_256, seq_len=256, batch_size=bs_256, device=device)
        pos_512 = eval_position_losses(model, docs_512, seq_len=512, batch_size=bs_512, device=device)

        # Key region summaries
        def mean_slice(arr: list[float], a: int, b: int) -> float:
            return round(sum(arr[a:b]) / (b - a), 4)

        summary_256 = {
            "pos_0_7": mean_slice(pos_256, 0, 8),
            "pos_8_31": mean_slice(pos_256, 8, 32),
            "pos_32_63": mean_slice(pos_256, 32, 64),
            "pos_64_127": mean_slice(pos_256, 64, 128),
            "pos_128_255": mean_slice(pos_256, 128, 256),
            "gain_pos8_to_255": round(mean_slice(pos_256, 0, 8) - mean_slice(pos_256, 128, 256), 4),
            "gain_pos32_to_255": round(mean_slice(pos_256, 8, 32) - mean_slice(pos_256, 128, 256), 4),
        }
        summary_512 = {
            "in_ctx_128_255": mean_slice(pos_512, 128, 256),
            "extrap_256_287": mean_slice(pos_512, 256, 288),
            "extrap_288_351": mean_slice(pos_512, 288, 352),
            "extrap_352_447": mean_slice(pos_512, 352, 448),
            "extrap_448_511": mean_slice(pos_512, 448, 512),
        }

        results["models"][name] = {
            "checkpoint_step": ckpt.get("step"),
            "pos_256": pos_256,
            "pos_256_binned8": bin_average(pos_256, 8),
            "summary_256": summary_256,
            "pos_512": pos_512,
            "pos_512_binned8": bin_average(pos_512, 8),
            "summary_512": summary_512,
        }
        print(
            f"[{name.upper():6s}] ctx256: [0..7]={summary_256['pos_0_7']:.3f} -> [8..31]={summary_256['pos_8_31']:.3f} "
            f"-> [128..255]={summary_256['pos_128_255']:.3f} | "
            f"RoPE extrap: [256..287]={summary_512['extrap_256_287']:.3f} -> [352..447]={summary_512['extrap_352_447']:.3f} -> [448..511]={summary_512['extrap_448_511']:.3f}"
        )

        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    out_path = EXP03_DIR / "reports/exp03_context_rope.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
