"""Unit tests for Part 3 Exp 02 presets and temperature sweep diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

EXP02_SRC = Path(__file__).resolve().parents[1] / "src"
if str(EXP02_SRC) not in sys.path:
    sys.path.insert(0, str(EXP02_SRC))

from presets import PRESETS, preset_summary  # noqa: E402
from model_tf import ModernGPT  # noqa: E402
from temp_sweep import distinct_n  # noqa: E402


def test_presets_have_monotone_capacity_and_fixed_head_dim() -> None:
    rows = preset_summary()
    names = [r["name"] for r in rows]
    assert names == ["tiny", "medium", "large"]

    for r in rows:
        assert r["head_dim"] == 64

    totals = [r["total_params"] for r in rows]
    non_embs = [r["non_embedding_params"] for r in rows]
    assert totals[0] < totals[1] < totals[2]
    assert non_embs[0] < non_embs[1] < non_embs[2]
    assert totals[1] == 33_827_712  # exact Exp 01 Medium parity
    assert totals[2] / totals[0] > 9.0  # >10x total capacity span


def test_tiny_and_large_forward_backward_smoke() -> None:
    for key in ("tiny", "large"):
        cfg = PRESETS[key].to_config(vocab_size=256, block_size=16)
        model = ModernGPT(cfg)
        x = torch.randint(4, 256, (2, 16))
        y = torch.randint(4, 256, (2, 16))
        logits, loss = model(x, targets=y)
        assert logits.shape == (2, 16, 256)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()


def test_distinct_n_bounds() -> None:
    assert distinct_n([1, 1, 1, 1, 1], n=2) == 0.25  # 1 unique bigram out of 4
    assert distinct_n([1, 2, 3, 4, 5], n=2) == 1.0
    assert distinct_n([], n=2) == 0.0
