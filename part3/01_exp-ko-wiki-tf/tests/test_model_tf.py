"""Regression & invariance tests for ModernGPT (Part 3 Transformer)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    IGNORE_INDEX,
    PAD_ID,
    build_causal_paragraph_mask,
)
from model_tf import ModernGPT, TransformerConfig, compute_loss_components  # noqa: E402


def test_default_exp01_parameter_count_weight_tying_and_z_loss_default() -> None:
    cfg = TransformerConfig()
    assert cfg.z_loss_coef == 1e-4

    model = ModernGPT(cfg)
    assert model.lm_head.weight is model.tok_emb.weight

    counts = model.parameter_breakdown()
    # Expected ~33.83M matching exp01 budget (d=384, L=12, H=6, d_ff=1024, tied)
    assert counts["total"] == 33_827_712
    assert counts["embedding"] == 32_768 * 384
    assert counts["non_embedding"] == 33_827_712 - 32_768 * 384


def test_inference_lm_head_optimization_and_return_all_logits() -> None:
    torch.manual_seed(0)
    cfg = TransformerConfig(
        vocab_size=256, block_size=16, d_model=64, n_layers=2, n_heads=4, d_ff=128
    )
    model = ModernGPT(cfg).eval()
    x = torch.tensor([[BOS_ID, 10, 11, 12, 13, 14]], dtype=torch.long)

    with torch.no_grad():
        last_logits, loss_last = model(x)
        all_logits, loss_all = model(x, return_all_logits=True)

    assert loss_last is None and loss_all is None
    assert last_logits.shape == (1, 1, 256)
    assert all_logits.shape == (1, 6, 256)
    assert torch.allclose(last_logits, all_logits[:, [-1], :], atol=1e-6)


def test_z_loss_exact_formula_and_clean_ce_separation() -> None:
    torch.manual_seed(7)
    cfg = TransformerConfig(
        vocab_size=128,
        block_size=16,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        z_loss_coef=1e-4,
    )
    model = ModernGPT(cfg).eval()

    x = torch.tensor(
        [[BOS_ID, 10, 11, EOS_ID, BOS_ID, 20, EOS_ID, PAD_ID]], dtype=torch.long
    )
    y = torch.tensor(
        [[10, 11, EOS_ID, IGNORE_INDEX, 20, EOS_ID, IGNORE_INDEX, IGNORE_INDEX]],
        dtype=torch.long,
    )
    mask = build_causal_paragraph_mask(x)

    with torch.no_grad():
        logits, total_loss = model(x, targets=y, attn_mask=mask)
        _, pure_ce_loss = model(x, targets=y, attn_mask=mask, include_z_loss=False)
        logits_m, parts = model.forward_with_metrics(x, targets=y, attn_mask=mask)

    assert torch.equal(logits, logits_m)
    assert parts.num_valid_targets == 5

    # Manual verification over valid targets ONLY (ignored positions must not enter z-loss)
    valid_mask = y.reshape(-1) != IGNORE_INDEX
    valid_logits = logits.reshape(-1, 128)[valid_mask]
    valid_targets = y.reshape(-1)[valid_mask]

    expected_ce = F.cross_entropy(valid_logits, valid_targets)
    expected_z = (torch.logsumexp(valid_logits.float(), dim=-1) ** 2).mean()
    expected_total = expected_ce + 1e-4 * expected_z

    assert torch.allclose(pure_ce_loss, expected_ce, atol=1e-6)
    assert torch.allclose(parts.ce_loss, expected_ce, atol=1e-6)
    assert torch.allclose(parts.z_loss, expected_z, atol=1e-6)
    assert torch.allclose(total_loss, expected_total, atol=1e-6)
    assert torch.allclose(parts.total_loss, expected_total, atol=1e-6)
    assert total_loss.item() > pure_ce_loss.item()

    # Setting z_loss_coef=0.0 disables z-loss completely
    parts_zero = compute_loss_components(logits, y, z_loss_coef=0.0)
    assert parts_zero.z_loss.item() == 0.0
    assert torch.allclose(parts_zero.total_loss, parts_zero.ce_loss, atol=1e-7)


def test_forward_shapes_and_causal_future_invariance() -> None:
    torch.manual_seed(0)
    cfg = TransformerConfig(
        vocab_size=256, block_size=16, d_model=64, n_layers=2, n_heads=4, d_ff=128
    )
    model = ModernGPT(cfg).eval()

    x = torch.tensor([[BOS_ID, 10, 11, 12, 13, 14]], dtype=torch.long)
    x_mutated_future = x.clone()
    x_mutated_future[0, 4:] = torch.tensor([99, 100])

    with torch.no_grad():
        logits1, _ = model(x, return_all_logits=True)
        logits2, _ = model(x_mutated_future, return_all_logits=True)

    assert logits1.shape == (1, 6, 256)
    assert torch.allclose(logits1[:, :4, :], logits2[:, :4, :], atol=1e-6)
    assert not torch.allclose(logits1[:, 4:, :], logits2[:, 4:, :], atol=1e-4)


def test_paragraph_boundary_and_pad_isolation_in_transformer() -> None:
    """Mutating paragraph 1 has zero effect on paragraph 2, and trailing <pad> causes zero NaN/leakage."""
    torch.manual_seed(1)
    cfg = TransformerConfig(
        vocab_size=256, block_size=16, d_model=64, n_layers=2, n_heads=4, d_ff=128
    )
    model = ModernGPT(cfg).eval()

    # Paragraph 1 (0..3), Paragraph 2 (4..6), trailing PADs (7..9)
    x1 = torch.tensor(
        [[BOS_ID, 10, 11, EOS_ID, BOS_ID, 20, EOS_ID, PAD_ID, PAD_ID, PAD_ID]],
        dtype=torch.long,
    )
    x2 = torch.tensor(
        [[BOS_ID, 77, 88, EOS_ID, BOS_ID, 20, EOS_ID, PAD_ID, PAD_ID, PAD_ID]],
        dtype=torch.long,
    )
    mask1 = build_causal_paragraph_mask(x1)
    mask2 = build_causal_paragraph_mask(x2)

    with torch.no_grad():
        logits1, _ = model(x1, attn_mask=mask1, return_all_logits=True)
        logits2, _ = model(x2, attn_mask=mask2, return_all_logits=True)

    assert torch.isfinite(logits1).all().item()
    assert torch.isfinite(logits2).all().item()
    # Paragraph 2 logits (positions 4..6) must be identical despite Paragraph 1 changing
    assert torch.allclose(logits1[:, 4:7, :], logits2[:, 4:7, :], atol=1e-6)
    # Paragraph 1 content logits (positions 1..3) must differ
    assert not torch.allclose(logits1[:, 1:4, :], logits2[:, 1:4, :], atol=1e-4)
    # Trailing PAD positions must not leak Paragraph 1/2 content either
    assert torch.allclose(logits1[:, 7:, :], logits2[:, 7:, :], atol=1e-6)


def test_single_batch_overfit_sanity_with_pad_and_z_loss() -> None:
    """Verify forward + backward + AdamW rapidly memorizes a deterministic padded batch."""
    torch.manual_seed(42)
    cfg = TransformerConfig(
        vocab_size=128,
        block_size=16,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        z_loss_coef=1e-4,
    )
    model = ModernGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    x = torch.tensor(
        [
            [BOS_ID, 10, 11, 12, 13, EOS_ID, BOS_ID, 10, 11, 12, 13, EOS_ID],
            [BOS_ID, 10, 11, 12, 13, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID],
        ],
        dtype=torch.long,
    )
    y = torch.tensor(
        [
            [10, 11, 12, 13, EOS_ID, IGNORE_INDEX, 10, 11, 12, 13, EOS_ID, IGNORE_INDEX],
            [10, 11, 12, 13, EOS_ID, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
        ],
        dtype=torch.long,
    )
    mask = build_causal_paragraph_mask(x)

    ce_losses: list[float] = []
    for _ in range(50):
        opt.zero_grad()
        _, parts = model.forward_with_metrics(x, targets=y, attn_mask=mask)
        assert torch.isfinite(parts.total_loss)
        parts.total_loss.backward()
        opt.step()
        ce_losses.append(float(parts.ce_loss.item()))

    assert ce_losses[0] > 4.0
    assert ce_losses[-1] < 0.05
