"""Regression tests for First-fit paragraph packing, <pad> mask isolation, and BPB metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_tokenizer import train_byte_level_bpe  # noqa: E402
from data import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    IGNORE_INDEX,
    PAD_ID,
    PackedBlockDataset,
    build_causal_paragraph_mask,
    compute_paragraph_ids,
)
from encode import encode_shards_to_bin  # noqa: E402
from metrics import compute_eval_metrics  # noqa: E402


def test_encode_shards_and_first_fit_cache(tmp_path: Path) -> None:
    shard = tmp_path / "part_00.txt"
    paras = [
        "고야마못은 돗토리현에 위치한 기수호이다.",
        "이름은 못이지만 커다란 석호다.",
        "나는 달콤한 배를 깎아 먹었다.",
    ]
    shard.write_text("\n\n".join(paras) + "\n", encoding="utf-8")

    tok = train_byte_level_bpe(paras * 10, vocab_size=350, min_frequency=2)
    out_bin = tmp_path / "train.bin"
    stats = encode_shards_to_bin(tok, [shard], out_bin, batch_size=2)

    assert stats["num_paragraphs"] == 3
    assert stats["num_unk_tokens"] == 0

    ds1 = PackedBlockDataset(out_bin, block_size=32, use_cache=True)
    assert ds1.cache_path.exists()
    assert ds1.meta_path.exists()

    # Every block must begin cleanly with <bos> (no mid-paragraph slicing)
    for i in range(len(ds1)):
        x, y = ds1[i]
        assert x.shape == (32,) and y.shape == (32,)
        assert int(x[0].item()) == BOS_ID
        assert (y == BOS_ID).sum().item() == 0

    # Reload from .npy cache and confirm identical blocks
    ds2 = PackedBlockDataset(out_bin, block_size=32, use_cache=True)
    assert len(ds2) == len(ds1)
    assert ds2.stats["num_valid_targets"] == ds1.stats["num_valid_targets"]
    for i in range(len(ds1)):
        x1, y1 = ds1[i]
        x2, y2 = ds2[i]
        assert torch.equal(x1, x2)
        assert torch.equal(y1, y2)


def test_first_fit_packing_padding_and_oversized_paragraph(tmp_path: Path) -> None:
    # Block size = 8:
    # P1 (len 4): [BOS, 10, 11, EOS]
    # P2 (len 3): [BOS, 20, EOS]        -> P1 + P2 = 7 <= 8 (packed in block 0, 1 trailing PAD)
    # P3 (len 4): [BOS, 30, 31, EOS]    -> 7 + 4 > 8 -> closes block 0, P3 starts block 1
    # P4 (len 10 > 8): [BOS, 40..47, EOS] -> closes block 1 (4 PADs), P4 gets standalone block 2 (first 8 x, 8 y)
    # P5 (len 3): [BOS, 50, EOS]        -> block 3 (5 trailing PADs)
    stream = np.array(
        [
            BOS_ID, 10, 11, EOS_ID,
            BOS_ID, 20, EOS_ID,
            BOS_ID, 30, 31, EOS_ID,
            BOS_ID, 40, 41, 42, 43, 44, 45, 46, 47, EOS_ID,
            BOS_ID, 50, EOS_ID,
        ],
        dtype=np.uint16,
    )
    bin_path = tmp_path / "toy.bin"
    stream.tofile(bin_path)

    ds = PackedBlockDataset(bin_path, block_size=8, use_cache=True)
    assert len(ds) == 4
    assert ds.stats["num_paragraphs"] == 5
    assert ds.stats["num_truncated_paragraphs"] == 1
    assert ds.stats["num_pad_tokens"] == 1 + 4 + 0 + 5

    # Block 0: P1 + P2 + 1 PAD
    x0, y0 = ds[0]
    assert x0.tolist() == [BOS_ID, 10, 11, EOS_ID, BOS_ID, 20, EOS_ID, PAD_ID]
    assert y0.tolist() == [10, 11, EOS_ID, IGNORE_INDEX, 20, EOS_ID, IGNORE_INDEX, IGNORE_INDEX]

    # Block 1: P3 + 4 PADs
    x1, y1 = ds[1]
    assert x1.tolist() == [BOS_ID, 30, 31, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID]
    assert y1.tolist() == [30, 31, EOS_ID, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]

    # Block 2: oversized P4 standalone (first 8 input tokens, 8 valid in-paragraph targets)
    x2, y2 = ds[2]
    assert x2.tolist() == [BOS_ID, 40, 41, 42, 43, 44, 45, 46]
    assert y2.tolist() == [40, 41, 42, 43, 44, 45, 46, 47]
    assert (y2 != IGNORE_INDEX).sum().item() == 8

    # Block 3: P5 + 5 PADs
    x3, y3 = ds[3]
    assert x3.tolist() == [BOS_ID, 50, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID]
    assert y3.tolist() == [50, EOS_ID, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]

    # Total valid targets across blocks must match stats
    counted_valid = sum(int((ds[i][1] != IGNORE_INDEX).sum().item()) for i in range(len(ds)))
    assert counted_valid == ds.stats["num_valid_targets"] == (3 + 2) + 3 + 8 + 2


def test_causal_paragraph_mask_isolates_paragraphs_and_pad() -> None:
    # [BOS, 10, 11, EOS, BOS, 20, EOS, PAD, PAD]
    x = torch.tensor(
        [[BOS_ID, 10, 11, EOS_ID, BOS_ID, 20, EOS_ID, PAD_ID, PAD_ID]],
        dtype=torch.long,
    )
    seg_ids = compute_paragraph_ids(x)
    assert seg_ids.tolist() == [[1, 1, 1, 1, 2, 2, 2, 3, 4]]

    mask = build_causal_paragraph_mask(x)  # (1, 1, 9, 9)
    assert mask.shape == (1, 1, 9, 9)
    m = mask[0, 0]

    # Diagonal must ALWAYS be True (including <pad> slots -> zero SDPA NaNs)
    assert torch.diagonal(m).all().item()

    # Strictly upper triangle (future tokens) must all be False
    upper = torch.triu(torch.ones((9, 9), dtype=torch.bool), diagonal=1)
    assert not m[upper].any().item()

    # Paragraph 2 (4..6) must NOT attend to Paragraph 1 (0..3) or <pad> (7..8)
    assert not m[4:7, :4].any().item()
    assert not m[4:7, 7:].any().item()
    assert m[6, 4:7].all().item()

    # Each <pad> token (7, 8) attends ONLY to itself (never to last paragraph or other <pad>)
    for pad_pos in (7, 8):
        expected_row = torch.zeros(9, dtype=torch.bool)
        expected_row[pad_pos] = True
        assert torch.equal(m[pad_pos], expected_row)


def test_compute_eval_metrics_ppl_and_bpb() -> None:
    # Exact full-coverage case: ce_loss = 4.0 nats over 1000 targets, 5000 UTF-8 bytes
    m = compute_eval_metrics(
        ce_nll_sum=4000.0,
        evaluated_valid_targets=1000,
        manifest_utf8_bytes=5000,
        manifest_valid_targets=1000,
    )
    assert math.isclose(m.ce_loss, 4.0, rel_tol=1e-9)
    assert math.isclose(m.ppl, math.exp(4.0), rel_tol=1e-9)
    expected_bpb = 4000.0 / (5000.0 * math.log(2.0))
    assert math.isclose(m.bpb, expected_bpb, rel_tol=1e-9)
    assert math.isclose(m.raw_manifest_bpb, expected_bpb, rel_tol=1e-9)
    assert math.isclose(m.target_coverage, 1.0, rel_tol=1e-9)

    # Partial coverage (e.g., 98% evaluated due to >256 truncation): bpb stays unbiased per token
    m_trunc = compute_eval_metrics(
        ce_nll_sum=3920.0,  # same 4.0 nats/token over 980 targets
        evaluated_valid_targets=980,
        manifest_utf8_bytes=5000,
        manifest_valid_targets=1000,
    )
    assert math.isclose(m_trunc.ce_loss, 4.0, rel_tol=1e-9)
    assert math.isclose(m_trunc.bpb, expected_bpb, rel_tol=1e-9)
    assert math.isclose(m_trunc.target_coverage, 0.98, rel_tol=1e-9)
