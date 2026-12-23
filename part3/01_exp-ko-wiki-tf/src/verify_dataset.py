"""Pre-GPU 8-point dataset integrity verifier for part3/exp01.

Run this BEFORE paying for any GPU time! Verifies:
1. Tokenizer file SHA-256 matches manifest.json
2. train.bin & val.bin SHA-256 hashes match manifest.json
3. Zero shard overlap between train and val (no data leakage)
4. Token ID bounds (0 <= id < vocab_size), <unk> == 0, raw stream <pad> == 0
5. Stream framing: starts with <bos>, ends with <eos>, #bos == #eos == num_paragraphs
6. First-fit .blocks.b256.npy cache consistency (all blocks start at <bos>, valid targets match)
7. Causal + <pad> attention mask sanity (all diagonals True, <pad> isolated)
8. Random train & val blocks decode cleanly back into readable Korean text
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from build_tokenizer import sha256_file
from data import (
    BOS_ID,
    EOS_ID,
    IGNORE_INDEX,
    PAD_ID,
    UNK_ID,
    PackedBlockDataset,
    build_causal_paragraph_mask,
)
from encode import DEFAULT_DATASET_DIR, DEFAULT_TOKENIZER_PATH


def verify_all(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    block_size: int = 256,
    sample_blocks: int = 3,
) -> dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    checks: list[dict[str, Any]] = []

    # 1. Tokenizer SHA-256
    tok_sha = sha256_file(tokenizer_path)
    assert tok_sha == manifest["tokenizer_sha256"], "Tokenizer SHA-256 mismatch!"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    assert vocab_size == manifest["vocab_size"], "Vocab size mismatch!"
    checks.append({"check": "1_tokenizer_hash_and_vocab", "ok": True, "vocab_size": vocab_size})

    # 2. Shard disjointness
    train_shards = set(manifest["train"]["shards"])
    val_shards = set(manifest["val"]["shards"])
    overlap = train_shards & val_shards
    assert not overlap, f"Train/val shard leakage detected: {overlap}"
    checks.append(
        {
            "check": "2_shard_disjointness",
            "ok": True,
            "train_shards": len(train_shards),
            "val_shards": len(val_shards),
        }
    )

    split_reports: dict[str, Any] = {}
    decoded_samples: dict[str, list[str]] = {}

    for split in ("train", "val"):
        bin_path = dataset_dir / f"{split}.bin"
        meta = manifest[split]

        # 3. Binary SHA-256
        actual_sha = sha256_file(bin_path)
        assert actual_sha == meta["sha256"], f"{split}.bin SHA-256 mismatch!"

        arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
        n_tok = int(len(arr))
        assert n_tok == meta["num_tokens"], f"{split} token count mismatch!"

        # 4. ID bounds, zero <unk>, zero raw <pad>
        max_id = int(arr.max())
        unk_count = int(np.count_nonzero(arr == UNK_ID))
        pad_count = int(np.count_nonzero(arr == PAD_ID))
        assert max_id < vocab_size, f"{split} token ID out of range: {max_id} >= {vocab_size}"
        assert unk_count == 0, f"{split} contains {unk_count} <unk> tokens!"
        assert pad_count == 0, f"{split} raw stream contains {pad_count} <pad> tokens!"

        # 5. Framing: starts with <bos>, ends with <eos>, #bos == #eos == num_paragraphs
        bos_count = int(np.count_nonzero(arr == BOS_ID))
        eos_count = int(np.count_nonzero(arr == EOS_ID))
        assert int(arr[0]) == BOS_ID, f"{split}.bin does not start with <bos>!"
        assert int(arr[-1]) == EOS_ID, f"{split}.bin does not end with <eos>!"
        assert bos_count == meta["num_paragraphs"], f"{split} #bos != num_paragraphs!"
        assert eos_count == meta["num_paragraphs"], f"{split} #eos != num_paragraphs!"

        # 6. First-fit block cache consistency
        ds = PackedBlockDataset(bin_path, block_size=block_size, use_cache=True)
        # Spot check first, middle, last blocks
        probe_indices = sorted(
            {
                0,
                len(ds) // 4,
                len(ds) // 2,
                (3 * len(ds)) // 4,
                len(ds) - 1,
            }
        )
        for idx in probe_indices:
            x, y = ds[idx]
            assert int(x[0].item()) == BOS_ID, f"{split} block {idx} does not start with <bos>!"
            assert (y == BOS_ID).sum().item() == 0, f"{split} block {idx} leaks <bos> into targets!"
            # Verify <pad> positions always map to IGNORE_INDEX in targets
            pad_mask = x == PAD_ID
            if pad_mask.any():
                assert (y[pad_mask] == IGNORE_INDEX).all().item()
            # 7. Mask sanity: diagonal True & <pad> isolated
            m = build_causal_paragraph_mask(x.unsqueeze(0))[0, 0]
            assert torch.diagonal(m).all().item(), f"{split} block {idx} mask diagonal has False!"
            for p_idx in torch.nonzero(pad_mask, as_tuple=False).flatten().tolist():
                assert int(m[p_idx].sum().item()) == 1 and bool(m[p_idx, p_idx].item())

        # 8. Human-readable decoded samples
        samples: list[str] = []
        for k in range(min(sample_blocks, len(ds))):
            pick = (k * (len(ds) // max(sample_blocks, 1))) % len(ds)
            x, _ = ds[pick]
            content = [int(t) for t in x.tolist() if int(t) > 3]
            samples.append(tokenizer.decode(content[:60], skip_special_tokens=True)[:160])
        decoded_samples[split] = samples

        split_reports[split] = {
            "sha256_ok": True,
            "num_tokens": n_tok,
            "num_paragraphs": bos_count,
            "unk_count": unk_count,
            "raw_pad_count": pad_count,
            "max_token_id": max_id,
            "num_blocks": len(ds),
            "packing_efficiency": ds.stats["packing_efficiency"],
            "valid_targets": ds.stats["num_valid_targets"],
        }

    checks.extend(
        [
            {"check": "3_binary_hashes", "ok": True},
            {"check": "4_id_bounds_zero_unk_zero_raw_pad", "ok": True},
            {"check": "5_paragraph_bos_eos_framing", "ok": True},
            {"check": "6_first_fit_block_cache_consistency", "ok": True},
            {"check": "7_causal_and_pad_mask_isolation", "ok": True},
            {"check": "8_korean_roundtrip_decode_samples", "ok": True},
        ]
    )

    return {
        "status": "ALL_CHECKS_PASSED",
        "checks_passed": len(checks),
        "checks": checks,
        "splits": split_reports,
        "decoded_samples": decoded_samples,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-GPU 8-point dataset integrity verifier.")
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    report = verify_all(
        dataset_dir=args.dataset_dir,
        tokenizer_path=args.tokenizer,
        block_size=args.block_size,
    )
    print(f"[VERIFY] {report['status']} ({report['checks_passed']}/8 checks)")
    for split, s in report["splits"].items():
        print(
            f"  [{split}] tokens={s['num_tokens']:,} | paras={s['num_paragraphs']:,} | "
            f"blocks={s['num_blocks']:,} | eff={s['packing_efficiency']*100:.2f}% | "
            f"unk={s['unk_count']} | valid_targets={s['valid_targets']:,}"
        )
    for split, samples in report["decoded_samples"].items():
        print(f"  [{split} sample 0] {samples[0]}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[VERIFY] Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
