"""Standalone pure Cross-Entropy PPL & UTF-8 BPB evaluator for ModernGPT checkpoints.

Guarantees:
- Strictly excludes z-loss (`include_z_loss=False`) for exact val PPL & BPB.
- Records checkpoint SHA-256, dataset manifest SHA-256, scope (full vs fixed subset),
  and exact valid target count.
- Never modifies checkpoint or dataset files.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from build_tokenizer import sha256_file
from data import PackedBlockDataset
from metrics import load_manifest_split
from model_tf import ModernGPT, TransformerConfig
from train import (
    DEFAULT_DATASET_DIR,
    evaluate_dataset,
    resolve_amp_dtype,
    resolve_device,
)


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    split: str = "val",
    batch_size: int = 32,
    max_blocks: int = 0,
    device_arg: str = "auto",
    dtype_arg: str = "auto",
) -> dict[str, Any]:
    ckpt_path = Path(checkpoint_path)
    ds_dir = Path(dataset_dir)
    bin_path = ds_dir / f"{split}.bin"
    manifest_path = ds_dir / "manifest.json"

    device = resolve_device(device_arg)
    amp_dtype = resolve_amp_dtype(dtype_arg, device)

    ckpt_sha256 = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])

    model = ModernGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds = PackedBlockDataset(bin_path, block_size=cfg.block_size, use_cache=True)
    split_manifest = load_manifest_split(manifest_path, split)

    t0 = time.perf_counter()
    metrics = evaluate_dataset(
        model,
        ds,
        split_manifest,
        device=device,
        amp_dtype=amp_dtype,
        batch_size=batch_size,
        max_blocks=max_blocks,
    )
    elapsed = time.perf_counter() - t0

    scope = (
        f"full_{split}"
        if (max_blocks <= 0 or max_blocks >= len(ds))
        else f"fixed_first_{max_blocks}_blocks"
    )
    return {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "checkpoint_step": int(ckpt.get("step", -1)),
        "split": split,
        "scope": scope,
        "blocks_evaluated": len(ds) if max_blocks <= 0 else min(max_blocks, len(ds)),
        "total_split_blocks": len(ds),
        "manifest_sha256": sha256_file(manifest_path),
        "split_bin_sha256": split_manifest.get("sha256"),
        "device": str(device),
        "dtype": str(amp_dtype),
        "elapsed_sec": round(elapsed, 2),
        "metrics": asdict(metrics),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate ModernGPT checkpoint (pure CE PPL & BPB).")
    p.add_argument("checkpoint", type=Path, help="Path to best.pt or last.pt.")
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    p.add_argument("--split", type=str, default="val", choices=["val", "train"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-blocks", type=int, default=0, help="0 = evaluate full split.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    report = evaluate_checkpoint(
        args.checkpoint,
        dataset_dir=args.dataset_dir,
        split=args.split,
        batch_size=args.batch_size,
        max_blocks=args.max_blocks,
        device_arg=args.device,
        dtype_arg=args.dtype,
    )
    m = report["metrics"]
    print(
        f"[EVAL {report['scope']}] step={report['checkpoint_step']} | "
        f"val_ce={m['ce_loss']:.4f} | val_ppl={m['ppl']:.2f} | "
        f"val_bpb={m['bpb']:.4f} | targets={m['evaluated_valid_targets']:,} "
        f"({m['target_coverage']*100:.2f}%) | {report['elapsed_sec']:.1f}s"
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[EVAL] Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
