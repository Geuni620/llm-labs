"""Fair evaluation metric utilities (pure Cross-Entropy PPL & UTF-8 BPB).

Designed so Part 3 BPE Transformer can be compared directly against Part 2 Kiwi NPLM
on tokenizer-agnostic Bits Per Byte (BPB) using `dataset/manifest.json`'s
`total_utf8_bytes`, while also reporting pure Cross-Entropy val PPL and target coverage.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvalMetrics:
    ce_loss: float
    ppl: float
    bpb: float
    raw_manifest_bpb: float
    evaluated_valid_targets: int
    manifest_valid_targets: int
    manifest_utf8_bytes: int
    target_coverage: float


def load_manifest_split(manifest_path: Path | str, split: str = "val") -> dict[str, Any]:
    """Load split statistics (`train` or `val`) from `dataset/manifest.json`."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if split not in data:
        raise KeyError(f"Split {split!r} not found in {manifest_path}")
    return data[split]


def compute_eval_metrics(
    ce_nll_sum: float,
    evaluated_valid_targets: int,
    manifest_utf8_bytes: int,
    manifest_valid_targets: int | None = None,
) -> EvalMetrics:
    """Compute pure Cross-Entropy loss, PPL, and UTF-8 BPB from summed NLL (in nats).

    Notes:
    - `ce_nll_sum` MUST be accumulated from pure Cross-Entropy (excluding z-loss).
    - `bpb` normalizes per evaluated target using `bytes_per_target = manifest_utf8_bytes / manifest_valid_targets`
      so any >256-token paragraph truncation cannot artificially understate BPB.
      When `evaluated_valid_targets == manifest_valid_targets`, `bpb == raw_manifest_bpb` identically.
    """
    if evaluated_valid_targets <= 0:
        raise ValueError("evaluated_valid_targets must be positive.")
    if manifest_utf8_bytes <= 0:
        raise ValueError("manifest_utf8_bytes must be positive.")

    total_targets = (
        manifest_valid_targets
        if manifest_valid_targets is not None
        else evaluated_valid_targets
    )
    if total_targets <= 0:
        raise ValueError("manifest_valid_targets must be positive.")

    ln2 = math.log(2.0)
    ce_loss = ce_nll_sum / evaluated_valid_targets
    ppl = math.exp(ce_loss)
    bytes_per_target = manifest_utf8_bytes / total_targets
    bpb = ce_loss / (bytes_per_target * ln2)
    raw_manifest_bpb = ce_nll_sum / (manifest_utf8_bytes * ln2)
    coverage = evaluated_valid_targets / total_targets

    return EvalMetrics(
        ce_loss=ce_loss,
        ppl=ppl,
        bpb=bpb,
        raw_manifest_bpb=raw_manifest_bpb,
        evaluated_valid_targets=evaluated_valid_targets,
        manifest_valid_targets=total_targets,
        manifest_utf8_bytes=manifest_utf8_bytes,
        target_coverage=coverage,
    )
