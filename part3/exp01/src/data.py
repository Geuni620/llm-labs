"""First-fit paragraph-aligned block dataset & causal boundary attention mask.

Each paragraph in a uint16 token stream is packed as:
    [<bos>, tok_1, ..., tok_k, <eos>]

Packing rules (First-fit paragraph-aligned):
1. Paragraphs are packed sequentially into blocks of capacity `block_size` (default 256).
2. If the next paragraph does not fit in the remaining capacity of the current block,
   the current block is closed and trailing slots are filled with `<pad>` (0).
3. Any single paragraph longer than `block_size` gets its own standalone block using
   its first `block_size` input tokens (and `block_size` in-paragraph next-token targets).
4. Block indices `(tok_start, span_len)` are cached to `<stem>.blocks.b<block_size>.npy`
   alongside a `.meta.json` validation sidecar.

Masking rules:
- Attention mask: `<bos>` and `<pad>` each increment the segment ID, so neither prior
  paragraphs nor trailing `<pad>` tokens mix with real paragraphs; the diagonal stays
  True so SDPA never sees an all-False row (zero NaNs).
- Targets: `<eos> -> <bos>` transitions and `<pad>` positions are set to IGNORE_INDEX (-100).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
IGNORE_INDEX = -100


def compute_paragraph_ids(
    x_ids: torch.Tensor,
    bos_id: int = BOS_ID,
    pad_id: int = PAD_ID,
) -> torch.Tensor:
    """Assign monotonically increasing segment IDs per paragraph, isolating `<pad>`.

    Every `<bos>` starts a new paragraph segment, and every `<pad>` gets its own
    isolated segment ID so `<pad>` never shares a segment with the last paragraph.
    """
    is_boundary = (x_ids == bos_id) | (x_ids == pad_id)
    return torch.cumsum(is_boundary.to(torch.long), dim=-1)


def build_causal_paragraph_mask(
    x_ids: torch.Tensor,
    bos_id: int = BOS_ID,
    pad_id: int = PAD_ID,
) -> torch.Tensor:
    """Return boolean SDPA mask of shape (B, 1, T, T).

    True  = allowed to attend (same paragraph segment AND j <= i)
    False = blocked (future token, earlier paragraph, or `<pad>` isolation)

    Diagonal is always True (even for `<pad>` positions) to prevent SDPA NaNs.
    """
    if x_ids.ndim != 2:
        raise ValueError(f"Expected 2D tensor (B, T), got shape {tuple(x_ids.shape)}")
    _, seq_len = x_ids.shape
    seg_ids = compute_paragraph_ids(x_ids, bos_id=bos_id, pad_id=pad_id)
    same_seg = seg_ids[:, :, None] == seg_ids[:, None, :]  # (B, T, T)
    causal = torch.tril(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=x_ids.device)
    )
    return (same_seg & causal).unsqueeze(1)  # (B, 1, T, T)


def build_first_fit_block_index(
    tokens: np.ndarray,
    block_size: int = 256,
    bos_id: int = BOS_ID,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build First-fit paragraph-aligned block index array of shape (N_blocks, 2) int64.

    Each row is `[tok_start, span_len]`:
    - `span_len <= block_size`: complete packed paragraphs in `tokens[tok_start : tok_start + span_len]`,
      with trailing `block_size - span_len` slots padded by `PAD_ID`.
    - `span_len == block_size + 1`: single oversized paragraph (`len > block_size`),
      using `x = tokens[tok_start : tok_start + block_size]` and
      `y = tokens[tok_start + 1 : tok_start + block_size + 1]`.
    """
    n_tokens = int(len(tokens))
    if n_tokens < 2:
        raise ValueError(f"Token stream too short: {n_tokens}")

    bos_positions = np.flatnonzero(tokens == bos_id)
    if len(bos_positions) == 0 or int(bos_positions[0]) != 0:
        raise ValueError(
            "Paragraph-aligned packing requires token stream to begin with <bos> (id=2)."
        )

    ends = np.empty_like(bos_positions)
    ends[:-1] = bos_positions[1:]
    ends[-1] = n_tokens
    lengths = ends - bos_positions

    starts_list = bos_positions.tolist()
    lengths_list = lengths.tolist()

    block_starts: list[int] = []
    block_lens: list[int] = []

    cur_start = 0
    cur_len = 0
    num_truncated = 0
    num_valid_targets = 0
    num_pad_tokens = 0
    truncated_dropped_tokens = 0

    for p_start, p_len in zip(starts_list, lengths_list):
        if p_len > block_size:
            if cur_len > 0:
                block_starts.append(cur_start)
                block_lens.append(cur_len)
                num_pad_tokens += block_size - cur_len
                cur_len = 0
            # Standalone truncated block: x=P[:block_size], y=P[1:block_size+1]
            block_starts.append(p_start)
            block_lens.append(block_size + 1)
            num_truncated += 1
            num_valid_targets += block_size
            truncated_dropped_tokens += p_len - (block_size + 1)
            continue

        if cur_len > 0 and cur_len + p_len > block_size:
            block_starts.append(cur_start)
            block_lens.append(cur_len)
            num_pad_tokens += block_size - cur_len
            cur_len = 0

        if cur_len == 0:
            cur_start = p_start
        cur_len += p_len
        num_valid_targets += max(p_len - 1, 0)

    if cur_len > 0:
        block_starts.append(cur_start)
        block_lens.append(cur_len)
        num_pad_tokens += block_size - cur_len

    index = np.empty((len(block_starts), 2), dtype=np.int64)
    index[:, 0] = block_starts
    index[:, 1] = block_lens

    total_slots = len(block_starts) * block_size
    pad_ratio = num_pad_tokens / max(total_slots, 1)
    stats: dict[str, Any] = {
        "num_tokens": n_tokens,
        "block_size": block_size,
        "bos_id": bos_id,
        "num_paragraphs": len(starts_list),
        "num_blocks": len(block_starts),
        "num_truncated_paragraphs": num_truncated,
        "truncated_dropped_tokens": truncated_dropped_tokens,
        "num_valid_targets": num_valid_targets,
        "num_pad_tokens": num_pad_tokens,
        "pad_ratio": round(pad_ratio, 6),
        "packing_efficiency": round(1.0 - pad_ratio, 6),
    }
    return index, stats


class PackedBlockDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """First-fit paragraph-aligned block dataset over a uint16 token stream.

    Caches the block index `(num_blocks, 2)` to `.npy` so repeated runs load instantly.
    """

    def __init__(
        self,
        bin_path: Path | str,
        block_size: int = 256,
        bos_id: int = BOS_ID,
        pad_id: int = PAD_ID,
        ignore_index: int = IGNORE_INDEX,
        cache_path: Path | str | None = None,
        use_cache: bool = True,
        rebuild_cache: bool = False,
    ) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Token binary file not found: {self.bin_path}")

        self.block_size = block_size
        self.bos_id = bos_id
        self.pad_id = pad_id
        self.ignore_index = ignore_index
        self.tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")

        bin_size_bytes = self.bin_path.stat().st_size
        num_tokens = int(len(self.tokens))

        if cache_path is None:
            self.cache_path = self.bin_path.with_name(
                f"{self.bin_path.stem}.blocks.b{block_size}.npy"
            )
        else:
            self.cache_path = Path(cache_path)
        self.meta_path = self.cache_path.with_suffix(".meta.json")

        index: np.ndarray | None = None
        stats: dict[str, Any] | None = None

        if (
            use_cache
            and not rebuild_cache
            and self.cache_path.exists()
            and self.meta_path.exists()
        ):
            try:
                cached_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if (
                    cached_meta.get("bin_size_bytes") == bin_size_bytes
                    and cached_meta.get("num_tokens") == num_tokens
                    and cached_meta.get("block_size") == block_size
                    and cached_meta.get("bos_id") == bos_id
                ):
                    loaded = np.load(self.cache_path, mmap_mode="r")
                    if (
                        loaded.ndim == 2
                        and loaded.shape[1] == 2
                        and loaded.shape[0] == cached_meta.get("num_blocks")
                    ):
                        index = loaded
                        stats = cached_meta
            except (OSError, ValueError, json.JSONDecodeError):
                index = None

        if index is None or stats is None:
            index, stats = build_first_fit_block_index(
                self.tokens, block_size=block_size, bos_id=bos_id
            )
            stats["bin_file"] = self.bin_path.name
            stats["bin_size_bytes"] = bin_size_bytes
            if use_cache:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(self.cache_path, index)
                self.meta_path.write_text(
                    json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                index = np.load(self.cache_path, mmap_mode="r")

        self.blocks = index
        self.stats = stats
        self.num_blocks = int(self.blocks.shape[0])

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.num_blocks:
            raise IndexError(idx)

        tok_start = int(self.blocks[idx, 0])
        span_len = int(self.blocks[idx, 1])

        if span_len == self.block_size + 1:
            # Standalone truncated oversized paragraph: all block_size targets are in-paragraph
            chunk = np.asarray(
                self.tokens[tok_start : tok_start + self.block_size + 1],
                dtype=np.int64,
            )
            x = torch.from_numpy(chunk[:-1].copy())
            y = torch.from_numpy(chunk[1:].copy())
            return x, y

        span = np.asarray(
            self.tokens[tok_start : tok_start + span_len], dtype=np.int64
        )
        x = torch.full((self.block_size,), self.pad_id, dtype=torch.long)
        y = torch.full((self.block_size,), self.ignore_index, dtype=torch.long)

        x[:span_len] = torch.from_numpy(span)
        if span_len > 1:
            y_slice = torch.from_numpy(span[1:].copy())
            y_slice[y_slice == self.bos_id] = self.ignore_index
            y[: span_len - 1] = y_slice
        return x, y
