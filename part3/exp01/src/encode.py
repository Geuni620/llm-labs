"""Encode Part 2 cleaned Korean Wiki paragraphs into uint16 BPE token streams.

Format:
- Each non-empty paragraph is encoded as: [<bos>] + bpe_ids + [<eos>]
- Output files:
  - dataset/train.bin (uint16 flat token stream from part_00..29.txt)
  - dataset/val.bin   (uint16 flat token stream from part_30..31.txt)
  - dataset/manifest.json (counts, UTF-8 bytes for BPB, and SHA-256 hashes)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
from tokenizers import Tokenizer

from build_tokenizer import (
    DEFAULT_PARAGRAPHS_DIR,
    iter_paragraphs,
    select_train_shards,
    sha256_file,
)

DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parents[1] / "tokenizer" / "ko_wiki_bpe_32768.json"
)
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"


def batched(iterator: Iterable[str], batch_size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for item in iterator:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def encode_shards_to_bin(
    tokenizer: Tokenizer,
    shard_paths: Sequence[Path],
    out_path: Path,
    batch_size: int = 4096,
) -> dict[str, object]:
    """Encode paragraph shards into a flat uint16 binary file and return stats."""
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    unk_id = tokenizer.token_to_id("<unk>")
    if bos_id is None or eos_id is None:
        raise ValueError("Tokenizer must define <bos> and <eos> special tokens.")
    if tokenizer.get_vocab_size() > np.iinfo(np.uint16).max + 1:
        raise ValueError("Vocabulary size exceeds uint16 range.")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_paragraphs = 0
    num_tokens = 0
    num_content_tokens = 0
    num_unk_tokens = 0
    total_utf8_bytes = 0
    total_chars = 0
    hasher = hashlib.sha256()

    with out_path.open("wb") as f:
        for batch_texts in batched(iter_paragraphs(shard_paths), batch_size):
            encodings = tokenizer.encode_batch(batch_texts)
            chunk: list[int] = []
            for text, enc in zip(batch_texts, encodings):
                ids = enc.ids
                num_paragraphs += 1
                total_chars += len(text)
                total_utf8_bytes += len(text.encode("utf-8"))
                num_content_tokens += len(ids)
                if unk_id is not None:
                    num_unk_tokens += ids.count(unk_id)

                chunk.append(bos_id)
                chunk.extend(ids)
                chunk.append(eos_id)

            arr = np.asarray(chunk, dtype=np.uint16)
            raw = arr.tobytes()
            f.write(raw)
            hasher.update(raw)
            num_tokens += len(arr)

    # Every content token + every <eos> is a valid next-token target (<bos> is excluded)
    num_valid_targets = num_tokens - num_paragraphs

    return {
        "file": out_path.name,
        "sha256": hasher.hexdigest(),
        "shards": [p.name for p in shard_paths],
        "num_paragraphs": num_paragraphs,
        "num_tokens": num_tokens,
        "num_content_tokens": num_content_tokens,
        "num_valid_targets": num_valid_targets,
        "num_unk_tokens": num_unk_tokens,
        "total_chars": total_chars,
        "total_utf8_bytes": total_utf8_bytes,
        "chars_per_content_token": round(total_chars / max(num_content_tokens, 1), 4),
        "bytes_per_valid_target": round(total_utf8_bytes / max(num_valid_targets, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode Part 2 cleaned Korean Wiki paragraphs into uint16 BPE binary streams."
    )
    parser.add_argument(
        "--paragraphs-dir",
        type=Path,
        default=DEFAULT_PARAGRAPHS_DIR,
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER_PATH,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
    )
    parser.add_argument(
        "--val-shards",
        nargs="+",
        default=["part_30.txt", "part_31.txt"],
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
    )
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    train_shards = select_train_shards(args.paragraphs_dir, args.val_shards)
    val_shards = [args.paragraphs_dir / name for name in args.val_shards]
    for vp in val_shards:
        if not vp.exists():
            raise FileNotFoundError(f"Validation shard not found: {vp}")

    t0 = time.perf_counter()
    print(f"[ENCODE] Encoding train ({len(train_shards)} shards)...")
    train_stats = encode_shards_to_bin(
        tokenizer, train_shards, args.out_dir / "train.bin", batch_size=args.batch_size
    )
    t1 = time.perf_counter()
    print(
        f"[ENCODE] train done in {t1 - t0:.1f}s | "
        f"paragraphs={train_stats['num_paragraphs']:,} | "
        f"tokens={train_stats['num_tokens']:,} | unk={train_stats['num_unk_tokens']}"
    )

    print(f"[ENCODE] Encoding val ({len(val_shards)} shards)...")
    val_stats = encode_shards_to_bin(
        tokenizer, val_shards, args.out_dir / "val.bin", batch_size=args.batch_size
    )
    t2 = time.perf_counter()
    print(
        f"[ENCODE] val   done in {t2 - t1:.1f}s | "
        f"paragraphs={val_stats['num_paragraphs']:,} | "
        f"tokens={val_stats['num_tokens']:,} | unk={val_stats['num_unk_tokens']}"
    )

    manifest = {
        "schema_version": 1,
        "dtype": "uint16",
        "tokenizer_file": args.tokenizer.name,
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "vocab_size": tokenizer.get_vocab_size(),
        "specials": {
            "<pad>": tokenizer.token_to_id("<pad>"),
            "<unk>": tokenizer.token_to_id("<unk>"),
            "<bos>": tokenizer.token_to_id("<bos>"),
            "<eos>": tokenizer.token_to_id("<eos>"),
        },
        "encode_seconds": round(t2 - t0, 2),
        "train": train_stats,
        "val": val_stats,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[ENCODE] Saved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
