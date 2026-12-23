"""Train a Byte-Level BPE tokenizer on Part 2 cleaned Korean Wiki paragraphs.

Data leakage prevention:
- Only training shards (default: part_00.txt .. part_29.txt) are fed to BPE training.
- Validation shards (part_30.txt .. part_31.txt) are strictly excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")
DEFAULT_VOCAB_SIZE = 32_768
DEFAULT_PARAGRAPHS_DIR = (
    Path(__file__).resolve().parents[3]
    / "part2"
    / "chapter4"
    / "korean-wiki"
    / "paragraphs"
)
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "tokenizer"


def select_train_shards(
    paragraphs_dir: Path,
    val_shards: Sequence[str] = ("part_30.txt", "part_31.txt"),
) -> list[Path]:
    """Return sorted training shard paths excluding validation shards."""
    val_set = set(val_shards)
    all_shards = sorted(paragraphs_dir.glob("part_*.txt"))
    if not all_shards:
        raise FileNotFoundError(f"No part_*.txt shards found in {paragraphs_dir}")
    train_shards = [p for p in all_shards if p.name not in val_set]
    if not train_shards:
        raise ValueError("All shards were excluded; no training shards remain.")
    return train_shards


def iter_paragraphs(shard_paths: Iterable[Path]) -> Iterator[str]:
    """Yield cleaned non-empty paragraphs (stripping CR/LF line endings)."""
    for path in shard_paths:
        with path.open("r", encoding="utf-8", errors="strict") as f:
            for line in f:
                text = line.strip()
                if text:
                    yield text


def train_byte_level_bpe(
    paragraphs: Iterable[str],
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer with fixed special token IDs 0..3."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(paragraphs, trainer=trainer)
    return tokenizer


def verify_tokenizer(
    tokenizer: Tokenizer,
    sample_texts: Sequence[str],
) -> dict[str, object]:
    """Check special IDs, exact roundtrip decoding, and average chars per token."""
    special_ids = {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS}
    expected = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    if special_ids != expected:
        raise AssertionError(f"Special token ID mismatch: {special_ids} != {expected}")

    total_chars = 0
    total_tokens = 0
    roundtrip_ok = True
    examples: list[dict[str, object]] = []

    for text in sample_texts:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
        ok = decoded == text
        if not ok:
            roundtrip_ok = False
        total_chars += len(text)
        total_tokens += len(encoded.ids)
        if len(examples) < 5:
            examples.append(
                {
                    "text": text[:120],
                    "num_tokens": len(encoded.ids),
                    "tokens_preview": [
                        tokenizer.decode([tid], skip_special_tokens=False)
                        for tid in encoded.ids[:12]
                    ],
                    "roundtrip_ok": ok,
                }
            )

    return {
        "special_ids": special_ids,
        "roundtrip_ok": roundtrip_ok,
        "chars_per_token": round(total_chars / max(total_tokens, 1), 4),
        "sample_count": len(sample_texts),
        "examples": examples,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 32k Byte-Level BPE tokenizer on Part 2 Korean Wiki paragraphs."
    )
    parser.add_argument(
        "--paragraphs-dir",
        type=Path,
        default=DEFAULT_PARAGRAPHS_DIR,
        help="Directory containing Part 2 cleaned part_*.txt paragraph shards.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for tokenizer JSON and metadata.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=DEFAULT_VOCAB_SIZE,
        help="Target BPE vocabulary size (default: 32768).",
    )
    parser.add_argument(
        "--val-shards",
        nargs="+",
        default=["part_30.txt", "part_31.txt"],
        help="Validation shard filenames excluded from tokenizer training.",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum pair frequency for BPE merges.",
    )
    args = parser.parse_args()

    train_shards = select_train_shards(args.paragraphs_dir, args.val_shards)
    train_bytes = sum(p.stat().st_size for p in train_shards)

    print(
        f"[BPE] Training Byte-Level BPE (vocab_size={args.vocab_size}) on "
        f"{len(train_shards)} shards ({train_bytes / 1e9:.3f} GB)..."
    )
    t0 = time.perf_counter()
    tokenizer = train_byte_level_bpe(
        iter_paragraphs(train_shards),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    elapsed = time.perf_counter() - t0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = args.out_dir / f"ko_wiki_bpe_{args.vocab_size}.json"
    tokenizer.save(str(tok_path))

    # Sample validation paragraphs for roundtrip & compression verification
    val_paths = [args.paragraphs_dir / name for name in args.val_shards]
    val_samples: list[str] = [
        "고야마못은 돗토리현 돗토리시 남서부에 위치한 기수호이다. 이름은 못이지만 커다란 석호다.",
        "나는 달콤한 배를 깎아 먹었다. 항구에는 커다란 배가 정박해 있었다.",
    ]
    for vp in val_paths:
        if vp.exists():
            for idx, para in enumerate(iter_paragraphs([vp])):
                val_samples.append(para)
                if idx >= 499:
                    break

    verification = verify_tokenizer(tokenizer, val_samples)

    info = {
        "tokenizer_file": tok_path.name,
        "tokenizer_sha256": sha256_file(tok_path),
        "vocab_size": tokenizer.get_vocab_size(),
        "specials": verification["special_ids"],
        "train_shards": [p.name for p in train_shards],
        "excluded_val_shards": list(args.val_shards),
        "train_bytes": train_bytes,
        "train_gb": round(train_bytes / 1e9, 4),
        "train_seconds": round(elapsed, 2),
        "chars_per_token": verification["chars_per_token"],
        "roundtrip_ok": verification["roundtrip_ok"],
        "sample_count": verification["sample_count"],
        "examples": verification["examples"],
    }
    info_path = args.out_dir / "tokenizer_info.json"
    info_path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"[BPE] Saved tokenizer -> {tok_path}")
    print(f"[BPE] Saved metadata  -> {info_path}")
    print(
        f"[BPE] Done in {elapsed:.1f}s | vocab={info['vocab_size']} | "
        f"chars/tok={info['chars_per_token']} | roundtrip_ok={info['roundtrip_ok']}"
    )


if __name__ == "__main__":
    main()
