"""Regression tests for our Part 3 Byte-Level BPE tokenizer builder."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_tokenizer import (  # noqa: E402
    SPECIAL_TOKENS,
    iter_paragraphs,
    select_train_shards,
    train_byte_level_bpe,
    verify_tokenizer,
)


def test_select_train_shards_excludes_validation(tmp_path: Path) -> None:
    for name in ("part_00.txt", "part_01.txt", "part_30.txt", "part_31.txt"):
        (tmp_path / name).write_text("문단\n", encoding="utf-8")

    selected = select_train_shards(tmp_path, val_shards=("part_30.txt", "part_31.txt"))
    assert [p.name for p in selected] == ["part_00.txt", "part_01.txt"]


def test_iter_paragraphs_strips_crlf_and_blank_lines(tmp_path: Path) -> None:
    shard = tmp_path / "part_00.txt"
    shard.write_bytes("첫 문단입니다.\r\n\r\n두 번째 문단입니다.\r\n".encode("utf-8"))

    assert list(iter_paragraphs([shard])) == ["첫 문단입니다.", "두 번째 문단입니다."]


def test_byte_level_bpe_roundtrip_and_zero_oov() -> None:
    corpus = [
        "고야마못은 돗토리현 돗토리시 남서부에 위치한 기수호이다.",
        "이름은 못이지만 커다란 석호다.",
        "나는 달콤한 배를 깎아 먹었다.",
        "항구에는 커다란 배가 정박해 있었다.",
    ] * 10

    tokenizer = train_byte_level_bpe(corpus, vocab_size=400, min_frequency=2)

    # Special tokens must keep deterministic IDs 0..3
    for idx, tok in enumerate(SPECIAL_TOKENS):
        assert tokenizer.token_to_id(tok) == idx

    # Even unseen characters (English, numbers, symbols, Hanja) must roundtrip without <unk>
    unseen_samples = [
        "고야마못은 돗토리현 돗토리시 남서부에 위치한 기수호이다.",
        "Transformer 2026년 12월 16일 — Q·Kᵀ / √dₖ (漢文 테스트!)",
    ]
    result = verify_tokenizer(tokenizer, unseen_samples)
    assert result["roundtrip_ok"] is True

    unk_id = tokenizer.token_to_id("<unk>")
    for text in unseen_samples:
        ids = tokenizer.encode(text).ids
        assert unk_id not in ids
