"""End-to-end regression tests for train.py, eval.py, and generate.py."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_tokenizer import sha256_file, train_byte_level_bpe  # noqa: E402
from encode import encode_shards_to_bin  # noqa: E402
from eval import evaluate_checkpoint  # noqa: E402
from eval_prompts import ngram_repetition_rate, run_prompt_suite, write_outputs  # noqa: E402
from generate import generate_text  # noqa: E402
from model_tf import ModernGPT, TransformerConfig  # noqa: E402
from train import build_arg_parser, configure_optimizers, get_cosine_lr, train  # noqa: E402
from verify_dataset import verify_all  # noqa: E402


def _make_toy_dataset(tmp_path: Path) -> tuple[Path, Path]:
    paras = [
        "고야마못은 돗토리현에 위치한 기수호이다.",
        "이름은 못이지만 커다란 석호다.",
        "나는 달콤한 배를 깎아 먹었다.",
        "항구에는 커다란 배가 정박해 있었다.",
        "트랜스포머는 어텐션으로 문맥을 반영한다.",
        "현대적 레시피는 프리노름과 로프를 쓴다.",
    ] * 12

    train_txt = tmp_path / "part_00.txt"
    val_txt = tmp_path / "part_30.txt"
    train_txt.write_text("\n\n".join(paras) + "\n", encoding="utf-8")
    val_txt.write_text("\n\n".join(paras[:12]) + "\n", encoding="utf-8")

    tok = train_byte_level_bpe(paras, vocab_size=320, min_frequency=2)
    tok_path = tmp_path / "toy_bpe.json"
    tok.save(str(tok_path))

    ds_dir = tmp_path / "dataset"
    train_stats = encode_shards_to_bin(tok, [train_txt], ds_dir / "train.bin", batch_size=16)
    val_stats = encode_shards_to_bin(tok, [val_txt], ds_dir / "val.bin", batch_size=16)
    manifest = {
        "schema_version": 1,
        "dtype": "uint16",
        "tokenizer_file": tok_path.name,
        "tokenizer_sha256": sha256_file(tok_path),
        "vocab_size": tok.get_vocab_size(),
        "train": train_stats,
        "val": val_stats,
    }
    (ds_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return ds_dir, tok_path


def test_configure_optimizers_deduplicates_tied_weights_and_decay_groups() -> None:
    cfg = TransformerConfig(
        vocab_size=256, block_size=16, d_model=64, n_layers=2, n_heads=4, d_ff=128
    )
    model = ModernGPT(cfg)
    opt = configure_optimizers(model, lr=1e-3, weight_decay=0.1, device_type="cpu")

    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0

    # Embedding (tied with lm_head) must be in no_decay, and all params accounted for once
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    decay_ids = {id(p) for p in decay_group["params"]}
    assert id(model.tok_emb.weight) in no_decay_ids
    assert decay_ids.isdisjoint(no_decay_ids)
    total_opt_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert total_opt_params == model.parameter_breakdown()["total"]


def test_cosine_lr_schedule_bounds() -> None:
    lr_start = get_cosine_lr(1, max_steps=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10)
    lr_peak = get_cosine_lr(10, max_steps=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10)
    lr_mid = get_cosine_lr(55, max_steps=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10)
    lr_end = get_cosine_lr(100, max_steps=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10)

    assert math.isclose(lr_start, 1e-4, rel_tol=1e-6)
    assert math.isclose(lr_peak, 1e-3, rel_tol=1e-6)
    assert 1e-4 < lr_mid < 1e-3
    assert math.isclose(lr_end, 1e-4, rel_tol=1e-6)


def test_train_resume_eval_and_generate_end_to_end(tmp_path: Path) -> None:
    ds_dir, tok_path = _make_toy_dataset(tmp_path)
    ckpt_root = tmp_path / "checkpoints"
    logs_root = tmp_path / "logs"

    parser = build_arg_parser()
    base_cli = [
        "--run-name", "toy_run",
        "--dataset-dir", str(ds_dir),
        "--checkpoints-dir", str(ckpt_root),
        "--logs-dir", str(logs_root),
        "--vocab-size", "320",
        "--block-size", "32",
        "--d-model", "64",
        "--n-layers", "2",
        "--n-heads", "4",
        "--d-ff", "128",
        "--batch-size", "4",
        "--grad-accum", "2",
        "--lr", "3e-3",
        "--min-lr", "3e-4",
        "--warmup-steps", "2",
        "--log-interval", "2",
        "--eval-interval", "4",
        "--eval-blocks", "0",
        "--snapshot-interval", "4",
        "--device", "cpu",
        "--dtype", "fp32",
        "--seed", "42",
    ]

    # Phase 0: 8-point dataset integrity verifier passes on toy dataset
    verify_res = verify_all(dataset_dir=ds_dir, tokenizer_path=tok_path, block_size=32)
    assert verify_res["status"] == "ALL_CHECKS_PASSED"
    assert verify_res["checks_passed"] == 8

    # Phase 1: train steps 1..4
    res1 = train(parser.parse_args([*base_cli, "--max-steps", "4"]))
    last_ckpt = Path(res1["last_checkpoint"])
    best_ckpt = Path(res1["best_checkpoint"])
    snap_step4 = ckpt_root / "toy_run" / "step_000004.pt"
    log_path = Path(res1["log_path"])
    assert last_ckpt.exists() and best_ckpt.exists() and snap_step4.exists() and log_path.exists()
    assert res1["final_step"] == 4
    # Snapshot taken after val must carry finite best_val_ce
    snap4_data = torch.load(snap_step4, map_location="cpu", weights_only=False)
    assert math.isfinite(snap4_data["best_val_ce"])

    # Phase 2: resume from step_000004.pt to step 10 (crosses epoch 1 boundary at 9 steps)
    res2 = train(
        parser.parse_args([*base_cli, "--max-steps", "10", "--resume", str(snap_step4)])
    )
    assert res2["final_step"] == 10
    assert (ckpt_root / "toy_run" / "last.previous.pt").exists()
    assert (ckpt_root / "toy_run" / "step_000008.pt").exists()
    assert (ckpt_root / "toy_run" / "epoch_1.pt").exists()

    # JSONL log must contain train and val records across resume
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    val_steps = [e["step"] for e in events if e["event"] == "val"]
    assert 4 in val_steps and 8 in val_steps and 10 in val_steps

    # Phase 3: standalone eval.py must leave checkpoint untouched & compute exact pure-CE PPL/BPB
    sha_before = sha256_file(best_ckpt)
    eval_report = evaluate_checkpoint(
        best_ckpt,
        dataset_dir=ds_dir,
        split="val",
        batch_size=2,
        max_blocks=0,
        device_arg="cpu",
        dtype_arg="fp32",
    )
    sha_after = sha256_file(best_ckpt)
    assert sha_before == sha_after
    assert eval_report["scope"] == "full_val"
    m = eval_report["metrics"]
    assert math.isclose(m["ppl"], math.exp(m["ce_loss"]), rel_tol=1e-6)
    assert m["bpb"] > 0.0 and m["evaluated_valid_targets"] > 0

    # Phase 4: generate.py must be deterministic for the same seed (prompted & unconditional)
    txt1, ids1 = generate_text(
        best_ckpt, tokenizer_path=tok_path, prompt="나는 달콤한", max_new_tokens=16, seed=7, device_arg="cpu"
    )
    txt2, ids2 = generate_text(
        best_ckpt, tokenizer_path=tok_path, prompt="나는 달콤한", max_new_tokens=16, seed=7, device_arg="cpu"
    )
    assert ids1 == ids2 and txt1 == txt2
    assert txt1.startswith("나는 달콤한")

    txt_free, ids_free = generate_text(
        best_ckpt, tokenizer_path=tok_path, prompt="", max_new_tokens=16, seed=7, device_arg="cpu"
    )
    assert isinstance(txt_free, str) and len(ids_free) <= 16

    # Phase 5: eval_prompts.py suite & 4-gram repetition metric
    assert ngram_repetition_rate([1, 2, 3, 4, 5, 6], n=4) == 0.0
    assert ngram_repetition_rate([1, 2, 3, 4, 1, 2, 3, 4], n=4) > 0.0
    suite = run_prompt_suite(
        best_ckpt,
        tokenizer_path=tok_path,
        prompts=("나는 달콤한", "고야마못은"),
        samples_per_prompt=2,
        max_new_tokens=12,
        device_arg="cpu",
    )
    assert suite["summary"]["total_samples"] == 4
    jsonl_out, md_out = write_outputs(suite, tmp_path / "reports", "toy_prompts")
    assert jsonl_out.exists() and md_out.exists()
